"""LeRobot v2.0 loader for YAM: parquet state/action + predecoded frame memmap, per-rep targets.

Frames are predecoded to a per-split, per-cam uint8 memmap by precompute.py (decord is far
too memory-heavy to open at train time). Poses are precomputed once (batched FK). Targets/state
are normalized to [-1,1] with per-dim q01/q99 from the TRAIN split (pass train stats into test).
__getitem__ returns (images, state, target_chunk, t); t indexes cached poses for eval.
"""
import glob
from pathlib import Path
import numpy as np
import pandas as pd
import torch

from fk import YAMFK
import reps as rp

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def cache_file(cache_dir, split, cam, hw):
    return Path(cache_dir).expanduser() / f"{split}_{cam}_{hw[0]}x{hw[1]}.u8"


def _load(root):
    root = Path(root)
    cols = ["observation.state", "action", "episode_index", "frame_index"]
    st, ac, ep, fi = [], [], [], []
    for f in sorted(glob.glob(str(root / "data/chunk-*/episode_*.parquet"))):
        df = pd.read_parquet(f, columns=cols)
        st.append(np.stack(df["observation.state"].values))
        ac.append(np.stack(df["action"].values))
        ep.append(df["episode_index"].values)
        fi.append(df["frame_index"].values)
    return (np.concatenate(st).astype(np.float32), np.concatenate(ac).astype(np.float32),
            np.concatenate(ep).astype(np.int64), np.concatenate(fi).astype(np.int64))


def _fk_all(x14, fk, bs=8192):
    out = []
    for i in range(0, len(x14), bs):
        Tr, Tl = fk.both(torch.from_numpy(x14[i:i + bs]))
        out.append(torch.stack([Tr, Tl], 1).numpy())
    return np.concatenate(out).astype(np.float32)


def _q_range(x):
    lo, hi = np.quantile(x, 0.01, axis=0), np.quantile(x, 0.99, axis=0)
    span = hi - lo
    span[span < 1e-6] = 1.0
    return lo.astype(np.float32), span.astype(np.float32)


class YAMData(torch.utils.data.Dataset):
    def __init__(self, root, rep, chunk, cams, hw, cache_dir, stats=None):
        self.root = Path(root)
        self.split, self.cache_dir = self.root.name, cache_dir
        self.rep, self.chunk, self.cams, self.hw = rep, chunk, tuple(cams), tuple(hw)
        self.st, self.ac, self.ep, self.fi = _load(root)
        fk = YAMFK()
        self.Ts, self.Ta = _fk_all(self.st, fk), _fk_all(self.ac, fk)
        n = len(self.ep)
        self.starts = np.where(self.ep[:n - chunk + 1] == self.ep[chunk - 1:])[0]
        if stats is None:
            sub = self.starts if len(self.starts) <= 20000 else \
                np.random.default_rng(0).choice(self.starts, 20000, replace=False)
            tgt = self._targets(sub).reshape(-1, rp.target_dim(rep))
            stats = {"t": _q_range(tgt), "s": _q_range(self.st)}
        self.stats = stats
        self.mm = {c: self._open(c) for c in self.cams}

    def _open(self, cam):
        path = cache_file(self.cache_dir, self.split, cam, self.hw)
        if not path.exists():
            raise FileNotFoundError(f"missing frame cache {path}; run `python precompute.py`")
        return np.memmap(path, dtype=np.uint8, mode="r", shape=(len(self.ep),) + self.hw + (3,))

    def _win(self, starts):
        idx = starts[:, None] + np.arange(self.chunk)
        return self.Ts[starts], self.Ta[idx], self.ac[idx]

    def _targets(self, starts):
        Ts, Ta, ac = self._win(starts)
        return rp.to_target(Ts, Ta, ac, self.rep)

    def _norm(self, x, key):
        lo, span = self.stats[key]
        return (x - lo) / span * 2 - 1

    def _img(self, cam, t):
        x = torch.from_numpy(np.array(self.mm[cam][t])).permute(2, 0, 1).float() / 255
        return (x - MEAN) / STD

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, i):
        t = int(self.starts[i])
        tgt = self._norm(self._targets(np.array([t]))[0], "t")
        s = self._norm(self.st[t], "s")
        imgs = torch.stack([self._img(c, t) for c in self.cams])
        return imgs, torch.from_numpy(s), torch.from_numpy(tgt.astype(np.float32)), t
