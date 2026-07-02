"""Predecode YAM camera videos to per-split, per-cam uint8 memmaps at the training resolution.

decord VideoReaders are far too memory-heavy to hold open at train time (one reader per
(cam, episode) OOMs a 64 GB node), so we decode once here. Frames are indexed by global row
(same concatenation order as data._load), resized to `hw`, stored HWC uint8. Run on a CPU node.
"""
import os
import glob
from pathlib import Path
from multiprocessing import Pool

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from decord import VideoReader
from omegaconf import OmegaConf

from data import cache_file

CFG = OmegaConf.load(Path(__file__).resolve().parent / "config.yaml")
RAW = Path(os.path.expanduser(CFG.data.root))
CACHE = os.path.expanduser(CFG.data.cache_dir)
CAMS = list(CFG.data.cameras)
HW = tuple(CFG.data.image_size)


def build(task):
    split, cam, f, off, n, N = task
    root = RAW / split
    fis = pd.read_parquet(f, columns=["frame_index"])["frame_index"].values
    assert len(fis) == n
    e = int(Path(f).stem.split("_")[1])
    vr = VideoReader(str(root / f"videos/observation.images.{cam}/chunk-000/episode_{e:06d}.mp4"))
    assert int(fis.max()) < len(vr), f"{split}/{cam}/ep{e}: fidx {fis.max()} >= nframes {len(vr)}"
    mm = np.memmap(cache_file(CACHE, split, cam, HW), dtype=np.uint8, mode="r+", shape=(N,) + HW + (3,))
    for i in range(0, n, 256):
        fr = vr.get_batch(fis[i:i + 256].tolist()).asnumpy()
        x = torch.from_numpy(fr).permute(0, 3, 1, 2).float().div_(255)
        x = F.interpolate(x, size=HW, mode="bilinear", align_corners=False)
        x = x.mul_(255).round_().clamp_(0, 255).byte().permute(0, 2, 3, 1).contiguous().numpy()
        mm[off + i:off + i + len(x)] = x
    mm.flush()
    return split, cam, e


def main():
    os.makedirs(CACHE, exist_ok=True)
    for split in [CFG.data.train_set, CFG.data.test_set]:
        pq = sorted(glob.glob(str(RAW / split / "data/chunk-*/episode_*.parquet")))
        lens = [len(pd.read_parquet(f, columns=["frame_index"])) for f in pq]
        offs = np.cumsum([0] + lens)
        N = int(offs[-1])
        tasks = []
        for cam in CAMS:
            np.memmap(cache_file(CACHE, split, cam, HW), dtype=np.uint8, mode="w+",
                      shape=(N,) + HW + (3,)).flush()
            tasks += [(split, cam, f, int(o), int(n), N) for f, o, n in zip(pq, offs[:-1], lens)]
        print(f"{split}: {len(pq)} episodes, {N} frames, {len(tasks)} tasks", flush=True)
        done = 0
        with Pool(8) as p:
            for _ in p.imap_unordered(build, tasks):
                done += 1
                if done % 50 == 0:
                    print(f"  {done}/{len(tasks)}", flush=True)
        print(f"{split}: done", flush=True)


if __name__ == "__main__":
    main()
