"""Differentiate representations by WHERE they fail (per-pose error vs covariates).

Two failure-mode plots, mirroring evaluate()'s decode but recording per-pose (not aggregate):
  - diff_motion:  translation error vs chunk displacement-from-current-pose. Delta's advantage
                  should be largest for near-stationary steps and shrink as motion grows.
  - diff_gimbal:  rotation error vs |target pitch| (XYZ euler). abs_euler should rise toward the
                  gimbal singularity (pitch->90 deg) while continuous 6d/svd9 stay flat.
Covariates come from the poses (rep-independent) and are aligned to errors via the window index t.
`python differentiate.py` uses the default rep set. Run where there's internet + a GPU.
"""
import os
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from scipy.spatial.transform import Rotation as Rot
from omegaconf import OmegaConf
import wandb

from data import YAMData
from model import ActLite
from fk import YAMFK
from rotations import geodesic
import reps as rp

CFG = OmegaConf.load("config.yaml")
DROOT = os.path.expanduser(CFG.data.root)
CAMS, HW, CH = list(CFG.data.cameras), tuple(CFG.data.image_size), CFG.data.chunk
CKROOT = os.path.expanduser(CFG.train.ckpt_dir)
CDIR = os.path.expanduser(CFG.data.cache_dir)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
PROJ = f"{CFG.wandb.entity}/{CFG.wandb.project}"


def cget(c, *p):
    for k in p:
        c = c[k]
    return c


@torch.no_grad()
def per_pose(name, fk):
    api = wandb.Api()
    r = [x for g in ["rep_ablation", "size_sweep"]
         for x in api.runs(PROJ, filters={"group": g}) if x.name == name][0]
    c = r.config
    rep = {k: cget(c, "rep", k) for k in ("space", "frame", "rot")}
    tr = YAMData(f"{DROOT}/{CFG.data.train_set}", rep, CH, CAMS, HW, CDIR)
    te = YAMData(f"{DROOT}/{CFG.data.test_set}", rep, CH, CAMS, HW, CDIR, stats=tr.stats)
    dl = DataLoader(te, batch_size=64, num_workers=4)
    model = ActLite(rp.target_dim(rep), CH, len(CAMS), HW, d=cget(c, "model", "d_model"),
                    n_enc=cget(c, "model", "n_enc_layers"), n_dec=cget(c, "model", "n_dec_layers"),
                    nhead=cget(c, "model", "n_heads")).to(DEV)
    model.load_state_dict(torch.load(f"{CKROOT}/{name}/best.pt", map_location=DEV))
    model.eval()
    lo, span = te.stats["t"]
    et, er, disp, pitch = [], [], [], []
    for images, state, target, t in dl:
        pred, _ = model(images.to(DEV), state.to(DEV))
        praw = ((pred.cpu().numpy() + 1) / 2 * span + lo).astype(np.float32)
        t = t.numpy()
        Ta = te.Ta[t[:, None] + np.arange(CH)]                       # (B,K,2,4,4)
        Ts = te.Ts[t]                                                # (B,2,4,4)
        if rep["space"] == "joint":
            B, K, _ = praw.shape
            Tr_, Tl_ = fk.both(torch.from_numpy(praw.reshape(B * K, 14)))
            dec = [(Tr_.numpy().reshape(B, K, 4, 4)[..., :3, 3], Tr_.numpy().reshape(B, K, 4, 4)[..., :3, :3]),
                   (Tl_.numpy().reshape(B, K, 4, 4)[..., :3, 3], Tl_.numpy().reshape(B, K, 4, 4)[..., :3, :3])]
        else:
            dec = [(pos, R) for pos, R, _ in rp.decode_to_se3(praw, Ts, rep)]
        for a in range(2):
            pos, R = dec[a]
            et.append(np.linalg.norm(pos - Ta[:, :, a, :3, 3], axis=-1).ravel())
            er.append(np.degrees(geodesic(R, Ta[:, :, a, :3, :3])).ravel())
            disp.append(np.linalg.norm(Ta[:, :, a, :3, 3] - Ts[:, None, a, :3, 3], axis=-1).ravel())
            eul = Rot.from_matrix(Ta[:, :, a, :3, :3].reshape(-1, 3, 3)).as_euler("XYZ")
            pitch.append(np.abs(np.degrees(eul[:, 1])))
    print(f"{name}: {sum(len(x) for x in et)} poses", flush=True)
    return tuple(np.concatenate(v) for v in (et, er, disp, pitch))


def binline(ax, x, y, hi, label):
    edges = np.linspace(0, hi, 13)
    idx = np.digitize(x, edges)
    xs = [(edges[b - 1] + edges[b]) / 2 for b in range(1, 13) if (idx == b).sum() > 50]
    ys = [y[idx == b].mean() for b in range(1, 13) if (idx == b).sum() > 50]
    ax.plot(xs, ys, marker="o", ms=3, lw=1.6, label=label)


def main():
    fk = YAMFK(device="cpu")
    names = ["eef_del_6d", "eef_abs_6d", "eef_abs_euler", "eef_abs_svd9"]
    data = {n: per_pose(n, fk) for n in names}

    fig, ax = plt.subplots(figsize=(6.6, 4.5))
    hi = np.quantile(data["eef_del_6d"][2], 0.98)
    for n in ["eef_del_6d", "eef_abs_6d"]:
        et, _, dsp, _ = data[n]; binline(ax, dsp, et, hi, n)
    ax.set(xlabel="chunk displacement from current pose (m)", ylabel="translation error (m)",
           title="Delta's win is localized to low-motion steps")
    ax.grid(alpha=.3); ax.legend()
    fig.tight_layout(); fig.savefig("plots/diff_motion.png", dpi=130); print("wrote plots/diff_motion.png")

    fig, ax = plt.subplots(figsize=(6.6, 4.5))
    for n in ["eef_abs_euler", "eef_abs_6d", "eef_abs_svd9"]:
        _, err, _, pit = data[n]; binline(ax, pit, err, 90, n)
    ax.axvline(90, color="r", ls=":", lw=1.2, label="euler gimbal (pitch=90°)")
    ax.set(xlabel="|target pitch| (deg, XYZ euler)", ylabel="rotation error (deg)",
           title="Euler rotation error near the gimbal singularity vs continuous encodings")
    ax.grid(alpha=.3); ax.legend()
    fig.tight_layout(); fig.savefig("plots/diff_gimbal.png", dpi=130); print("wrote plots/diff_gimbal.png")


if __name__ == "__main__":
    main()
