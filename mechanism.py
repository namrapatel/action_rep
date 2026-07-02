"""Mechanism: why does delta beat absolute? Regression error scales with target spread.

A regressor's floor tracks how spread-out its target is: predicting the mean already costs
~one std, so a target with small spread is intrinsically easy. This measures the *physical*
spread of each frame's EEF target (= the predict-the-mean baseline error) and compares it to
the model's actual test error. Delta targets sit near the current pose -> tiny spread -> low
error; absolute targets span the workspace -> large spread -> higher error. The rotation
encoding does not change the underlying target, so spread depends only on the frame (abs/del).
"""
import os
import json
import numpy as np
from omegaconf import OmegaConf

from data import YAMData
from reps import ARMS
from rotations import geodesic

CFG = OmegaConf.load("config.yaml")
DROOT = os.path.expanduser(CFG.data.root)
CAMS, HW, CH = list(CFG.data.cameras), tuple(CFG.data.image_size), CFG.data.chunk
CDIR = os.path.expanduser(CFG.data.cache_dir)


def chordal_mean(R):                       # (M,3,3) -> mean rotation, SVD-projected to SO(3)
    U, _, Vt = np.linalg.svd(R.mean(0))
    return U @ np.diag([1.0, 1.0, np.linalg.det(U @ Vt)]) @ Vt


def spread(pos, R):
    trans = np.sqrt(((pos - pos.mean(0)) ** 2).sum(1).mean())          # RMS dist from mean (m)
    rot = np.degrees(np.sqrt((geodesic(R, chordal_mean(R)[None]) ** 2).mean()))  # RMS geodesic (deg)
    return float(trans), float(rot)


def main():
    ds = YAMData(f"{DROOT}/{CFG.data.test_set}", {"space": "eef", "frame": "abs", "rot": "6d"},
                 CH, CAMS, HW, CDIR)
    rng = np.random.default_rng(0)
    starts = rng.choice(ds.starts, min(5000, len(ds.starts)), replace=False)
    idx = starts[:, None] + np.arange(CH)                              # (M, CH)

    ap, aR, dp, dR = [], [], [], []
    for arm, _ in ARMS:
        Taw = ds.Ta[idx, arm]                                          # (M, CH, 4, 4)
        Tsw = ds.Ts[starts, arm]                                       # (M, 4, 4)
        rel = np.linalg.inv(Tsw)[:, None] @ Taw                        # delta = inv(state) @ action
        ap.append(Taw[..., :3, 3].reshape(-1, 3)); aR.append(Taw[..., :3, :3].reshape(-1, 3, 3))
        dp.append(rel[..., :3, 3].reshape(-1, 3)); dR.append(rel[..., :3, :3].reshape(-1, 3, 3))
    sp = {"abs": spread(np.concatenate(ap), np.concatenate(aR)),
          "delta": spread(np.concatenate(dp), np.concatenate(dR))}

    ev = json.load(open("plots/final_eval.json"))
    err = {"abs": (ev["eef_abs_6d"]["trans_m"], ev["eef_abs_6d"]["rot_deg"]),
           "delta": (ev["eef_del_6d"]["trans_m"], ev["eef_del_6d"]["rot_deg"])}

    print(f"{'frame':6} {'trans_spread_m':>15} {'trans_err_m':>12} {'t_ratio':>8}"
          f" | {'rot_spread_deg':>15} {'rot_err_deg':>12} {'r_ratio':>8}")
    out = {}
    for f in ("abs", "delta"):
        st, sr = sp[f]; et, er = err[f]
        print(f"{f:6} {st:15.4f} {et:12.4f} {et/st:8.2f} | {sr:15.2f} {er:12.2f} {er/sr:8.2f}")
        out[f] = dict(trans_spread_m=st, trans_err_m=et, rot_spread_deg=sr, rot_err_deg=er)
    tr = sp["abs"][0] / sp["delta"][0]; rr = sp["abs"][1] / sp["delta"][1]
    print(f"\nabsolute target spread is {tr:.1f}x (trans) / {rr:.1f}x (rot) that of delta")
    out["spread_ratio"] = dict(trans=tr, rot=rr)
    json.dump(out, open("plots/mechanism.json", "w"), indent=2)
    print("wrote plots/mechanism.json")


if __name__ == "__main__":
    main()
