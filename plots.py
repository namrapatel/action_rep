"""Fetch wandb runs + full-test eval and plot the cross-rep comparison + size sweep + mechanism.

All reps are decoded back to the same absolute per-arm EEF pose, so translation (m) and geodesic
rotation (deg) are the only fair cross-rep metrics; test/mse lives in each rep's own normalized
target space and is NOT comparable across reps (shown only per-rep / for the sweep). Curves come
from wandb history; the headline bars come from full-test eval (plots/final_eval.json).
"""
import os
import json
import colorsys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mc
from matplotlib.lines import Line2D
import numpy as np
import wandb
from omegaconf import OmegaConf

CFG = OmegaConf.load("config.yaml")
PROJ = f"{CFG.wandb.entity}/{CFG.wandb.project}"
OUT = "plots"
ENC = ["6d", "quat", "euler", "aa", "svd9"]          # rotation encodings (color)
FRAMES = [("abs", "-"), ("del", "--")]               # frame (line style / bar group)
BASE = {"6d": "tab:red", "quat": "tab:blue", "euler": "tab:green",  # one hue per encoding
        "aa": "tab:purple", "svd9": "tab:orange"}
LIGHT = {"abs": 0.66, "del": 0.34}                   # HLS lightness: abs light, del dark
SIZES = ["eef_abs_6d_S", "eef_abs_6d", "eef_abs_6d_L"]
os.makedirs(OUT, exist_ok=True)
api = wandb.Api()


def shade(c, l):                                     # same hue as c, set lightness l
    r, g, b = mc.to_rgb(c)
    h, _, s = colorsys.rgb_to_hls(r, g, b)
    return colorsys.hls_to_rgb(h, l, s)


def smooth(y, w=7):                                  # centered moving average (no lag)
    y = y.astype(float)
    n = len(y)
    if n < 3:
        return y
    half = min(w, n) // 2
    return np.array([y[max(0, i - half):min(n, i + half + 1)].mean() for i in range(n)])


def by_name(group):
    out = {}  # dedupe duplicate names -> keep the run with the most logged steps
    for r in api.runs(PROJ, filters={"group": group}):
        if r.name not in out or (r.lastHistoryStep or 0) > (out[r.name].lastHistoryStep or 0):
            out[r.name] = r
    return out


def series(run, key):
    h = run.history(keys=["_step", key], pandas=True).dropna()
    return h["_step"].values, h[key].values


def curves_fig(runs, path):
    # one figure, two panels (trans + rot): color = encoding, light = abs frame, dark = delta
    specs = [("test/trans_err_m", "EEF translation error (m)"),
             ("test/rot_err_deg", "EEF rotation error (deg)")]
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, (key, ylab) in zip(axs, specs):
        for e in ENC:
            for frame, _ in FRAMES:
                n = f"eef_{frame}_{e}"
                if n not in runs:
                    continue
                x, y = series(runs[n], key)
                ax.plot(x, smooth(y), color=shade(BASE[e], LIGHT[frame]), lw=1.7)
        if "jnt_abs" in runs:
            x, y = series(runs["jnt_abs"], key)
            ax.plot(x, smooth(y), color="0.15", ls=":", lw=1.8)
        ax.set(xlabel="training step", ylabel=ylab)
        ax.set_yscale("log"); ax.grid(alpha=.3)
    handles = [Line2D([0], [0], color=shade(BASE[e], 0.5), lw=3, label=e) for e in ENC]
    handles.append(Line2D([0], [0], color="0.15", ls=":", lw=2, label="joint (abs)"))
    fig.legend(handles=handles, ncol=6, fontsize=9, loc="upper center",
               title="color = rotation encoding      light line = absolute frame,  dark line = delta frame")
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    fig.savefig(path, dpi=140); print("wrote", path)


def cross_bar(ev):
    # headline: grouped bars, x=encoding, abs vs delta, from full-test eval
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
    w, xs = 0.38, np.arange(len(ENC))
    for k, (key, lab) in enumerate([("trans_m", "translation err (m)"), ("rot_deg", "rotation err (deg)")]):
        for i, (frame, _) in enumerate(FRAMES):
            vals = [ev.get(f"eef_{frame}_{e}", {}).get(key, np.nan) for e in ENC]
            b = ax[k].bar(xs + (i - .5) * w, vals, w, label=("absolute" if frame == "abs" else "delta"))
            for x, v in zip(xs + (i - .5) * w, vals):
                if not np.isnan(v):
                    ax[k].text(x, v, f"{v:.3g}", ha="center", va="bottom", fontsize=7)
        if "jnt_abs" in ev:
            ax[k].axhline(ev["jnt_abs"][key], color="k", ls=":", lw=1.4, label="jnt_abs")
        ax[k].set(xticks=xs, ylabel=lab); ax[k].set_xticklabels(ENC)
        ax[k].grid(alpha=.3, axis="y"); ax[k].legend(fontsize=8)
    fig.suptitle("Full-test error by action representation (common EEF space): abs vs delta × rotation encoding")
    fig.tight_layout(); fig.savefig(f"{OUT}/cross_bar.png", dpi=130); print("wrote", f"{OUT}/cross_bar.png")


def mechanism_fig(mech):
    fig, ax = plt.subplots(1, 2, figsize=(9, 4.2))
    for k, (sp, er, lab) in enumerate([("trans_spread_m", "trans_err_m", "translation (m)"),
                                       ("rot_spread_deg", "rot_err_deg", "rotation (deg)")]):
        frames = ["abs", "delta"]; xs = np.arange(2)
        ax[k].bar(xs - .2, [mech[f][sp] for f in frames], .4, label="target spread (predict-mean baseline)")
        ax[k].bar(xs + .2, [mech[f][er] for f in frames], .4, label="model error")
        ax[k].set(xticks=xs, ylabel=lab); ax[k].set_xticklabels(frames)
        ax[k].grid(alpha=.3, axis="y"); ax[k].legend(fontsize=8)
    fig.suptitle("Error tracks target spread: delta's target is intrinsically lower-variance")
    fig.tight_layout(); fig.savefig(f"{OUT}/mechanism.png", dpi=130); print("wrote", f"{OUT}/mechanism.png")


def main():
    reps = by_name("rep_ablation")
    swp = {**by_name("size_sweep"), **{k: v for k, v in reps.items() if k == "eef_abs_6d"}}

    curves_fig(reps, f"{OUT}/rep_curves.png")

    # size sweep: test MSE (same rep -> comparable)
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for n in SIZES:
        if n in swp:
            x, y = series(swp[n], "test/mse"); ax.plot(x, y, lw=1.6, label=n)
    ax.set(xlabel="training step", ylabel="test MSE (eef_abs_6d, S/M/L)")
    ax.set_yscale("log"); ax.grid(alpha=.3); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(f"{OUT}/size_sweep.png", dpi=130); print("wrote", f"{OUT}/size_sweep.png")

    # overfit: train (dashed) vs test (solid) MSE, representative subset for legibility
    fig, ax = plt.subplots(figsize=(7, 4.7))
    for i, n in enumerate(["jnt_abs", "eef_abs_6d", "eef_del_6d"]):
        if n not in reps:
            continue
        c = f"C{i}"
        xs, ys = series(reps[n], "test/mse"); ax.plot(xs, ys, c=c, lw=1.6, label=n)
        xt, yt = series(reps[n], "train/mse"); ax.plot(xt, yt, c=c, lw=1.2, ls="--")
    ax.set(xlabel="training step", ylabel="MSE (per-rep normalized target)")
    ax.set_yscale("log"); ax.grid(alpha=.3)
    ax.legend(fontsize=8, title="solid=test  dashed=train")
    fig.tight_layout(); fig.savefig(f"{OUT}/overfit.png", dpi=130); print("wrote", f"{OUT}/overfit.png")

    if os.path.exists(f"{OUT}/final_eval.json"):
        cross_bar(json.load(open(f"{OUT}/final_eval.json")))
    if os.path.exists(f"{OUT}/mechanism.json"):
        mechanism_fig(json.load(open(f"{OUT}/mechanism.json")))


if __name__ == "__main__":
    main()
