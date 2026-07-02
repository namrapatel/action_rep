"""Full-test eval of each run's best.pt → rigorous headline numbers (common EEF space).

Reads each run's config from wandb (single source of truth for rep + model dims), rebuilds the
train dataset for its rep-specific norm stats, loads best.pt, and evaluates on the ENTIRE test
set. `python eval_final.py [name ...]` restricts to given run names. Run where there's internet.
"""
import os
import sys
import json
import torch
from torch.utils.data import DataLoader
from omegaconf import OmegaConf
import wandb

from data import YAMData
from model import ActLite
from fk import YAMFK
import reps as rp
from train import evaluate

CFG = OmegaConf.load("config.yaml")
DROOT = os.path.expanduser(CFG.data.root)
CAMS, HW, CHUNK = list(CFG.data.cameras), tuple(CFG.data.image_size), CFG.data.chunk
CKROOT = os.path.expanduser(CFG.train.ckpt_dir)
CDIR = os.path.expanduser(CFG.data.cache_dir)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
PROJ = f"{CFG.wandb.entity}/{CFG.wandb.project}"


def cget(c, *path):
    for p in path:
        c = c[p]
    return c


def main():
    want = set(sys.argv[1:])
    fk = YAMFK(device="cpu")
    api = wandb.Api()
    runs = [r for g in ["rep_ablation", "size_sweep"]
            for r in api.runs(PROJ, filters={"group": g})]
    out = {}
    for r in runs:
        if want and r.name not in want:
            continue
        ckpt = f"{CKROOT}/{r.name}/best.pt"
        if not os.path.exists(ckpt):
            print(f"{r.name:14} no best.pt yet", flush=True)
            continue
        c = r.config
        rep = {k: cget(c, "rep", k) for k in ("space", "frame", "rot")}
        tr = YAMData(f"{DROOT}/{CFG.data.train_set}", rep, CHUNK, CAMS, HW, CDIR)
        te = YAMData(f"{DROOT}/{CFG.data.test_set}", rep, CHUNK, CAMS, HW, CDIR, stats=tr.stats)
        dl = DataLoader(te, batch_size=64, num_workers=4)
        model = ActLite(rp.target_dim(rep), CHUNK, len(CAMS), HW, d=cget(c, "model", "d_model"),
                        n_enc=cget(c, "model", "n_enc_layers"), n_dec=cget(c, "model", "n_dec_layers"),
                        nhead=cget(c, "model", "n_heads")).to(DEVICE)
        model.load_state_dict(torch.load(ckpt, map_location=DEVICE))
        m, t, ro = evaluate(model, te, dl, rep, CHUNK, fk, DEVICE)
        out[r.name] = dict(mse=m, trans_m=t, rot_deg=ro, n=len(te))
        print(f"{r.name:14} full-test  mse={m:.5f}  trans={t:.4f}m  rot={ro:.2f}deg  (N={len(te)})", flush=True)
    os.makedirs("plots", exist_ok=True)
    json.dump(out, open("plots/final_eval.json", "w"), indent=2)
    print("wrote plots/final_eval.json", flush=True)


if __name__ == "__main__":
    main()
