"""Train ACT-lite for one action representation. `python train.py [key=val ...]` overrides config.yaml.

Logs per-rep test MSE (normalized target space) plus the cross-rep-comparable metric:
translation error (m) and geodesic rotation error (deg), obtained by decoding every
representation back to the same absolute per-arm EEF pose.
"""
import os
import time
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from omegaconf import OmegaConf
import wandb

from data import YAMData
from model import ActLite
from fk import YAMFK
from rotations import geodesic
import reps as rp


@torch.no_grad()
def evaluate(model, ds, dl, rep, chunk, fk, device):
    model.eval()
    lo, span = ds.stats["t"]
    mse, te, re = [], [], []
    for images, state, target, t in dl:
        pred, _ = model(images.to(device), state.to(device))
        pred = pred.cpu()
        mse.append(float(((pred - target) ** 2).mean()))
        praw = ((pred.numpy() + 1) / 2 * span + lo).astype(np.float32)
        t = t.numpy()
        Ta_gt = ds.Ta[t[:, None] + np.arange(chunk)]          # (B,chunk,2,4,4)
        if rep["space"] == "joint":
            B, K, _ = praw.shape
            Tr, Tl = fk.both(torch.from_numpy(praw.reshape(B * K, 14)))
            poses = [Tr.numpy().reshape(B, K, 4, 4), Tl.numpy().reshape(B, K, 4, 4)]
            for a in range(2):
                M = poses[a]
                te.append(np.linalg.norm(M[..., :3, 3] - Ta_gt[:, :, a, :3, 3], axis=-1))
                re.append(np.degrees(geodesic(M[..., :3, :3], Ta_gt[:, :, a, :3, :3])))
        else:
            for a, (pos, R, _) in enumerate(rp.decode_to_se3(praw, ds.Ts[t], rep)):
                te.append(np.linalg.norm(pos - Ta_gt[:, :, a, :3, 3], axis=-1))
                re.append(np.degrees(geodesic(R, Ta_gt[:, :, a, :3, :3])))
    model.train()
    cat = lambda xs: np.concatenate([x.ravel() for x in xs]).mean()
    return float(np.mean(mse)), float(cat(te)), float(cat(re))


def main():
    cfg = OmegaConf.merge(OmegaConf.load("config.yaml"), OmegaConf.from_cli())
    torch.manual_seed(cfg.train.seed)
    np.random.seed(cfg.train.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rep = {"space": cfg.rep.space, "frame": cfg.rep.frame, "rot": cfg.rep.rot}
    droot = os.path.expanduser(cfg.data.root)
    cams, hw, chunk = list(cfg.data.cameras), tuple(cfg.data.image_size), cfg.data.chunk

    cdir = os.path.expanduser(cfg.data.cache_dir)
    train = YAMData(f"{droot}/{cfg.data.train_set}", rep, chunk, cams, hw, cdir)
    test = YAMData(f"{droot}/{cfg.data.test_set}", rep, chunk, cams, hw, cdir, stats=train.stats)
    dl = DataLoader(train, batch_size=cfg.train.batch_size, shuffle=True, drop_last=True,
                    num_workers=cfg.train.num_workers, persistent_workers=True, pin_memory=True)
    # fixed random subsets spanning all episodes → unbiased, low-variance eval curves
    rng = np.random.default_rng(0)
    n_ev = cfg.train.eval_batches * cfg.train.batch_size
    sub = lambda ds: Subset(ds, rng.choice(len(ds), min(n_ev, len(ds)), replace=False))
    dlt = DataLoader(sub(test), batch_size=cfg.train.batch_size, num_workers=2, persistent_workers=True)
    dltr = DataLoader(sub(train), batch_size=cfg.train.batch_size, num_workers=2, persistent_workers=True)

    model = ActLite(rp.target_dim(rep), chunk, len(cams), hw, d=cfg.model.d_model,
                    n_enc=cfg.model.n_enc_layers, n_dec=cfg.model.n_dec_layers, nhead=cfg.model.n_heads,
                    cvae=cfg.model.cvae.enabled, latent=cfg.model.cvae.latent_dim).to(device)
    nparam = sum(p.numel() for p in model.parameters())
    print(f"params: {nparam/1e6:.1f}M  target_dim={rp.target_dim(rep)}  device={device}")
    fk = YAMFK(device="cpu")
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.train.lr, weight_decay=cfg.train.weight_decay)
    lossfn = torch.nn.L1Loss() if cfg.train.loss == "l1" else torch.nn.MSELoss()

    wandb.init(project=cfg.wandb.project, entity=cfg.wandb.entity, name=cfg.wandb.name,
               group=cfg.wandb.group, config=OmegaConf.to_container(cfg, resolve=True))
    wandb.summary["n_params_M"] = nparam / 1e6
    ckdir = os.path.join(os.path.expanduser(cfg.train.ckpt_dir), cfg.wandb.name)
    os.makedirs(ckdir, exist_ok=True)

    best, step, t0, it = 1e9, 0, time.time(), iter(dl)
    while step < cfg.train.steps:
        try:
            images, state, target, _ = next(it)
        except StopIteration:
            it = iter(dl)
            images, state, target, _ = next(it)
        images, state, target = images.to(device), state.to(device), target.to(device)
        pred, kl = model(images, state, target)
        loss = lossfn(pred, target)
        if kl is not None:
            loss = loss + cfg.model.cvae.kl_weight * kl
        opt.zero_grad()
        loss.backward()
        opt.step()
        step += 1
        if step % 50 == 0:
            wandb.log({"train/loss": float(loss), "train/steps_per_s": step / (time.time() - t0)}, step=step)
        if step == 1 or step % cfg.train.eval_every == 0:
            m, tr, ro = evaluate(model, test, dlt, rep, chunk, fk, device)
            mt, trt, rot = evaluate(model, train, dltr, rep, chunk, fk, device)
            wandb.log({"test/mse": m, "test/trans_err_m": tr, "test/rot_err_deg": ro,
                       "train/mse": mt, "train/trans_err_m": trt, "train/rot_err_deg": rot}, step=step)
            sd = model.state_dict()
            torch.save(sd, f"{ckdir}/latest.pt")
            if step % cfg.train.ckpt_every == 0:
                torch.save(sd, f"{ckdir}/step{step:06d}.pt")
            if m < best:
                best = m
                torch.save(sd, f"{ckdir}/best.pt")
    wandb.finish()


if __name__ == "__main__":
    main()
