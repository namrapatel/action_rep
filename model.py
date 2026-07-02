"""ACT-lite: shared ResNet18 over cameras + proprio state -> transformer -> action chunk.
The CVAE latent is optional (a train-time action encoder); disabled => deterministic.
"""
import torch
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights
from einops import rearrange, repeat


class ActLite(nn.Module):
    def __init__(self, rep_dim, chunk, n_cam, hw, d=256, n_enc=4, n_dec=4, nhead=8,
                 state_dim=14, cvae=False, latent=32, dropout=0.1):
        super().__init__()
        bb = resnet18(weights=ResNet18_Weights.DEFAULT)
        self.backbone = nn.Sequential(*list(bb.children())[:-2])
        with torch.no_grad():
            fh, fw = self.backbone(torch.zeros(1, 3, *hw)).shape[-2:]
        self.img_proj = nn.Conv2d(512, d, 1)
        self.state_proj = nn.Linear(state_dim, d)
        self.cam_emb = nn.Parameter(torch.zeros(n_cam, d))
        n_ctx = n_cam * fh * fw + 1 + (1 if cvae else 0)
        self.pos = nn.Parameter(torch.randn(1, n_ctx, d) * 0.02)
        self.query = nn.Parameter(torch.randn(chunk, d) * 0.02)
        el = nn.TransformerEncoderLayer(d, nhead, 4 * d, dropout, batch_first=True)
        self.encoder = nn.TransformerEncoder(el, n_enc)
        dl = nn.TransformerDecoderLayer(d, nhead, 4 * d, dropout, batch_first=True)
        self.decoder = nn.TransformerDecoder(dl, n_dec)
        self.head = nn.Linear(d, rep_dim)
        self.cvae, self.latent = cvae, latent
        if cvae:
            self.act_proj = nn.Linear(rep_dim, d)
            self.cls = nn.Parameter(torch.randn(1, 1, d) * 0.02)
            al = nn.TransformerEncoderLayer(d, nhead, 4 * d, dropout, batch_first=True)
            self.act_enc = nn.TransformerEncoder(al, 2)
            self.to_lat = nn.Linear(d, 2 * latent)
            self.from_lat = nn.Linear(latent, d)

    def _img_tokens(self, images):
        b, n = images.shape[:2]
        x = self.img_proj(self.backbone(rearrange(images, "b n c h w -> (b n) c h w")))
        x = rearrange(x, "(b n) d fh fw -> b n (fh fw) d", b=b, n=n) + self.cam_emb[None, :, None, :]
        return rearrange(x, "b n t d -> b (n t) d")

    def forward(self, images, state, target=None):
        b = state.shape[0]
        toks = [self._img_tokens(images), self.state_proj(state)[:, None]]
        kl = None
        if self.cvae:
            if self.training and target is not None:
                cls = repeat(self.cls, "1 1 d -> b 1 d", b=b)
                h = self.act_enc(torch.cat([cls, self.act_proj(target)], 1))[:, 0]
                mu, logvar = self.to_lat(h).chunk(2, dim=-1)
                z = mu + torch.randn_like(mu) * (0.5 * logvar).exp()
                kl = (-0.5 * (1 + logvar - mu ** 2 - logvar.exp())).sum(-1).mean()
            else:
                z = torch.zeros(b, self.latent, device=state.device)
            toks.append(self.from_lat(z)[:, None])
        mem = self.encoder(torch.cat(toks, dim=1) + self.pos)
        out = self.decoder(repeat(self.query, "k d -> b k d", b=b), mem)
        return self.head(out), kl
