"""Minimal time-series JEPA that predicts *future* latent states.

    x_ctx ──► context encoder (trainable) ──► z_ctx ─┐
                                                     ├─► predictor ──► ẑ_tgt ─┐
                 learned query tokens @ future pos ──┘                        ├─► loss = SmoothL1(ẑ_tgt, sg(z_tgt))
    x_tgt ──► target encoder (EMA of context encoder, no grad) ──► z_tgt ─────┘

* Tokens are non-overlapping patches (Conv1d with kernel = stride = patch_len).
* Positions are absolute patch indices within the window, so the predictor knows
  how far into the future each query is (gap + offset).
* Target latents are layer-normed (as in I-JEPA / V-JEPA) before the loss.
* Invalid (non-wear) patches are masked from attention and from the loss.
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class JEPAConfig:
    in_channels: int = 10
    patch_len: int = 120
    ctx_patches: int = 144
    gap_patches: int = 0
    tgt_patches: int = 36
    d_model: int = 128
    depth: int = 4
    n_heads: int = 4
    mlp_ratio: float = 4.0
    dropout: float = 0.0
    pred_d_model: int = 96
    pred_depth: int = 2
    target_input: str = "target_only"  # or "full": target encoder sees ctx+gap+tgt
    loss: str = "smooth_l1"            # or "mse"
    var_reg: float = 0.0               # optional VICReg-style variance term on predictions

    @property
    def max_patches(self) -> int:
        return self.ctx_patches + self.gap_patches + self.tgt_patches


def sincos_pos(n: int, d: int) -> torch.Tensor:
    pos = torch.arange(n, dtype=torch.float32)[:, None]
    div = torch.exp(torch.arange(0, d, 2, dtype=torch.float32) * (-math.log(10000.0) / d))
    pe = torch.zeros(n, d)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div[: d // 2])
    return pe


class PatchEmbed(nn.Module):
    def __init__(self, c_in: int, d: int, patch_len: int):
        super().__init__()
        self.proj = nn.Conv1d(c_in, d, kernel_size=patch_len, stride=patch_len)

    def forward(self, x):  # x: (B, T, C)
        return self.proj(x.transpose(1, 2)).transpose(1, 2)  # (B, N, D)


def _blocks(d, depth, heads, mlp_ratio, dropout):
    layer = nn.TransformerEncoderLayer(d, heads, int(d * mlp_ratio), dropout, batch_first=True,
                                       norm_first=True, activation="gelu")
    return nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)


class Encoder(nn.Module):
    def __init__(self, cfg: JEPAConfig):
        super().__init__()
        self.patch = PatchEmbed(cfg.in_channels, cfg.d_model, cfg.patch_len)
        self.register_buffer("pos", sincos_pos(cfg.max_patches, cfg.d_model), persistent=False)
        self.blocks = _blocks(cfg.d_model, cfg.depth, cfg.n_heads, cfg.mlp_ratio, cfg.dropout)
        self.norm = nn.LayerNorm(cfg.d_model)

    def forward(self, x, pos_offset: int = 0, pad_mask=None):
        """x: (B, T, C); pad_mask: (B, N) True = ignore. Returns (B, N, D)."""
        z = self.patch(x)
        z = z + self.pos[pos_offset:pos_offset + z.shape[1]]
        if pad_mask is not None and pad_mask.all(1).any():  # avoid all-masked rows (NaN)
            pad_mask = pad_mask.clone()
            pad_mask[pad_mask.all(1), 0] = False
        return self.norm(self.blocks(z, src_key_padding_mask=pad_mask))


class Predictor(nn.Module):
    def __init__(self, cfg: JEPAConfig):
        super().__init__()
        self.cfg = cfg
        self.inp = nn.Linear(cfg.d_model, cfg.pred_d_model)
        self.query = nn.Parameter(torch.zeros(1, 1, cfg.pred_d_model))
        nn.init.trunc_normal_(self.query, std=0.02)
        self.register_buffer("pos", sincos_pos(cfg.max_patches, cfg.pred_d_model), persistent=False)
        self.blocks = _blocks(cfg.pred_d_model, cfg.pred_depth, max(1, cfg.n_heads), cfg.mlp_ratio, cfg.dropout)
        self.norm = nn.LayerNorm(cfg.pred_d_model)
        self.out = nn.Linear(cfg.pred_d_model, cfg.d_model)

    def forward(self, z_ctx, ctx_pad=None):
        B, Nc, _ = z_ctx.shape
        c = self.cfg
        h = self.inp(z_ctx) + self.pos[:Nc]
        t0 = c.ctx_patches + c.gap_patches
        q = self.query.expand(B, c.tgt_patches, -1) + self.pos[t0:t0 + c.tgt_patches]
        seq = torch.cat([h, q], 1)
        pad = None
        if ctx_pad is not None:
            pad = torch.cat([ctx_pad, torch.zeros(B, c.tgt_patches, dtype=torch.bool, device=z_ctx.device)], 1)
        y = self.norm(self.blocks(seq, src_key_padding_mask=pad))
        return self.out(y[:, Nc:])


class TimeSeriesJEPA(nn.Module):
    def __init__(self, cfg: JEPAConfig):
        super().__init__()
        self.cfg = cfg
        self.context_encoder = Encoder(cfg)
        self.target_encoder = copy.deepcopy(self.context_encoder)
        for p in self.target_encoder.parameters():
            p.requires_grad_(False)
        self.predictor = Predictor(cfg)

    def split(self, x):
        P, c = self.cfg.patch_len, self.cfg
        n_ctx, n_gap = c.ctx_patches * P, c.gap_patches * P
        return x[:, :n_ctx], x[:, n_ctx + n_gap:n_ctx + n_gap + c.tgt_patches * P]

    def forward(self, x, valid=None):
        """x: (B, T, C) window; valid: (B, n_patches) bool. Returns (loss, stats dict)."""
        c = self.cfg
        x_ctx, x_tgt = self.split(x)
        if valid is None:
            valid = torch.ones(x.shape[0], c.max_patches, dtype=torch.bool, device=x.device)
        v_ctx = valid[:, :c.ctx_patches]
        t0 = c.ctx_patches + c.gap_patches
        v_tgt = valid[:, t0:t0 + c.tgt_patches]

        with torch.no_grad():
            if c.target_input == "full":
                z_all = self.target_encoder(x[:, : c.max_patches * c.patch_len], 0, ~valid)
                z_tgt = z_all[:, t0:t0 + c.tgt_patches]
            else:
                z_tgt = self.target_encoder(x_tgt, t0, ~v_tgt)
            z_tgt = F.layer_norm(z_tgt, z_tgt.shape[-1:])

        z_ctx = self.context_encoder(x_ctx, 0, ~v_ctx)
        z_hat = self.predictor(z_ctx, ~v_ctx)

        lossfn = F.smooth_l1_loss if c.loss == "smooth_l1" else F.mse_loss
        per = lossfn(z_hat, z_tgt, reduction="none").mean(-1)  # (B, Nt)
        m = v_tgt.float()
        loss = (per * m).sum() / m.sum().clamp_min(1)
        if c.var_reg > 0:
            std = z_hat.reshape(-1, z_hat.shape[-1]).std(0)
            loss = loss + c.var_reg * F.relu(1 - std).mean()
        with torch.no_grad():
            stats = {
                "loss": loss.detach(),
                "z_ctx_std": z_ctx.reshape(-1, z_ctx.shape[-1]).std(0).mean(),   # collapse monitor
                "z_tgt_std": z_tgt.reshape(-1, z_tgt.shape[-1]).std(0).mean(),
                "pred_std": z_hat.reshape(-1, z_hat.shape[-1]).std(0).mean(),
            }
        return loss, stats

    @torch.no_grad()
    def ema_update(self, momentum: float):
        for pc, pt in zip(self.context_encoder.parameters(), self.target_encoder.parameters()):
            pt.mul_(momentum).add_(pc.detach(), alpha=1 - momentum)

    @torch.no_grad()
    def embed(self, x_ctx, valid_ctx=None, pool: str = "mean", encoder: str = "target"):
        """Window embedding from the context part: (B, D). Target (EMA) encoder by default."""
        enc = self.target_encoder if encoder == "target" else self.context_encoder
        pad = None if valid_ctx is None else ~valid_ctx
        z = enc(x_ctx, 0, pad)
        if pool == "mean":
            if valid_ctx is None:
                return z.mean(1)
            w = valid_ctx.float().unsqueeze(-1)
            return (z * w).sum(1) / w.sum(1).clamp_min(1)
        return z

    def param_counts(self) -> dict[str, int]:
        n = lambda m: sum(p.numel() for p in m.parameters())
        return {"context_encoder": n(self.context_encoder), "target_encoder": n(self.target_encoder),
                "predictor": n(self.predictor)}


def ema_schedule(step: int, total: int, start: float = 0.996, end: float = 1.0) -> float:
    """Cosine ramp of EMA momentum from start to end over training (BYOL / I-JEPA)."""
    if total <= 1:
        return end
    return end - (end - start) * (math.cos(math.pi * min(step, total) / total) + 1) / 2
