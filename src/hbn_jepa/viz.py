"""Plots for the prototyping notebook: architecture diagram, subject overview, live training curves."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


def _box(ax, x, y, w, h, text, fc, ec="#333", fs=9, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=fc, ec=ec, lw=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal", wrap=True)


def _arrow(ax, p0, p1, style="-|>", color="#333", ls="-", text=None, rad=0.0):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=12, color=color, lw=1.3,
                                 linestyle=ls, connectionstyle=f"arc3,rad={rad}"))
    if text:
        ax.text((p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2 + 0.12, text, ha="center", fontsize=8, color=color)


def draw_architecture(cfg: dict, n_channels: int | None = None, param_counts: dict | None = None,
                      step_sec: float = 5.0, ax=None):
    """Diagram of the JEPA with the current hyperparameters written on each block.

    ``cfg`` is the training config dict (sections window/model). Token counts and time spans
    are derived from patch_len * step_sec so you can see what a slider change means in hours.
    """
    w, m = cfg["window"], cfg["model"]
    P = w["patch_len"]
    hrs = lambda n: n * P * step_sec / 3600
    if ax is None:
        _, ax = plt.subplots(figsize=(12, 4.6))
    ax.set_xlim(0, 12)
    ax.set_ylim(0.7, 6.2)
    ax.axis("off")

    # timeline
    tot = w["ctx_patches"] + w["gap_patches"] + w["tgt_patches"]
    x0, W = 0.3, 11.4
    xc = x0 + W * w["ctx_patches"] / tot
    xg = xc + W * w["gap_patches"] / tot
    _box(ax, x0, 5.3, xc - x0, 0.6, f"context: {w['ctx_patches']} tokens = {hrs(w['ctx_patches']):.1f} h", "#cfe3ff")
    if w["gap_patches"]:
        _box(ax, xc, 5.3, xg - xc, 0.6, f"gap {hrs(w['gap_patches']):.1f} h", "#eeeeee", fs=8)
    _box(ax, xg, 5.3, x0 + W - xg, 0.6, f"future: {w['tgt_patches']} tok = {hrs(w['tgt_patches']):.1f} h", "#ffe0c2")
    ch = f"{n_channels} ch" if n_channels else ""
    ax.text(x0, 6.05, f"input window  ({ch}, 1 token = {P} steps = {P * step_sec / 60:.0f} min)", fontsize=9)

    pc = param_counts or {}
    fmt = lambda k: f"\n{pc[k] / 1e6:.2f}M params" if k in pc else ""
    enc_txt = (f"Context encoder\npatch-embed → {m['depth']}× transformer\n"
               f"d={m['d_model']}, heads={m['n_heads']}, mlp×{m['mlp_ratio']}")
    _box(ax, 0.6, 3.0, 3.6, 1.6, enc_txt + fmt("context_encoder"), "#cfe3ff", bold=False)
    tgt_txt = (f"Target encoder (EMA)\nsame shape, no gradients\n"
               f"input: {m.get('target_input', 'target_only').replace('_', ' ')}")
    _box(ax, 7.8, 3.0, 3.6, 1.6, tgt_txt, "#ffe0c2")
    pred_txt = (f"Predictor\n{m['pred_depth']}× transformer, d={m['pred_d_model']}\n"
                f"+ {w['tgt_patches']} query tokens at future positions" + fmt("predictor"))
    _box(ax, 2.4, 0.9, 4.2, 1.5, pred_txt, "#d9f2d9")
    _box(ax, 8.2, 1.05, 2.8, 1.2, f"loss: {m.get('loss', 'smooth_l1')}\n(ẑ_future, sg[LN(z_future)])\nvalid tokens only", "#f7d6e6", fs=8.5)

    _arrow(ax, ((x0 + xc) / 2, 5.3), (2.4, 4.6))
    _arrow(ax, ((xg + x0 + W) / 2, 5.3), (9.6, 4.6))
    _arrow(ax, (2.4, 3.0), (3.6, 2.4), text="z_ctx")
    _arrow(ax, (6.6, 1.65), (8.2, 1.65), text="ẑ_future")
    _arrow(ax, (9.6, 3.0), (9.6, 2.25), color="#b35900")
    ax.text(9.7, 2.6, "z_future (stop-grad)", fontsize=8, color="#b35900", ha="left")
    _arrow(ax, (4.2, 4.0), (7.8, 4.0), style="-|>", color="#b35900", ls="--",
           text=f"EMA  θ_tgt ← m·θ_tgt + (1−m)·θ_ctx,  m: {cfg['train']['ema_start']}→{cfg['train']['ema_end']}")
    return ax


def plot_subject(subj, days: int | None = None, ax=None):
    """ENMO over time with non-wear shaded, plus a day x hour actogram."""
    ch = subj.channels.index("enmo")
    e = np.asarray(subj.x[:, ch], np.float32)
    v = subj.valid.astype(bool)
    step = subj.step_sec
    per_day = int(86400 / step)
    if days:
        e, v = e[: days * per_day], v[: days * per_day]
    t = np.arange(len(e)) * step / 86400
    fig, axs = plt.subplots(1, 2, figsize=(14, 3.6), gridspec_kw={"width_ratios": [2.2, 1]})
    axs[0].plot(t, e * 1000, lw=0.3, color="#335")
    nw = ~v
    axs[0].fill_between(t, 0, 1, where=nw, transform=axs[0].get_xaxis_transform(), color="red", alpha=0.15,
                        label="non-wear / missing")
    axs[0].set(xlabel="days since start", ylabel="ENMO (mg)", title=f"{subj.id}: {v.mean():.0%} valid")
    axs[0].legend(loc="upper right", fontsize=8)
    # actogram aligned to clock midnight
    sec0 = 0 if subj.start is None else subj.start.hour * 3600 + subj.start.minute * 60
    pad = int(sec0 / step)
    ee = np.concatenate([np.full(pad, np.nan), np.where(v, e, np.nan)])
    n_days = len(ee) // per_day + 1
    ee = np.concatenate([ee, np.full(n_days * per_day - len(ee), np.nan)])
    bins = int(600 / step)  # 10-min bins
    with np.errstate(all="ignore"):
        import warnings; warnings.simplefilter("ignore", RuntimeWarning)
        grid = np.nanmean(ee.reshape(n_days, per_day // bins, bins), axis=2)
    axs[1].imshow(np.log1p(grid * 1000), aspect="auto", cmap="magma", interpolation="nearest", extent=[0, 24, n_days, 0])
    axs[1].set(xlabel="clock hour", ylabel="day", title="actogram (log ENMO)")
    fig.tight_layout()
    return fig


class LivePlot:
    """Redraw training curves in a Jupyter Output widget. Keeps earlier runs for overlay."""

    def __init__(self, output=None, keep_runs: int = 5):
        self.output = output
        self.runs: list[tuple[str, list]] = []
        self.keep = keep_runs

    def start(self, label: str):
        self.runs.append((label, []))
        self.runs = self.runs[-self.keep:]

    def __call__(self, step, rec):
        self.runs[-1][1].append(rec)
        self.draw()
        return False

    def draw(self):
        from IPython.display import clear_output, display
        fig, axs = plt.subplots(1, 3, figsize=(15, 3.6))
        for i, (label, hist) in enumerate(self.runs):
            cur = i == len(self.runs) - 1
            kw = dict(lw=2 if cur else 1, alpha=1 if cur else 0.45)
            s = [h["step"] for h in hist]
            line, = axs[0].plot(s, [h["train/loss"] for h in hist], label=label, **kw)
            vs = [(h["step"], h["val/loss"]) for h in hist if "val/loss" in h]
            if vs:
                axs[0].plot(*zip(*vs), "o--", color=line.get_color(), ms=4, **kw)
            axs[1].plot(s, [h["train/z_ctx_std"] for h in hist], color=line.get_color(), **kw)
            axs[1].plot(s, [h["train/pred_std"] for h in hist], ":", color=line.get_color(), **kw)
            axs[2].plot(s, [h["ema"] for h in hist], color=line.get_color(), **kw)
        axs[0].set(title="loss (solid train, dashed val)", xlabel="step", yscale="log")
        axs[1].set(title="embedding std (solid ctx, dotted pred) → 0 = collapse", xlabel="step")
        axs[2].set(title="EMA momentum", xlabel="step")
        axs[0].legend(fontsize=7)
        fig.tight_layout()
        if self.output is not None:
            with self.output:
                clear_output(wait=True)
                display(fig)
        else:
            clear_output(wait=True)
            display(fig)
        plt.close(fig)


def plot_embeddings(model, ds, n_per_subject: int = 60, ax=None, seed: int = 0):
    """PCA of window embeddings (target encoder), coloured by subject and by clock hour."""
    import torch
    rng = np.random.default_rng(seed)
    device = next(model.parameters()).device
    n_ctx = model.cfg.ctx_patches * model.cfg.patch_len
    X, sid, hour = [], [], []
    for si in range(len(ds.subjects)):
        starts = [i0 for sj, i0 in ds.index if sj == si]
        if not starts:
            continue
        pick = rng.choice(starts, min(n_per_subject, len(starts)), replace=False)
        xs, vs = zip(*(ds.window(si, int(i0), n_ctx) for i0 in pick))
        with torch.no_grad():
            z = model.embed(torch.from_numpy(np.stack(xs)).to(device), torch.from_numpy(np.stack(vs)).to(device))
        X.append(z.float().cpu().numpy())
        sid += [si] * len(pick)
        s = ds.subjects[si]
        hour += [(s.tod_phase(int(i0) + n_ctx, 1)[0] / (2 * np.pi) * 24) for i0 in pick]
    X = np.concatenate(X)
    X = X - X.mean(0)
    _, S, Vt = np.linalg.svd(X, full_matrices=False)
    Z = X @ Vt[:2].T
    ev = S ** 2 / (S ** 2).sum()
    fig, axs = plt.subplots(1, 3, figsize=(15, 4))
    axs[0].scatter(Z[:, 0], Z[:, 1], c=sid, cmap="tab20", s=6)
    axs[0].set(title="PCA of window embeddings: by subject", xlabel=f"PC1 {ev[0]:.0%}", ylabel=f"PC2 {ev[1]:.0%}")
    sc = axs[1].scatter(Z[:, 0], Z[:, 1], c=hour, cmap="twilight", s=6)
    plt.colorbar(sc, ax=axs[1], label="clock hour at end of context")
    axs[1].set(title="by time of day", xlabel="PC1", ylabel="PC2")
    axs[2].plot(np.cumsum(ev)[:20], "o-")
    axs[2].set(title="cumulative explained variance (rank / collapse check)", xlabel="# PCs", ylim=(0, 1.02))
    fig.tight_layout()
    return fig
