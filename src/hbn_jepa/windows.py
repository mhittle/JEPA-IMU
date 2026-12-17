"""Windowing: turn processed subjects into (context, gap, target) training samples.

Each sample is a contiguous stretch of ``(ctx + gap + tgt) * patch_len`` steps:

    |<---- context patches ---->|<- gap ->|<-- target patches -->|
     seen by context encoder      skipped    target encoder -> latents to predict

Units: one *step* is one row of the input array (one epoch of features, e.g. 5 s,
or one raw sample if ``source='raw'``). A *patch* is ``patch_len`` steps and becomes
one transformer token.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

# per-channel transform before z-scoring: log for scale-like features
_LOG_FEATS = {"std_x", "std_y", "std_z", "enmo", "mad"}


@dataclass
class WindowSpec:
    patch_len: int = 120        # steps per token (120 x 5 s = 10 min)
    ctx_patches: int = 144      # 24 h of context
    gap_patches: int = 0        # horizon offset between context end and target start
    tgt_patches: int = 36       # 6 h of future to predict
    stride_patches: int = 6     # stride between window starts when indexing (1 h)
    min_valid: float = 0.7      # min valid fraction in both context and target
    time_features: bool = True  # add sin/cos time-of-day channels

    @property
    def total_steps(self) -> int:
        return (self.ctx_patches + self.gap_patches + self.tgt_patches) * self.patch_len


class Subject:
    """Memory-mapped processed subject."""

    def __init__(self, d: str | Path, source: str = "feats"):
        d = Path(d)
        self.dir = d
        self.id = d.name
        self.meta = json.loads((d / "meta.json").read_text())
        self.x = np.load(d / f"{source}.npy", mmap_mode="r")
        valid = np.load(d / "valid.npy", mmap_mode="r")
        if source == "raw":  # expand epoch-level validity to raw rate
            rep = int(round(self.meta["raw_hz"] * self.meta["epoch_sec"]))
            valid = np.repeat(np.asarray(valid), rep)[: len(self.x)]
            self.step_sec = 1.0 / self.meta["raw_hz"]
            self.channels = ["x", "y", "z"]
        else:
            self.step_sec = self.meta["epoch_sec"]
            self.channels = self.meta["features"]
        self.valid = np.asarray(valid[: len(self.x)])
        start = self.meta.get("start")
        self.start = datetime.fromisoformat(start) if start else None

    def __len__(self):
        return len(self.x)

    def tod_phase(self, i0: int, n: int) -> np.ndarray:
        """Time-of-day phase in [0, 2pi) for steps i0..i0+n."""
        sec0 = 0.0 if self.start is None else self.start.hour * 3600 + self.start.minute * 60 + self.start.second
        t = sec0 + (i0 + np.arange(n)) * self.step_sec
        return 2 * np.pi * (t % 86400) / 86400


def list_subjects(processed_dir: str | Path) -> list[Path]:
    return sorted(p.parent for p in Path(processed_dir).glob("*/meta.json"))


def split_subjects(dirs: list[Path], val_frac: float = 0.2, seed: int = 0):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(dirs))
    n_val = max(1, int(round(val_frac * len(dirs)))) if len(dirs) > 1 else 0
    val = [dirs[i] for i in sorted(idx[:n_val])]
    train = [dirs[i] for i in sorted(idx[n_val:])]
    return train, val


class Normalizer:
    """log-transform scale features, then z-score with stats fit on training subjects."""

    def __init__(self, channels: list[str], mean=None, std=None):
        self.channels = channels
        self.log_mask = np.array([c in _LOG_FEATS for c in channels])
        self.mean = None if mean is None else np.asarray(mean, np.float32)
        self.std = None if std is None else np.asarray(std, np.float32)

    def transform(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, np.float32).copy()
        if self.log_mask.any():
            x[:, self.log_mask] = np.log(np.clip(x[:, self.log_mask], 0, None) + 1e-3)
        if self.mean is not None:
            x = (x - self.mean) / self.std
        return x

    def fit(self, subjects: list[Subject], max_rows: int = 200_000, seed: int = 0):
        rng = np.random.default_rng(seed)
        rows = []
        for s in subjects:
            v = np.flatnonzero(s.valid)
            if len(v) == 0:
                continue
            take = rng.choice(v, size=min(len(v), max_rows // max(1, len(subjects))), replace=False)
            rows.append(self.transform(np.asarray(s.x[np.sort(take)])))
        allr = np.concatenate(rows)
        self.mean, self.std = allr.mean(0), allr.std(0) + 1e-6
        return self

    def state_dict(self):
        return {"channels": self.channels, "mean": self.mean.tolist(), "std": self.std.tolist()}

    @classmethod
    def from_state(cls, d):
        return cls(d["channels"], d["mean"], d["std"])


class JEPAWindows(Dataset):
    """Map-style dataset of valid windows across subjects.

    Returns dict with
        x:     (T, C) float32 normalised input, invalid steps zeroed
        valid: (n_patches,) bool, patch valid if >= 50% of its steps valid
        sid:   subject index
    """

    def __init__(self, dirs: list[Path], spec: WindowSpec, normalizer: Normalizer | None = None,
                 source: str = "feats", max_windows_per_subject: int | None = None, seed: int = 0):
        self.spec = spec
        self.subjects = [Subject(d, source) for d in dirs]
        self.subjects = [s for s in self.subjects if len(s) >= spec.total_steps]
        if not self.subjects:
            raise ValueError("no subject long enough for the window spec")
        self.channels = self.subjects[0].channels
        self.norm = normalizer or Normalizer(self.channels).fit(self.subjects)
        self.index = self._build_index(max_windows_per_subject, seed)

    def _build_index(self, cap, seed):
        sp, rng = self.spec, np.random.default_rng(seed)
        P = sp.patch_len
        n_ctx, n_gap = sp.ctx_patches * P, sp.gap_patches * P
        n_tgt = sp.tgt_patches * P
        idx = []
        for si, s in enumerate(self.subjects):
            cv = np.concatenate([[0], np.cumsum(s.valid)])
            starts = np.arange(0, len(s) - sp.total_steps + 1, sp.stride_patches * P)
            ctx_ok = (cv[starts + n_ctx] - cv[starts]) / n_ctx >= sp.min_valid
            t0 = starts + n_ctx + n_gap
            tgt_ok = (cv[t0 + n_tgt] - cv[t0]) / n_tgt >= sp.min_valid
            good = starts[ctx_ok & tgt_ok]
            if cap and len(good) > cap:
                good = np.sort(rng.choice(good, cap, replace=False))
            idx += [(si, int(g)) for g in good]
        return idx

    @property
    def n_channels(self) -> int:
        return len(self.channels) + (2 if self.spec.time_features else 0)

    def __len__(self):
        return len(self.index)

    def window(self, si: int, i0: int, n: int | None = None):
        s = self.subjects[si]
        n = n or self.spec.total_steps
        x = self.norm.transform(np.asarray(s.x[i0:i0 + n]))
        v = s.valid[i0:i0 + n].astype(bool)
        x[~v] = 0.0
        if self.spec.time_features:
            ph = s.tod_phase(i0, n)
            x = np.concatenate([x, np.sin(ph)[:, None], np.cos(ph)[:, None]], 1).astype(np.float32)
        P = self.spec.patch_len
        pv = v[: (n // P) * P].reshape(-1, P).mean(1) >= 0.5
        return x, pv

    def __getitem__(self, i):
        si, i0 = self.index[i]
        x, pv = self.window(si, i0)
        return {"x": torch.from_numpy(x), "valid": torch.from_numpy(pv), "sid": si}
