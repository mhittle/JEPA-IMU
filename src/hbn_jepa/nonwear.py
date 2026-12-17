"""Non-wear detection from per-epoch stats (van Hees et al. 2011/2013 style).

A 60-min window (sliding in 15-min steps) is non-wear if, in at least 2 of 3 axes,
the window SD < 13 mg AND the window range < 50 mg. Window SD is reconstructed
exactly from per-epoch means and SDs (law of total variance), range from
per-epoch min/max, so no second pass over raw data is needed.

Also flags as non-wear any epoch whose samples are mostly NaN (idle-sleep zeros).
"""
from __future__ import annotations

import numpy as np


def detect_nonwear(stats: dict, epoch_sec: float, window_min: float = 60, step_min: float = 15,
                   sd_thresh: float = 0.013, range_thresh: float = 0.050, min_axes: int = 2) -> np.ndarray:
    mean, std, mn, mx = stats["mean"], stats["std"], stats["min"], stats["max"]
    n = len(mean)
    win = max(1, int(round(window_min * 60 / epoch_sec)))
    step = max(1, int(round(step_min * 60 / epoch_sec)))
    nonwear = np.zeros(n, bool)
    if n == 0:
        return nonwear
    # cumulative sums for fast window variance; NaN epochs contribute nothing
    ok = np.isfinite(mean).all(1) & np.isfinite(std).all(1)
    m = np.where(ok[:, None], mean, 0.0).astype(np.float64)
    s2 = np.where(ok[:, None], std.astype(np.float64) ** 2 + m ** 2, 0.0)
    c_n = np.concatenate([[0], np.cumsum(ok)])
    c_m = np.vstack([np.zeros((1, 3)), np.cumsum(m, 0)])
    c_s2 = np.vstack([np.zeros((1, 3)), np.cumsum(s2, 0)])
    mn_f = np.where(np.isfinite(mn), mn, np.inf)
    mx_f = np.where(np.isfinite(mx), mx, -np.inf)
    starts = list(range(0, max(1, n - win + 1), step))
    if starts[-1] + win < n:
        starts.append(max(0, n - win))
    for s in starts:
        e = min(n, s + win)
        k = c_n[e] - c_n[s]
        if k < 0.5 * (e - s):  # mostly missing -> handled by missing mask
            nonwear[s:e] = True
            continue
        mu = (c_m[e] - c_m[s]) / k
        var = (c_s2[e] - c_s2[s]) / k - mu ** 2
        sd = np.sqrt(np.clip(var, 0, None))
        rng = mx_f[s:e].max(0) - mn_f[s:e].min(0)
        if ((sd < sd_thresh) & (rng < range_thresh)).sum() >= min_axes:
            nonwear[s:e] = True
    nonwear |= stats.get("frac_missing", np.zeros(n)) > 0.5
    return nonwear
