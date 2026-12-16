"""Synthetic actigraphy for offline testing and the notebook demo.

Each subject has a circadian rest/activity rhythm with a subject-level
"phenotype" (sleep timing jitter + activity level), occasional non-wear gaps,
and is generated as raw 3-axis data at low rate, then pushed through the same
feature pipeline as real files. ``labels.csv`` holds the phenotype so the probe
can be checked end to end.

    python -m hbn_jepa.synthetic --out data/synthetic --n 20 --days 7
"""
from __future__ import annotations

import argparse
import gzip
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from .preprocess import FEATURES, features_from_chunks, save_subject, stats_to_arrays


def simulate_raw(days: float, fs: float, irregular: float, activity: float, rng, start_hour: float = 14.0):
    n = int(days * 86400 * fs)
    t = np.arange(n) / fs
    hour = (start_hour + t / 3600) % 24
    day = ((start_hour * 3600 + t) // 86400).astype(int)
    onset = 22.5 + rng.normal(0, irregular, day.max() + 2)  # nightly sleep onset (h)
    dur = 9.0 + rng.normal(0, irregular / 2, day.max() + 2)
    h_rel = (hour - onset[day]) % 24
    asleep = h_rel < dur[day]
    level = np.where(asleep, 0.01, activity * (0.6 + 0.4 * np.sin(2 * np.pi * (hour - 9) / 24)))
    # bursty movement: AR(1)-smoothed noise scaled by level
    noise = rng.normal(0, 1, (n, 3)).astype(np.float32)
    k = max(1, int(fs))
    noise = pd.DataFrame(noise).rolling(k, min_periods=1).mean().to_numpy(np.float32) * np.sqrt(k)
    burst = (rng.random(n // (60 * int(fs)) + 1) < 0.5).repeat(60 * int(fs))[:n]
    move = noise * (level * (0.3 + burst))[:, None]
    # gravity: slowly changing wrist orientation, flatter when asleep
    ang = np.cumsum(rng.normal(0, 0.002, n)) + np.where(asleep, 1.3, 0.3)
    grav = np.stack([np.sin(ang) * 0.5, np.cos(ang) * 0.3, -np.sqrt(np.clip(1 - 0.25 * np.sin(ang) ** 2 - 0.09 * np.cos(ang) ** 2, 0, 1))], 1)
    xyz = (grav + move).astype(np.float32)
    # non-wear: 1-3 off-wrist blocks of 1-4 h lying still
    for _ in range(rng.integers(1, 4)):
        s = rng.integers(0, max(1, n - int(4 * 3600 * fs)))
        e = s + int(rng.uniform(1, 4) * 3600 * fs)
        xyz[s:e] = np.array([0.02, -0.01, -1.0], np.float32) + rng.normal(0, 0.002, (e - s, 3))
    return xyz


def make_subject(out_dir, sid, days=7, fs=5.0, epoch_sec=5.0, seed=0):
    rng = np.random.default_rng(seed)
    irregular = float(rng.uniform(0.2, 2.5))
    activity = float(rng.uniform(0.05, 0.25))
    start = datetime(2017, 1, 1, 14, 0) + timedelta(days=int(rng.integers(0, 365)))
    xyz = simulate_raw(days, fs, irregular, activity, rng, start.hour)
    stats, _ = features_from_chunks(iter([xyz]), fs, epoch_sec)
    feats, valid = stats_to_arrays(stats, epoch_sec)
    meta = {"subject_id": sid, "source": "synthetic", "fs": fs, "epoch_sec": epoch_sec,
            "start": start.isoformat(), "n_epochs": int(len(feats)), "days_recorded": days,
            "days_valid": float(valid.sum()) * epoch_sec / 86400, "features": FEATURES, "raw_hz": None}
    save_subject(out_dir, sid, feats, valid, meta)
    return {"EID": sid, "irregularity": irregular, "activity": activity,
            "irregular_sleep": int(irregular > 1.35)}


def make_dataset(out_dir="data/synthetic", n=20, days=7, seed=0):
    out = Path(out_dir)
    rows = [make_subject(out, f"SYN{i:04d}", days, seed=seed + i) for i in range(n)]
    labels = pd.DataFrame(rows)
    labels.to_csv(out / "labels.csv", index=False)
    return labels


def write_actigraph_csv(path, xyz: np.ndarray, fs: int, start: datetime):
    """Write an HBN-style gt3x2csv file (used in tests of the CSV reader)."""
    hdr = (f"------------ Data File Created By ActiGraph GT3X+ gt3x2csv 0.5.0 Firmware v1.9.2 date format "
           f"d/MM/yyyy at {fs} Hz  Filter Normal -----------\n"
           f"Serial Number: SYN0000\nStart Time {start:%H:%M:%S}\nStart Date {start.day}/{start:%m/%Y}\n"
           "Epoch Period (hh:mm:ss) 00:00:00\nDownload Time 00:00:00\nDownload Date 1/01/2020\n"
           "Current Memory Address: 0\nCurrent Battery Voltage: 4.00     Mode = 12\n"
           "--------------------------------------------------\n"
           "Accelerometer X,Accelerometer Y,Accelerometer Z\n")
    with gzip.open(path, "wt") as f:
        f.write(hdr)
        np.savetxt(f, xyz, fmt="%.3f", delimiter=",")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/synthetic")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--days", type=float, default=7)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    print(make_dataset(a.out, a.n, a.days, a.seed).describe())


if __name__ == "__main__":
    main()
