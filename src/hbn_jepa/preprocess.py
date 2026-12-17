"""Raw accelerometer -> compact per-epoch features + validity mask.

Raw HBN files are 30/60 Hz for ~2-4 weeks (~240 MB gzipped, ~100M rows each).
We stream them in chunks and keep, per ``epoch_sec`` epoch (default 5 s):

    mean_x, mean_y, mean_z   orientation (gravity) -> posture, wrist angle
    std_x, std_y, std_z      movement per axis
    enmo                     mean(max(|a| - 1g, 0))
    mad                      mean |(|a| - mean|a|)|  (mean amplitude deviation)

plus a boolean ``valid`` mask (worn, not idle-sleep). Optionally also keep a
resampled copy of the raw 3-axis signal (``--raw-hz``, e.g. 10) for JEPA on
near-raw input; this costs ~120 MB/subject at 10 Hz in float16.

Output layout (one directory per subject, memory-mappable):

    <out>/<subject_id>/feats.npy   (T, 8) float16
    <out>/<subject_id>/valid.npy   (T,)   bool
    <out>/<subject_id>/raw.npy     (T*raw_hz*epoch_sec, 3) float16   [optional]
    <out>/<subject_id>/meta.json

CLI:
    python -m hbn_jepa.preprocess data/raw/*.csv.gz --out data/processed --epoch-sec 5
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .actigraph_io import open_raw
from .nonwear import detect_nonwear

FEATURES = ["mean_x", "mean_y", "mean_z", "std_x", "std_y", "std_z", "enmo", "mad"]


def epoch_stats(xyz: np.ndarray, fs: float, epoch_sec: float) -> dict[str, np.ndarray]:
    """Per-epoch stats for a (n, 3) array whose length is a multiple of the epoch size.

    NaN samples (idle/missing) are ignored; ``frac_missing`` reports their share.
    """
    spe = int(round(fs * epoch_sec))
    n_ep = len(xyz) // spe
    a = xyz[: n_ep * spe].reshape(n_ep, spe, 3).astype(np.float32)
    miss = np.isnan(a[..., 0])
    with np.errstate(invalid="ignore"), _quiet():
        mean = np.nanmean(a, axis=1)
        std = np.nanstd(a, axis=1)
        mn = np.nanmin(a, axis=1)
        mx = np.nanmax(a, axis=1)
        norm = np.linalg.norm(a, axis=2)
        enmo = np.nanmean(np.clip(norm - 1.0, 0, None), axis=1)
        mad = np.nanmean(np.abs(norm - np.nanmean(norm, axis=1, keepdims=True)), axis=1)
    return {
        "mean": mean, "std": std, "min": mn, "max": mx,
        "enmo": enmo, "mad": mad, "frac_missing": miss.mean(axis=1),
    }


class _quiet:
    def __enter__(self):
        import warnings
        self._w = warnings.catch_warnings()
        self._w.__enter__()
        warnings.simplefilter("ignore", category=RuntimeWarning)

    def __exit__(self, *a):
        self._w.__exit__(*a)


def resample_block_mean(xyz: np.ndarray, fs: float, target_hz: float) -> np.ndarray:
    """Downsample by block averaging (anti-aliased enough for 30/60 -> 10 Hz)."""
    ratio = fs / target_hz
    if abs(ratio - round(ratio)) < 1e-6:
        r = int(round(ratio))
        n = len(xyz) // r
        with _quiet():
            return np.nanmean(xyz[: n * r].reshape(n, r, 3), axis=1)
    t_src = np.arange(len(xyz)) / fs
    t_dst = np.arange(0, t_src[-1], 1.0 / target_hz)
    return np.stack([np.interp(t_dst, t_src, np.nan_to_num(xyz[:, i])) for i in range(3)], 1)


def features_from_chunks(chunks, fs: float, epoch_sec: float, raw_hz: float | None = None):
    """Consume an iterator of (n,3) chunks; returns (stats dict of arrays, raw array or None)."""
    spe = int(round(fs * epoch_sec))
    carry = np.zeros((0, 3), np.float32)
    parts: list[dict] = []
    raws: list[np.ndarray] = []
    for ch in chunks:
        a = np.concatenate([carry, ch]) if len(carry) else ch
        n_use = (len(a) // spe) * spe
        if n_use:
            parts.append(epoch_stats(a[:n_use], fs, epoch_sec))
            if raw_hz:
                raws.append(resample_block_mean(a[:n_use], fs, raw_hz).astype(np.float16))
        carry = a[n_use:]
    if not parts:
        raise ValueError("recording shorter than one epoch")
    stats = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    raw = np.concatenate(raws) if raws else None
    return stats, raw


def stats_to_arrays(stats: dict, epoch_sec: float, max_missing: float = 0.5, nonwear_kwargs=None):
    feats = np.concatenate(
        [stats["mean"], stats["std"], stats["enmo"][:, None], stats["mad"][:, None]], axis=1
    )
    nonwear = detect_nonwear(stats, epoch_sec, **(nonwear_kwargs or {}))
    valid = (~nonwear) & (stats["frac_missing"] <= max_missing) & np.isfinite(feats).all(1)
    feats = np.nan_to_num(feats, nan=0.0).astype(np.float16)
    return feats, valid


def save_subject(out_dir: Path, sid: str, feats, valid, meta: dict, raw=None):
    d = Path(out_dir) / sid
    d.mkdir(parents=True, exist_ok=True)
    np.save(d / "feats.npy", feats)
    np.save(d / "valid.npy", valid)
    if raw is not None:
        np.save(d / "raw.npy", raw)
    (d / "meta.json").write_text(json.dumps(meta, indent=1, default=str))
    return d


def subject_id_from_path(path: str | Path) -> str:
    name = Path(path).name
    for ext in (".csv.gz", ".csv", ".gt3x"):
        if name.endswith(ext):
            return name[: -len(ext)]
    return Path(path).stem


def process_file(path: str | Path, out_dir: str | Path, epoch_sec: float = 5.0,
                 raw_hz: float | None = None, overwrite: bool = False) -> dict:
    sid = subject_id_from_path(path)
    d = Path(out_dir) / sid
    if (d / "meta.json").exists() and not overwrite:
        return json.loads((d / "meta.json").read_text())
    hdr, chunks = open_raw(path)
    stats, raw = features_from_chunks(chunks, hdr.fs, epoch_sec, raw_hz)
    feats, valid = stats_to_arrays(stats, epoch_sec)
    meta = {
        "subject_id": sid, "source": str(path), "fs": hdr.fs, "epoch_sec": epoch_sec,
        "start": hdr.start.isoformat() if hdr.start else None, "serial": hdr.serial,
        "n_epochs": int(len(feats)), "days_recorded": len(feats) * epoch_sec / 86400,
        "days_valid": float(valid.sum()) * epoch_sec / 86400, "features": FEATURES,
        "raw_hz": raw_hz,
    }
    save_subject(out_dir, sid, feats, valid, meta, raw)
    return meta


def _process_one(args):
    path, out, epoch_sec, raw_hz, overwrite, delete_raw = args
    try:
        meta = process_file(path, out, epoch_sec, raw_hz, overwrite)
        if delete_raw:
            Path(path).unlink(missing_ok=True)
        return meta
    except Exception as e:  # keep going on bad files
        return {"subject_id": subject_id_from_path(path), "error": repr(e)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--epoch-sec", type=float, default=5.0)
    ap.add_argument("--raw-hz", type=float, default=None, help="also keep resampled raw xyz at this rate")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--delete-raw", action="store_true", help="delete each raw file after processing")
    a = ap.parse_args(argv)
    jobs = [(f, a.out, a.epoch_sec, a.raw_hz, a.overwrite, a.delete_raw) for f in a.files]
    if a.workers > 1:
        with ProcessPoolExecutor(a.workers) as ex:
            results = list(ex.map(_process_one, jobs))
    else:
        results = [_process_one(j) for j in jobs]
    for r in results:
        if "error" in r:
            print(f"FAIL {r['subject_id']}: {r['error']}")
        else:
            print(f"ok   {r['subject_id']}: {r['days_recorded']:.1f} d recorded, {r['days_valid']:.1f} d valid")


if __name__ == "__main__":
    main()
