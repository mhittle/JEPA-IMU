"""List / download HBN raw actigraphy from the public FCP-INDI S3 bucket (no AWS account needed).

    s3://fcp-indi/data/Projects/HBN/Actigraphy/raw/<NDAR_ID>.csv.gz   (~1,450 files, ~346 GB total)

Examples:
    python -m hbn_jepa.download --list                       # print id, size
    python -m hbn_jepa.download --n 20 --smallest            # 20 smallest files (fast prototyping)
    python -m hbn_jepa.download --n 20 --seed 0              # random 20
    python -m hbn_jepa.download --ids NDARAA408JMA NDARAB055BPR
    python -m hbn_jepa.download --n 20 --process data/processed --delete-raw   # download+preprocess+drop raw
"""
from __future__ import annotations

import argparse
import random
import re
import shutil
import time
import urllib.parse
import urllib.request
from pathlib import Path

BUCKET_URL = "https://fcp-indi.s3.amazonaws.com"
PREFIX = "data/Projects/HBN/Actigraphy/raw/"


def list_files(prefix: str = PREFIX) -> list[dict]:
    """Return [{'key', 'id', 'size'}] for every object under prefix (S3 ListObjectsV2, unsigned)."""
    out, token = [], None
    while True:
        q = {"list-type": "2", "prefix": prefix}
        if token:
            q["continuation-token"] = token
        with urllib.request.urlopen(f"{BUCKET_URL}/?{urllib.parse.urlencode(q)}", timeout=60) as r:
            xml = r.read().decode()
        for key, size in re.findall(r"<Key>(.*?)</Key>.*?<Size>(\d+)</Size>", xml, flags=re.S):
            if key.endswith("/"):
                continue
            name = key.rsplit("/", 1)[-1]
            out.append({"key": key, "id": name.split(".")[0], "size": int(size)})
        m = re.search(r"<NextContinuationToken>(.*?)</NextContinuationToken>", xml)
        if not m:
            break
        token = m.group(1)
    return out


def download(key: str, dest_dir: str | Path, retries: int = 4) -> Path:
    dest = Path(dest_dir) / key.rsplit("/", 1)[-1]
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(f"{BUCKET_URL}/{urllib.parse.quote(key)}", timeout=120) as r, open(tmp, "wb") as f:
                shutil.copyfileobj(r, f, length=1 << 22)
            tmp.rename(dest)
            return dest
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(2 ** attempt)
    return dest


def select(files: list[dict], n: int | None = None, ids: list[str] | None = None,
           smallest: bool = False, seed: int = 0, max_mb: float | None = None) -> list[dict]:
    if ids:
        wanted = set(ids)
        files = [f for f in files if f["id"] in wanted]
    if max_mb:
        files = [f for f in files if f["size"] <= max_mb * 1e6]
    if smallest:
        files = sorted(files, key=lambda f: f["size"])
    else:
        files = sorted(files, key=lambda f: f["id"])
        random.Random(seed).shuffle(files)
    return files[:n] if n else files


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/raw")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--n", type=int, default=None, help="number of subjects (default: all)")
    ap.add_argument("--ids", nargs="*")
    ap.add_argument("--smallest", action="store_true", help="pick smallest files (short recordings)")
    ap.add_argument("--min-mb", type=float, default=20, help="skip tiny/empty files")
    ap.add_argument("--max-mb", type=float, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--process", default=None, help="preprocess into this dir after each download")
    ap.add_argument("--epoch-sec", type=float, default=5.0)
    ap.add_argument("--raw-hz", type=float, default=None)
    ap.add_argument("--delete-raw", action="store_true")
    ap.add_argument("--workers", type=int, default=1, help="parallel download+preprocess processes")
    a = ap.parse_args(argv)

    files = [f for f in list_files() if f["size"] >= a.min_mb * 1e6]
    if a.list:
        for f in files:
            print(f"{f['id']}\t{f['size'] / 1e6:.0f} MB")
        print(f"# {len(files)} files, {sum(f['size'] for f in files) / 1e9:.0f} GB")
        return
    chosen = select(files, a.n, a.ids, a.smallest, a.seed, a.max_mb)
    print(f"Downloading {len(chosen)} files ({sum(f['size'] for f in chosen) / 1e9:.1f} GB) -> {a.out}")
    jobs = [(f, a.out, a.process, a.epoch_sec, a.raw_hz, a.delete_raw) for f in chosen]
    if a.workers > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(a.workers) as ex:
            for i, msg in enumerate(ex.map(_fetch_one, jobs), 1):
                print(f"[{i}/{len(jobs)}] {msg}", flush=True)
    else:
        for i, j in enumerate(jobs, 1):
            print(f"[{i}/{len(jobs)}] {_fetch_one(j)}", flush=True)


def _fetch_one(job) -> str:
    f, out, process, epoch_sec, raw_hz, delete_raw = job
    try:
        p = download(f["key"], out)
        msg = f"{f['id']} {f['size'] / 1e6:.0f} MB"
        if process:
            from .preprocess import process_file
            meta = process_file(p, process, epoch_sec, raw_hz)
            msg += f" -> {meta['days_valid']:.1f} valid days"
            if delete_raw:
                p.unlink()
        return msg
    except Exception as e:
        return f"{f['id']} FAILED: {e!r}"

if __name__ == "__main__":
    main()
