"""Readers for raw ActiGraph accelerometer files.

HBN ships raw wrist data as gzipped CSVs written by ``gt3x2csv`` (not .gt3x):

    ------------ Data File Created By ActiGraph GT3X+ gt3x2csv 0.5.0 Firmware v1.9.2 date format d/MM/yyyy at 60 Hz  Filter Normal -----------
    Serial Number: MOS2D12180216
    Start Time 14:30:00
    Start Date 04/04/2015
    Epoch Period (hh:mm:ss) 00:00:00
    Download Time 13:10:44
    Download Date 14/02/2019
    Current Memory Address: 0
    Current Battery Voltage: 3.73     Mode = 12
    --------------------------------------------------
    Accelerometer X,Accelerometer Y,Accelerometer Z
    -0.023,-0.035,-1.016
    ...

There is no timestamp column: sample i is at ``start + i / fs``. Rows of exactly
(0, 0, 0) are written while the device is in idle-sleep mode or before wear;
we return them as NaN so downstream code treats them as missing.

Native ``.gt3x`` files (other studies) are supported through ``pygt3x`` if installed.
"""
from __future__ import annotations

import gzip
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Iterator

import numpy as np


@dataclass
class Header:
    fs: float
    start: datetime | None
    serial: str | None = None
    n_header_lines: int = 10
    has_timestamp_col: bool = False
    has_colnames: bool = True
    raw: list[str] = field(default_factory=list)


_DATE_TOKENS = [("yyyy", "%Y"), ("MM", "%m"), ("M", "%m"), ("dd", "%d"), ("d", "%d")]


def _java_date_to_strptime(fmt: str) -> str:
    out = fmt
    for tok, rep in _DATE_TOKENS:
        out = re.sub(rf"(?<![A-Za-z%]){tok}(?![A-Za-z])", rep, out)
    return out


def _open_text(path: str | Path):
    path = str(path)
    return gzip.open(path, "rt") if path.endswith(".gz") else open(path, "rt")


def read_header(path: str | Path, max_lines: int = 30) -> Header:
    lines = []
    with _open_text(path) as f:
        for _ in range(max_lines):
            line = f.readline()
            if not line:
                break
            lines.append(line.rstrip("\n"))
    first = lines[0] if lines else ""
    m = re.search(r"at (\d+(?:\.\d+)?) Hz", first)
    if not m:
        raise ValueError(f"{path}: cannot find sample rate in header line: {first!r}")
    fs = float(m.group(1))
    dm = re.search(r"date format (\S+)", first)
    date_fmt = _java_date_to_strptime(dm.group(1)) if dm else "%m/%d/%Y"

    kv = {}
    for ln in lines[1:]:
        for key in ("Serial Number:", "Start Time", "Start Date"):
            if ln.startswith(key):
                kv[key] = ln[len(key):].strip()
    start = None
    if "Start Time" in kv and "Start Date" in kv:
        try:
            start = datetime.strptime(f"{kv['Start Date']} {kv['Start Time']}", f"{date_fmt} %H:%M:%S")
        except ValueError:
            start = None

    # column-name line = first line after the header that is not dashes/key-values
    col_idx = next(
        (i for i, ln in enumerate(lines) if ln.lower().startswith(("accelerometer", "timestamp", "axis"))),
        None,
    )
    if col_idx is None:  # header without column names: data starts after the 2nd dashed line
        dashes = [i for i, ln in enumerate(lines) if ln.startswith("-----")]
        n_header = dashes[1] + 1 if len(dashes) > 1 else 10
        has_ts, has_cols = False, False
    else:
        n_header = col_idx
        has_ts, has_cols = lines[col_idx].lower().startswith("timestamp"), True
    return Header(fs=fs, start=start, serial=kv.get("Serial Number:"), n_header_lines=n_header,
                  has_timestamp_col=has_ts, has_colnames=has_cols, raw=lines[:n_header])


def iter_actigraph_csv(path: str | Path, chunk_rows: int = 3_600_000) -> Iterator[np.ndarray]:
    """Yield float32 arrays of shape (n, 3) in g units. All-zero rows become NaN.

    Uses a streaming pyarrow reader when available (fast, low memory), else pandas.
    """
    hdr = read_header(path)
    skip = hdr.n_header_lines + (1 if hdr.has_colnames else 0)
    names = ["t", "x", "y", "z"] if hdr.has_timestamp_col else ["x", "y", "z"]
    try:
        import pyarrow as pa
        import pyarrow.csv as pacsv

        reader = pacsv.open_csv(
            str(path),
            read_options=pacsv.ReadOptions(skip_rows=skip, column_names=names, block_size=1 << 24),
            convert_options=pacsv.ConvertOptions(
                include_columns=["x", "y", "z"],
                column_types={c: pa.float32() for c in ("x", "y", "z")},
            ),
        )
        buf: list[np.ndarray] = []
        n_buf = 0
        for batch in reader:
            arr = np.stack([batch.column(c).to_numpy(zero_copy_only=False) for c in ("x", "y", "z")], axis=1)
            buf.append(arr.astype(np.float32, copy=False))
            n_buf += len(arr)
            if n_buf >= chunk_rows:
                yield _zeros_to_nan(np.concatenate(buf))
                buf, n_buf = [], 0
        if buf:
            yield _zeros_to_nan(np.concatenate(buf))
    except ImportError:
        import pandas as pd

        for df in pd.read_csv(path, skiprows=skip, header=None, names=names, usecols=["x", "y", "z"],
                              chunksize=chunk_rows, dtype=np.float32, engine="c"):
            yield _zeros_to_nan(df.to_numpy(dtype=np.float32))


def _zeros_to_nan(a: np.ndarray) -> np.ndarray:
    zero = (a == 0).all(axis=1)
    if zero.any():
        a = a.copy()
        a[zero] = np.nan
    return a


def iter_gt3x(path: str | Path, chunk_rows: int = 3_600_000) -> tuple[Header, Iterator[np.ndarray]]:
    """Native .gt3x via pygt3x (pip install pygt3x). Loads the whole file, then chunks."""
    try:
        from pygt3x.reader import FileReader
    except ImportError as e:  # pragma: no cover
        raise ImportError("Reading .gt3x needs `pip install pygt3x`") from e
    with FileReader(str(path)) as reader:
        df = reader.to_pandas()
        fs = float(reader.info.sample_rate)
    start = datetime.utcfromtimestamp(float(df.index[0])) if len(df) else None
    xyz = df[["X", "Y", "Z"]].to_numpy(np.float32)
    hdr = Header(fs=fs, start=start)

    def _gen():
        for i in range(0, len(xyz), chunk_rows):
            yield _zeros_to_nan(xyz[i:i + chunk_rows])

    return hdr, _gen()


def open_raw(path: str | Path, chunk_rows: int = 3_600_000) -> tuple[Header, Iterator[np.ndarray]]:
    """Dispatch on file type. Returns (header, iterator of (n,3) float32 chunks)."""
    p = str(path)
    if p.endswith(".gt3x"):
        return iter_gt3x(p, chunk_rows)
    return read_header(p), iter_actigraph_csv(p, chunk_rows)
