"""Fast offline checks: CSV reader, non-wear, windowing, one training step, probe."""
from datetime import datetime

import numpy as np
import pandas as pd
import pytest
import torch

from hbn_jepa import synthetic
from hbn_jepa.actigraph_io import open_raw, read_header
from hbn_jepa.model import JEPAConfig, TimeSeriesJEPA, ema_schedule
from hbn_jepa.preprocess import process_file
from hbn_jepa.train import load_config, train
from hbn_jepa.windows import JEPAWindows, WindowSpec, list_subjects


@pytest.fixture(scope="module")
def syn_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("syn")
    synthetic.make_dataset(d, n=6, days=2.5)
    return d


def test_csv_reader_and_preprocess(tmp_path):
    rng = np.random.default_rng(0)
    fs = 30
    n = fs * 3600 * 3  # 3 h
    xyz = rng.normal(0, 0.2, (n, 3)).astype(np.float32)
    xyz[:, 2] -= 1
    xyz[:fs * 60] = 0  # idle-sleep zeros at start -> NaN
    xyz[fs * 3600: fs * 3600 * 2] = [0.01, 0.0, -1.0]  # 1 h perfectly still -> non-wear
    p = tmp_path / "NDARTEST0001.csv.gz"
    synthetic.write_actigraph_csv(p, xyz, fs, datetime(2016, 3, 4, 14, 30))
    h = read_header(p)
    assert h.fs == 30 and h.start == datetime(2016, 3, 4, 14, 30)
    _, chunks = open_raw(p, chunk_rows=fs * 1000)
    a = np.concatenate(list(chunks))
    assert a.shape == (n, 3) and np.isnan(a[: fs * 60]).all()
    meta = process_file(p, tmp_path / "proc", epoch_sec=5, raw_hz=10)
    assert meta["n_epochs"] == n // (fs * 5)
    valid = np.load(tmp_path / "proc" / "NDARTEST0001" / "valid.npy")
    ep_h = 3600 // 5
    assert not valid[: 60 // 5].any()                       # zeros flagged
    assert valid[ep_h + 30: 2 * ep_h - 30].sum() == 0       # still hour flagged
    assert valid[2 * ep_h + 30:].mean() > 0.9               # moving part kept
    raw = np.load(tmp_path / "proc" / "NDARTEST0001" / "raw.npy")
    assert raw.shape == (n // 3, 3)


def test_model_forward_backward():
    cfg = JEPAConfig(in_channels=10, patch_len=12, ctx_patches=8, gap_patches=2, tgt_patches=4,
                     d_model=32, depth=1, n_heads=2, pred_d_model=16, pred_depth=1)
    m = TimeSeriesJEPA(cfg)
    x = torch.randn(3, cfg.max_patches * 12, 10)
    valid = torch.ones(3, cfg.max_patches, dtype=torch.bool)
    valid[0, :8] = False  # fully masked context must not produce NaN
    loss, st = m(x, valid)
    loss.backward()
    assert torch.isfinite(loss)
    assert all(p.grad is None for p in m.target_encoder.parameters())
    with torch.no_grad():
        for p in m.context_encoder.parameters():
            p.add_(1.0)
    before = [p.clone() for p in m.target_encoder.parameters()]
    m.ema_update(0.5)
    assert any(not torch.equal(a, b) for a, b in zip(before, m.target_encoder.parameters()))
    assert ema_schedule(0, 100) == pytest.approx(0.996) and ema_schedule(100, 100) == pytest.approx(1.0)


def test_train_and_probe(syn_dir, tmp_path):
    cfg = load_config(None, [f"data.processed_dir={syn_dir}", "window.patch_len=60", "window.ctx_patches=24",
                             "window.tgt_patches=6", "model.d_model=32", "model.depth=1", "model.pred_d_model=16",
                             "model.pred_depth=1", "train.steps=30", "train.batch_size=8", "train.warmup=5",
                             "train.val_every=10", f"log.out_dir={tmp_path}", "log.tensorboard=false",
                             "log.log_every=10"])
    model, hist, (tr, va) = train(cfg, verbose=False)
    assert np.isfinite(hist[-1]["train/loss"]) and (tmp_path / "last.pt").exists()
    from hbn_jepa.probe import compare
    labels = pd.read_csv(syn_dir / "labels.csv")
    ds = JEPAWindows(list_subjects(syn_dir), WindowSpec(**cfg["window"]), normalizer=tr.norm)
    res = compare(model, ds, labels, "activity")
    assert set(res.features) == {"jepa", "random_init", "handcrafted"}
