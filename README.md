# JEPA-IMU: time-series JEPA on raw wrist actigraphy (Healthy Brain Network)

Starter kit for testing a Joint-Embedding Predictive Architecture that **predicts future latent states**
of multi-week wrist accelerometry, using the Child Mind Institute's Healthy Brain Network (HBN) data.

```
context (e.g. 24 h) ─► context encoder ─► predictor ─► ẑ(next 6 h) ─┐
future  (e.g. 6 h)  ─► target encoder (EMA, stop-grad) ─► z(next 6 h) ┴► SmoothL1
```

## Data: what is actually in the bucket

`s3://fcp-indi/data/Projects/HBN/Actigraphy/raw/` (public, no AWS account needed; checked 2026-12-16):

* **1,450 files, 346 GB**, one per subject, named `<NDAR_ID>.csv.gz` (median 240 MB; 86 files are < 20 MB).
* They are **gzipped CSV exports from `gt3x2csv`, not `.gt3x`**: a 10-line ActiGraph header
  (sample rate **30 or 60 Hz**, start date/time, serial), then `Accelerometer X,Y,Z` in g with **no timestamp
  column**. Rows of `0,0,0` are idle-sleep/pre-wear and are treated as missing.
* Example: `NDARFC405UUZ` (101 MB, 60 Hz) → 5.7 days recorded, 5.6 valid; preprocessing took 10 s on one CPU
  core and the processed output is ~1.6 MB.
* `ggir_proc/` and `sleep_logs/` prefixes exist but were empty when checked.

Labels (DSM-5 consensus diagnoses, CBCL, SWAN, SDQ, ...) are **not** in this bucket; they need the free HBN Data
Usage Agreement (LORIS/COINS). The pipeline runs without them; the probe step takes any CSV with an `EID`
column matching the NDAR IDs.

## Layout

```
src/hbn_jepa/
  download.py     list / subset-download from S3 (+ optional preprocess and delete raw)
  actigraph_io.py streaming reader for HBN gt3x2csv files (pyarrow), .gt3x via pygt3x
  nonwear.py      van Hees-style non-wear (SD < 13 mg & range < 50 mg in 2/3 axes, 60-min windows)
  preprocess.py   raw → 5-s epoch features (mean/SD per axis, ENMO, MAD) + valid mask; optional resampled raw
  windows.py      (context, gap, future) windows, normalisation, subject split
  model.py        TimeSeriesJEPA: patch-embed transformer encoders, EMA target, predictor with future queries
  train.py        CLI + importable train(cfg, callback) with TensorBoard / W&B logging
  probe.py        subject embeddings; linear probe vs. random-init and hand-crafted actigraphy baselines
  synthetic.py    fake subjects for offline tests / the notebook
  viz.py          architecture diagram, subject plots, live training curves, embedding PCA
notebooks/01_prototype.ipynb   interactive playground (ipywidgets)
configs/proto_cpu.yaml         laptop config      configs/gpu.yaml   full run
modal_app.py                   Modal: parallel preprocessing into a Volume + GPU training
scripts/gpu_box.sh             same on any plain GPU machine
```

## Quick start (laptop, CPU or Apple MPS)

```bash
pip install -e ".[notebook,dev]"
pytest -q                                   # ~10 s, offline

# 20 real subjects (~5 GB download, raw deleted after processing → a few MB each)
python -m hbn_jepa.download --n 20 --max-mb 250 --process data/processed --delete-raw --workers 4
python -m hbn_jepa.train --config configs/proto_cpu.yaml
tensorboard --logdir runs/proto/tb

jupyter lab notebooks/01_prototype.ipynb    # or VS Code
```

### The notebook

* Pick synthetic data (instant) or N real subjects.
* Look at any subject: ENMO trace with non-wear shaded, plus an actogram.
* **Playground**: sliders for token size, context/gap/future length, encoder/predictor width and depth, heads,
  loss, target-encoder input, variance regulariser, time-of-day channels, LR, EMA momentum, batch, steps.
  The architecture diagram redraws with token counts, hours covered and parameter counts. **Train** runs a short
  job with live loss (train/val), embedding-std collapse monitor and EMA curves, overlaying your last 5 runs,
  then a PCA of window embeddings coloured by subject and clock hour.
* Linear probe against labels (synthetic ground truth, or your HBN phenotype CSV).

## Cloud

**Modal** (preferred):

```bash
pip install modal && modal setup
pip install -e .                                          # so Modal can ship the hbn_jepa package
modal run modal_app.py::preprocess --n 0                  # all ~1,450 subjects, up to 64 CPU containers
modal run modal_app.py::train --config configs/gpu.yaml   # L4 by default; HBN_GPU=A100 to change
modal run modal_app.py::train --config configs/gpu.yaml --overrides "model.depth=8 train.steps=50000"
modal volume get hbn-jepa-runs gpu ./runs/gpu && tensorboard --logdir runs/gpu/tb
```

W&B: `modal secret create wandb WANDB_API_KEY=...`, set `log.wandb: true`, and run with `HBN_WANDB=1`.

**Plain GPU box**: `bash scripts/gpu_box.sh` (venv, parallel download+preprocess, train).

## Model details and knobs

* Input: 8 features per 5-s epoch (log-scaled SDs/ENMO/MAD, z-scored on training subjects) plus optional
  sin/cos time-of-day. `data.source: raw` trains on resampled 3-axis raw instead
  (preprocess with `--raw-hz 10`; ~120 MB/subject).
* Tokens: non-overlapping patches (`window.patch_len` epochs, default 120 = 10 min). Non-wear patches are
  masked from attention and the loss; windows need ≥ 70 % valid context and future.
* Target: EMA copy of the context encoder (momentum cosine 0.996 → 1.0), outputs layer-normed, stop-grad.
  `model.target_input: full` lets the target encoder see the whole window instead of only the future.
* `window.gap_patches` sets the forecast horizon; loop over it to study how predictability decays.
* Collapse check: `train/z_ctx_std` and `train/pred_std` should stay well above 0.
* Note: with `time_features: true` the embedding PCA tends to show a clean circadian ring, partly because
  clock time is an input. Turn it off to check that the encoder learns phase from movement.

## Evaluation

```bash
python -m hbn_jepa.probe --ckpt runs/gpu/last.pt --processed data/processed \
    --labels hbn_pheno.csv --id-col EID --target ADHD_any Anxiety_any CBCL_Total_T
```

Reports cross-validated AUROC (binary) or R² (continuous) for JEPA embeddings, the same network with random
weights, and hand-crafted features (ENMO mean/percentiles, L5, M10, relative amplitude, interdaily-stability
proxy). Column names above are placeholders; use the ones in your HBN release.

## Status / caveats

* Tested: unit/smoke tests, a synthetic end-to-end run, and one real HBN file (download → features → plot).
  Not yet trained on real HBN at scale.
* No device auto-calibration (e.g. GGIR/actipy sphere calibration) yet; worth adding before the paper.
* Sampling rate differs across files (30 vs 60 Hz); features are rate-invariant by design, raw mode resamples.
* Start dates in headers look real (e.g. 2015); dates are only used for time-of-day.
