"""Modal entry points: parallel download+preprocess into a Volume, then GPU training.

One-time setup:
    pip install modal && modal setup
    # optional, for W&B logging:  modal secret create wandb WANDB_API_KEY=...

Preprocess (CPU containers in parallel, raw files are never kept; ~1,450 subjects):
    modal run modal_app.py::preprocess --n 0            # 0 = all subjects
    modal run modal_app.py::preprocess --n 50           # quick subset

Train on GPU (config paths are local; overrides as space-separated key=value):
    modal run modal_app.py::train --config configs/gpu.yaml
    modal run modal_app.py::train --config configs/gpu.yaml --overrides "model.depth=8 train.steps=50000"
    HBN_GPU=A100 modal run modal_app.py::train --config configs/gpu.yaml

Pull results / view TensorBoard locally:
    modal volume get hbn-jepa-runs gpu ./runs/gpu
    tensorboard --logdir runs/gpu/tb
"""
from __future__ import annotations

import os

import modal

GPU = os.environ.get("HBN_GPU", "L4")  # L4 / A10G are cheap and plenty for this model size; A100 for big sweeps

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch>=2.2", "numpy", "pandas", "pyarrow", "pyyaml", "scikit-learn",
                 "tensorboard", "matplotlib", "wandb")
    .add_local_python_source("hbn_jepa")  # run from repo root with `pip install -e .` or PYTHONPATH=src
)

app = modal.App("hbn-jepa", image=image)
data_vol = modal.Volume.from_name("hbn-jepa-data", create_if_missing=True)
runs_vol = modal.Volume.from_name("hbn-jepa-runs", create_if_missing=True)


@app.function(volumes={"/data": data_vol}, cpu=2, memory=4096, timeout=3600, retries=2, max_containers=64)
def preprocess_one(key: str, epoch_sec: float = 5.0, raw_hz: float | None = None) -> dict:
    import tempfile
    from pathlib import Path

    from hbn_jepa.download import download
    from hbn_jepa.preprocess import process_file, subject_id_from_path

    sid = subject_id_from_path(key)
    if (Path("/data/processed") / sid / "meta.json").exists():
        return {"subject_id": sid, "skipped": True}
    with tempfile.TemporaryDirectory() as tmp:
        p = download(key, tmp)
        try:
            meta = process_file(p, "/data/processed", epoch_sec, raw_hz)
        except Exception as e:
            return {"subject_id": sid, "error": repr(e)}
    data_vol.commit()
    return meta


@app.local_entrypoint()
def preprocess(n: int = 20, epoch_sec: float = 5.0, raw_hz: float = 0.0, min_mb: float = 20, seed: int = 0):
    from hbn_jepa.download import list_files, select

    files = [f for f in list_files() if f["size"] >= min_mb * 1e6]
    chosen = select(files, n or None, seed=seed)
    print(f"preprocessing {len(chosen)} subjects on Modal ...")
    ok = fail = 0
    for meta in preprocess_one.map([f["key"] for f in chosen], kwargs={"epoch_sec": epoch_sec,
                                                                        "raw_hz": raw_hz or None}):
        if "error" in meta:
            fail += 1
            print("FAIL", meta)
        else:
            ok += 1
    print(f"done: {ok} ok, {fail} failed -> volume hbn-jepa-data:/processed")


@app.function(gpu=GPU, volumes={"/data": data_vol, "/runs": runs_vol}, timeout=24 * 3600, cpu=8, memory=32768,
              secrets=[modal.Secret.from_name("wandb", required_keys=[])] if os.environ.get("HBN_WANDB") else [])
def train_remote(cfg: dict):
    import threading

    from hbn_jepa.train import train

    stop = threading.Event()

    def _commit_loop():  # periodically persist checkpoints / tensorboard logs
        while not stop.wait(300):
            runs_vol.commit()

    threading.Thread(target=_commit_loop, daemon=True).start()
    try:
        _, hist, _ = train(cfg)
    finally:
        stop.set()
        runs_vol.commit()
    return hist[-1] if hist else {}


@app.local_entrypoint()
def train(config: str = "configs/gpu.yaml", overrides: str = ""):
    from hbn_jepa.train import load_config

    cfg = load_config(config, overrides.split() if overrides else [])
    cfg["data"]["processed_dir"] = "/data/processed"
    if not cfg["log"]["out_dir"].startswith("/runs"):
        cfg["log"]["out_dir"] = "/runs/" + cfg["log"]["out_dir"].strip("/").split("/")[-1]
    print("final:", train_remote.remote(cfg))
