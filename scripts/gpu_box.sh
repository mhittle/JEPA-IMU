#!/usr/bin/env bash
# Plain GPU box (Lambda / RunPod / EC2 / GCP) instead of Modal.
# Usage: bash scripts/gpu_box.sh [N_SUBJECTS]   (default: all)
set -euo pipefail
N=${1:-0}
python -m venv .venv && source .venv/bin/activate
pip install -U pip && pip install -e ".[cloud]"
# download + preprocess, dropping raw files as we go (~346 GB raw -> ~6 GB processed)
if [ "$N" -gt 0 ]; then NARG="--n $N"; else NARG=""; fi
python -m hbn_jepa.download $NARG --out data/raw --process data/processed --delete-raw --workers $(nproc)
python -m hbn_jepa.train --config configs/gpu.yaml --set data.processed_dir=data/processed log.out_dir=runs/gpu
echo "TensorBoard: tensorboard --logdir runs/gpu/tb --bind_all"
