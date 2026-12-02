#!/usr/bin/env bash
# DG-PLDR reproduction pipeline (public PlantVillage→PlantDoc fallback).
set -euo pipefail
cd "$(dirname "$0")/.."
source /DATA/ramendra_2511ai39/miniconda3/etc/profile.d/conda.sh
conda activate plantdg
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
mkdir -p logs results checkpoints

bash scripts/download_datasets.sh | tee logs/download_datasets.log
bash scripts/verify_datasets.sh | tee logs/verify_datasets.log

# Sanity / smoke (short)
echo "[smoke] 1 epoch limited"
python -m src.train --config configs/smoke.yaml --limit 64 --device cuda 2>&1 | tee logs/smoke.log

# Full experiments (long). Set RUN_FULL=0 to stop after smoke.
if [[ "${RUN_FULL:-1}" == "1" ]]; then
  for CFG in configs/baseline_resnet50.yaml configs/dgpldr_ssd_only.yaml configs/dgpldr_lpms_only.yaml configs/dgpldr_full.yaml; do
    NAME=$(basename "$CFG" .yaml)
    echo "[train] $NAME"
    python -m src.train --config "$CFG" --device cuda 2>&1 | tee "logs/train_${NAME}.log"
  done
fi
echo "DONE"
