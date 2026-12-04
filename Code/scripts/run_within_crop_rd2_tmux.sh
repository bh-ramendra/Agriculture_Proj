#!/usr/bin/env bash
# RD2 within-crop probe on paper protocol (ViT-L@518) then our protocol cache.
set -euo pipefail
cd "$(dirname "$0")/.."
source ~/miniconda3/etc/profile.d/conda.sh
conda activate plantdg
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
PY=python
LOG_DIR=results/nguyen_protocol
mkdir -p "$LOG_DIR" results
LOG="$LOG_DIR/within_crop_rd2_run.log"
echo "GPU=$CUDA_VISIBLE_DEVICES start $(date)" | tee "$LOG"
"$PY" -u scripts/within_crop_rd2.py --protocol nguyen --backbone vitl14 --size 518 \
  2>&1 | tee -a "$LOG"
"$PY" -u scripts/within_crop_rd2.py --protocol ours \
  2>&1 | tee -a "$LOG"
echo "done $(date)" | tee -a "$LOG"
