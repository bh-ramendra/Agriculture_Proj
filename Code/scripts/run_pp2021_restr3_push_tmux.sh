#!/usr/bin/env bash
# PP2021 restricted-3 push: apple specialist + EffNet fuse + ViT-B diagnostic
set -euo pipefail
cd "$(dirname "$0")/.."
source ~/miniconda3/etc/profile.d/conda.sh
conda activate plantdg
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
mkdir -p results/nguyen_protocol logs
LOG=results/nguyen_protocol/pp2021_restricted3_push.log
echo "GPU=$CUDA_VISIBLE_DEVICES start $(date)" | tee "$LOG"

python -u scripts/pp2021_restricted3_push.py \
  --dino-size 518 --effnet-size 224 --batch-size 32 --workers 4 \
  2>&1 | tee -a "$LOG"

echo "done $(date)" | tee -a "$LOG"
