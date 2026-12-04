#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source ~/miniconda3/etc/profile.d/conda.sh
conda activate plantdg
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
LOG=results/nguyen_protocol/tomato_within_crop_run.log
mkdir -p results/nguyen_protocol
echo "GPU=$CUDA_VISIBLE_DEVICES start $(date)" | tee "$LOG"

# 1) CLS tomato specialists on paper protocol ViT-L@518
python -u scripts/tomato_within_crop.py --protocol nguyen --backbone vitl14 --size 518 \
  2>&1 | tee -a "$LOG"

# 2) Extract salient lesion-proxy features @224 (paper preprocess), then re-score tomato with them
if [[ ! -f results/features/nguyen_protocol/vitl14_224_salient.pt ]]; then
  python -u scripts/extract_nguyen_salient.py --size 224 --batch-size 8 \
    2>&1 | tee -a "$LOG"
fi

# Build a path-bank helper run: tomato script currently uses CLS; add salient via small follow-up
python -u scripts/tomato_salient_followup.py \
  2>&1 | tee -a "$LOG"

# 3) Our protocol with existing salient cache
python -u scripts/tomato_within_crop.py --protocol ours \
  2>&1 | tee -a "$LOG"

echo "done $(date)" | tee -a "$LOG"
