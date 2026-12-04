#!/usr/bin/env bash
# PP2021 download → ViT-L feature extract → SRDR/force eval (Nguyen protocol)
set -euo pipefail
cd "$(dirname "$0")/.."
source ~/miniconda3/etc/profile.d/conda.sh
conda activate plantdg
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
mkdir -p results/nguyen_protocol ../Resource/datasets/pp2021
LOG=results/nguyen_protocol/pp2021_run.log
echo "GPU=$CUDA_VISIBLE_DEVICES start $(date)" | tee "$LOG"

python -u scripts/pp2021_prepare_and_eval.py --all --size 518 --batch-size 8 \
  2>&1 | tee -a "$LOG"

echo "done $(date)" | tee -a "$LOG"
