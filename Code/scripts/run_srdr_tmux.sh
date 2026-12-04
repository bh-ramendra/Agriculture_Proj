#!/usr/bin/env bash
# SRDR: Selective Retention–Discrimination Recognition
set -euo pipefail
cd "$(dirname "$0")/.."
source ~/miniconda3/etc/profile.d/conda.sh
conda activate plantdg
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
mkdir -p results/nguyen_protocol
LOG=results/nguyen_protocol/srdr_run.log
echo "GPU=$CUDA_VISIBLE_DEVICES start $(date)" | tee "$LOG"

python -u scripts/srdr_selective.py --protocol nguyen --backbone vitl14 --size 518 \
  2>&1 | tee -a "$LOG"

python -u scripts/srdr_selective.py --protocol ours \
  2>&1 | tee -a "$LOG"

echo "done $(date)" | tee -a "$LOG"
