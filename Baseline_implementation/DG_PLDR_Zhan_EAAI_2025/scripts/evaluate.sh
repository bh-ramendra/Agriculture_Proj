#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source /DATA/ramendra_2511ai39/miniconda3/etc/profile.d/conda.sh
conda activate plantdg
CFG="${1:?config}"
CKPT="${2:?checkpoint}"
python -m src.evaluate --config "$CFG" --checkpoint "$CKPT" --split both
