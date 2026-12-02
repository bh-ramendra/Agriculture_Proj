#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source /DATA/ramendra_2511ai39/miniconda3/etc/profile.d/conda.sh
conda activate plantdg
CFG="${1:?config yaml}"
EXTRA="${@:2}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
python -m src.train --config "$CFG" $EXTRA
