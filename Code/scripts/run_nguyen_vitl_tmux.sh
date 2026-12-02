#!/usr/bin/env bash
# Nguyen et al. protocol, seeds 42 / 7 / 1337:
# paper ViT-B@224 probe on rebuilt splits, then frozen ViT-L@224 extract + probe.
set -euo pipefail
cd "$(dirname "$0")/.."

PY="${PY:-/DATA/ramendra_2511ai39/miniconda3/envs/plantdg/bin/python}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-2}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"

log() {
  echo "===== $* $(date) ====="
}

echo "START $(date) CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
log "paper ViT-B@224 probe, 3 seeds"
"$PY" scripts/nguyen_protocol_backbones.py --backbone vitb14 --size 224 --probe
log "extract ViT-L@224"
"$PY" scripts/nguyen_protocol_backbones.py --backbone vitl14 --size 224 --extract --batch-size 16
log "ViT-L@224 probe, 3 seeds"
"$PY" scripts/nguyen_protocol_backbones.py --backbone vitl14 --size 224 --probe
echo "ALL_DONE $(date)"
