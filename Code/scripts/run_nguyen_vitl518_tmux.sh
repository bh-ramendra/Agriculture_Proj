#!/usr/bin/env bash
# Nguyen et al. protocol, seeds 42 / 7 / 1337: frozen ViT-L@518 extract + probe.
# Paper's best (ViT-B@518) is 51.1% / 0.495 on the 236-image PlantDoc test.
set -euo pipefail
cd "$(dirname "$0")/.."

PY="${PY:-/DATA/ramendra_2511ai39/miniconda3/envs/plantdg/bin/python}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"

log() {
  echo "===== $* $(date) ====="
}

echo "START $(date) CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
log "extract ViT-L@518"
"$PY" scripts/nguyen_protocol_backbones.py --backbone vitl14 --size 518 --extract --batch-size 8
log "ViT-L@518 probe, 3 seeds"
"$PY" scripts/nguyen_protocol_backbones.py --backbone vitl14 --size 518 --probe
echo "ALL_DONE $(date)"
