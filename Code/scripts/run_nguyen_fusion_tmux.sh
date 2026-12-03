#!/usr/bin/env bash
# Source-only frozen backbone fusion on Nguyen et al. protocol (seeds 42/7/1337).
# Extracts CLIP ViT-L/14 + ViT-B/16, then fuses with DINOv2 ViT-L/ViT-B.
set -euo pipefail
cd "$(dirname "$0")/.."

PY="${PY:-/DATA/ramendra_2511ai39/miniconda3/envs/plantdg/bin/python}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"

log() {
  echo "===== $* $(date) ====="
}

echo "START $(date) CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
log "extract CLIP ViT-L/14 and ViT-B/16 @224"
"$PY" scripts/nguyen_backbone_fusion.py --extract clip_vitl14 clip_vitb16 --batch-size 32
log "fusion probe, 3 seeds"
"$PY" scripts/nguyen_backbone_fusion.py --probe
echo "ALL_DONE $(date)"
