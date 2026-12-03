#!/usr/bin/env bash
# Nguyen et al. protocol, seeds 42 / 7 / 1337: frozen ViT-L@224 with
# PlantVillage-only nuisance-subspace projection (composite invariant pairs).
set -euo pipefail
cd "$(dirname "$0")/.."

PY="${PY:-/DATA/ramendra_2511ai39/miniconda3/envs/plantdg/bin/python}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"

log() {
  echo "===== $* $(date) ====="
}

echo "START $(date) CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
log "extract ViT-L@224 composites"
"$PY" scripts/nguyen_nuisance_projection.py --size 224 --extract --n-images 8000 --views 2 --batch-size 16
log "nuisance projection probe, 3 seeds"
"$PY" scripts/nguyen_nuisance_projection.py --size 224 --probe
echo "ALL_DONE $(date)"
