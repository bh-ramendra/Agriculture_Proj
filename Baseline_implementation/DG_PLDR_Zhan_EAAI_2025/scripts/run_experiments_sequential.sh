#!/usr/bin/env bash
# Sequential DG-PLDR public-fallback experiments. Skips completed runs.
set -euo pipefail
cd "$(dirname "$0")/.."
source /DATA/ramendra_2511ai39/miniconda3/etc/profile.d/conda.sh
conda activate plantdg
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
mkdir -p logs results checkpoints

echo "[DG] START $(date -Is) GPU=$CUDA_VISIBLE_DEVICES" | tee logs/sequential_experiments.log

run_one() {
  local CFG="$1"
  local NAME
  NAME=$(basename "$CFG" .yaml)
  local BEST="checkpoints/${NAME/baseline_resnet50/baseline_resnet50_full}/seed_42/best_model.pth"
  # Resolve experiment name from yaml
  local EXP
  EXP=$(python -c "import yaml; print(yaml.safe_load(open('$CFG'))['experiment'])")
  local SEED
  SEED=$(python -c "import yaml; print(yaml.safe_load(open('$CFG'))['seed'])")
  BEST="checkpoints/${EXP}/seed_${SEED}/best_model.pth"
  if [[ -f "$BEST" ]]; then
    echo "[DG] SKIP $EXP (best_model exists)" | tee -a logs/sequential_experiments.log
    return 0
  fi
  echo "[DG] TRAIN $EXP $(date -Is)" | tee -a logs/sequential_experiments.log
  python -m src.train --config "$CFG" --device cuda \
    2>&1 | tee "logs/train_${EXP}.log"
  local EC=${PIPESTATUS[0]}
  echo "[DG] TRAIN_${EXP}_EXIT=$EC $(date -Is)" | tee -a logs/sequential_experiments.log
  if [[ "$EC" -ne 0 ]]; then
    echo "[DG] FAIL $EXP — stopping sequence" | tee -a logs/sequential_experiments.log
    exit "$EC"
  fi
}

# Order: baseline → SSD ablation → LPMS ablation → full
run_one configs/baseline_resnet50.yaml
run_one configs/dgpldr_ssd_only.yaml
run_one configs/dgpldr_lpms_only.yaml
run_one configs/dgpldr_full.yaml

echo "[DG] DONE $(date -Is)" | tee -a logs/sequential_experiments.log
