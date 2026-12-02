#!/usr/bin/env bash
# 518 extract + linear probe only. Does NOT touch 224 outputs.
set -euo pipefail
cd "$(dirname "$0")/.."
source /DATA/ramendra_2511ai39/miniconda3/etc/profile.d/conda.sh
conda activate plantdg
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-2}"

CFG=configs/dinov2b_518.yaml
SEED=42
FEAT=dataset/processed/features/res518_seed${SEED}
OUT=results/frozen_dinov2b_linear_518/seed_${SEED}
mkdir -p logs "$FEAT" "$OUT"

echo "[518] START $(date -Is) GPU=$CUDA_VISIBLE_DEVICES" | tee logs/run_518.log

# Reuse existing seed_42 splits (already verified)
test -f dataset/splits/seed_${SEED}/pv_train.csv

for SPLIT in pv_train pv_val pv_test plantdoc_test; do
  OUT_PT="${FEAT}/${SPLIT}.pt"
  if [[ -f "$OUT_PT" ]]; then
    echo "[518] skip extract $SPLIT (exists)" | tee -a logs/run_518.log
    continue
  fi
  echo "[518] extract $SPLIT" | tee -a logs/run_518.log
  python -m src.extract_features \
    --config "$CFG" \
    --split_csv "dataset/splits/seed_${SEED}/${SPLIT}.csv" \
    --out "$OUT_PT" \
    --device cuda \
    --batch-size 1 \
    2>&1 | tee "logs/extract_${SPLIT}_518.log"
  echo "[518] extract_${SPLIT}_EXIT=$?" | tee -a logs/run_518.log
done

if [[ -f "$OUT/summary.json" ]]; then
  echo "[518] probe already exists; skip" | tee -a logs/run_518.log
else
  python -m src.train_linear_probe \
    --config "$CFG" \
    --train_features "${FEAT}/pv_train.pt" \
    --val_features "${FEAT}/pv_val.pt" \
    --test_features "${FEAT}/pv_test.pt" \
    --target_features "${FEAT}/plantdoc_test.pt" \
    --out_dir "$OUT" 2>&1 | tee logs/linear_probe_518.log
  echo "[518] probe_EXIT=$?" | tee -a logs/run_518.log
  cp -n configs/dinov2b_518.yaml "$OUT/experiment_config.yaml" || true
fi

# Paper restricted/retention eval on 518
python -m src.eval_restricted_from_features \
  --config "$CFG" \
  --features "${FEAT}/plantdoc_test.pt" \
  --probe "$OUT/logistic_regression.joblib" \
  --out_dir "$OUT" 2>&1 | tee -a logs/run_518.log

echo "[518] DONE $(date -Is)" | tee -a logs/run_518.log
