#!/usr/bin/env bash
# Full Frozen DINOv2-B linear-probe reproduction (224 then optional 518).
set -euo pipefail
cd "$(dirname "$0")/.."
source /DATA/ramendra_2511ai39/miniconda3/etc/profile.d/conda.sh
conda activate plantdg

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
mkdir -p logs results checkpoints dataset/processed/features dataset/processed/models

echo "[1/6] verify datasets"
bash scripts/verify_datasets.sh | tee logs/verify_datasets.log

echo "[2/6] download DINOv2-B weights if needed"
bash scripts/download_weights.sh | tee logs/download_weights.log

CFG224=configs/dinov2b_224.yaml
SEED=$(python -c "import yaml; print(yaml.safe_load(open('$CFG224'))['seed'])")
FEAT=dataset/processed/features/res224_seed${SEED}
mkdir -p "$FEAT"

echo "[3/6] prepare splits seed=${SEED}"
python -m src.prepare_splits --config "$CFG224" | tee logs/prepare_splits.log

echo "[4/6] extract features 224"
for SPLIT in pv_train pv_val pv_test plantdoc_test; do
  python -m src.extract_features \
    --config "$CFG224" \
    --split_csv "dataset/splits/seed_${SEED}/${SPLIT}.csv" \
    --out "${FEAT}/${SPLIT}.pt" \
    --device cuda \
    2>&1 | tee "logs/extract_${SPLIT}_224.log"
done

echo "[5/6] train sklearn linear probe"
OUT=results/frozen_dinov2b_linear_224/seed_${SEED}
python -m src.train_linear_probe \
  --config "$CFG224" \
  --train_features "${FEAT}/pv_train.pt" \
  --val_features "${FEAT}/pv_val.pt" \
  --test_features "${FEAT}/pv_test.pt" \
  --target_features "${FEAT}/plantdoc_test.pt" \
  --out_dir "$OUT" | tee logs/linear_probe_224.log

echo "[6/6] optional 518 extraction+probe (memory heavy; skip if SKIP_518=1)"
if [[ "${SKIP_518:-0}" != "1" ]]; then
  CFG518=configs/dinov2b_518.yaml
  FEAT518=dataset/processed/features/res518_seed${SEED}
  mkdir -p "$FEAT518"
  for SPLIT in pv_train pv_val plantdoc_test; do
    python -m src.extract_features \
      --config "$CFG518" \
      --split_csv "dataset/splits/seed_${SEED}/${SPLIT}.csv" \
      --out "${FEAT518}/${SPLIT}.pt" \
      --device cuda \
      2>&1 | tee "logs/extract_${SPLIT}_518.log"
  done
  OUT518=results/frozen_dinov2b_linear_518/seed_${SEED}
  python -m src.train_linear_probe \
    --config "$CFG518" \
    --train_features "${FEAT518}/pv_train.pt" \
    --val_features "${FEAT518}/pv_val.pt" \
    --target_features "${FEAT518}/plantdoc_test.pt" \
    --out_dir "$OUT518" | tee logs/linear_probe_518.log
fi

echo "DONE. See results/ and logs/"
