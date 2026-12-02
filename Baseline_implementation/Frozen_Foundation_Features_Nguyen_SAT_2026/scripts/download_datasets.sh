#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p dataset/raw dataset/metadata
cat > dataset/dataset_download_report.md <<'EOF'
# Dataset download report — Frozen Foundation Features (Nguyen et al., SAT 2026)

## Datasets required by the paper

| Domain | Dataset | Role |
|---|---|---|
| Laboratory source | PlantVillage (Hughes et al.) | Train/val/test 80/10/10 on 27-class intersection |
| Field target | PlantDoc (Singh et al.) | Official **test** split only for primary evaluation |
| Second field set | Plant Pathology 2021 (FGVC8) | Independent replication (optional; not required for headline) |

## Local acquisition

`/DATA` is ~100% full. Existing local clones are **symlinked** (not re-downloaded):

- `dataset/raw/PlantVillage-Dataset` → `Agriculture_project/Resource/github/PlantVillage-Dataset`
- `dataset/raw/PlantDoc-Dataset` → `Agriculture_project/Resource/github/PlantDoc-Dataset`

DINOv2 ViT-B/14 weights: `scripts/download_weights.sh` → `dataset/processed/models/` (stored under `/tmp/ramendra_agriculture_baseline` via symlink because `/DATA` lacks space).
EOF
ln -sfn /DATA/ramendra_2511ai39/Agriculture_project/Resource/github/PlantVillage-Dataset dataset/raw/PlantVillage-Dataset
ln -sfn /DATA/ramendra_2511ai39/Agriculture_project/Resource/github/PlantDoc-Dataset dataset/raw/PlantDoc-Dataset
echo "OK"
ls -la dataset/raw/
