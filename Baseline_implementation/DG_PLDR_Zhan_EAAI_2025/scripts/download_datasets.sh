#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p dataset/raw dataset/metadata
REPORT=dataset/dataset_download_report.md
cat > "$REPORT" <<'EOF'
# Dataset download report — DG-PLDR (Zhan et al., EAAI 2025)

## Official DG benchmarks (required for exact paper numbers)

The official packaged benchmarks (`Plant_Src`, `Plant_Trg`, `Apple_*`, etc.) are **not** in the public GitHub repository.

Access procedure (from official README):
1. Email `seabearlmx@gmail.com` from an **organization email**
2. Request the DG-PLDR benchmark images
3. Place extracted folders under `dataset/raw/official_benchmarks/`
4. Point configs `plantvillage_color` / `plantdoc_root` (or add official-root keys) to those paths

**Status:** BLOCKED until email delivery. Exact published DG-Plant / DG-Apple / … numbers cannot be claimed without these packages.

## Public fallback used for runnable reproduction

Symlinks (no copies; `/DATA` disk nearly full):

| Resource | Path |
|---|---|
| PlantVillage | `dataset/raw/PlantVillage-Dataset` → `Resource/github/PlantVillage-Dataset` |
| PlantDoc | `dataset/raw/PlantDoc-Dataset` → `Resource/github/PlantDoc-Dataset` |
| AppleLeaf9 | `dataset/raw/AppleLeaf9` → `Resource/github/AppleLeaf9` |
| Official code | `dataset/raw/official_DG-PLDR_repo` → `Resource/github/DG-PLDR` |

Label space: 27-class DG-Plant metainfo from official `resnet_50_dg_plant.py`.

Protocol deviation: public PlantVillage→PlantDoc reconstruction with stratified 6:4 source split (paper Table 1 ratio), PlantDoc train+test as unseen target pool. This is a **faithful reimplementation on public data**, not an exact official-benchmark reproduction.
EOF

# Ensure symlinks
ln -sfn /DATA/ramendra_2511ai39/Agriculture_project/Resource/github/PlantVillage-Dataset dataset/raw/PlantVillage-Dataset
ln -sfn /DATA/ramendra_2511ai39/Agriculture_project/Resource/github/PlantDoc-Dataset dataset/raw/PlantDoc-Dataset
ln -sfn /DATA/ramendra_2511ai39/Agriculture_project/Resource/github/AppleLeaf9 dataset/raw/AppleLeaf9
ln -sfn /DATA/ramendra_2511ai39/Agriculture_project/Resource/github/DG-PLDR dataset/raw/official_DG-PLDR_repo
echo "Wrote $REPORT"
ls -la dataset/raw/
