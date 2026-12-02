#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source /DATA/ramendra_2511ai39/miniconda3/etc/profile.d/conda.sh
conda activate plantdg
python - <<'PY'
from pathlib import Path
import json
from collections import Counter
from src.data import index_plantvillage, index_plantdoc_test, load_class_map, stratified_801010
cm = load_class_map('dataset/metadata/joint_27_class_map.json')
pv = index_plantvillage(Path('dataset/raw/PlantVillage-Dataset/raw/color'), cm)
pd = index_plantdoc_test(Path('dataset/raw/PlantDoc-Dataset'), cm)
tr, va, te = stratified_801010(pv, 42)
report = {
  'n_plantvillage_matched': len(pv),
  'n_plantdoc_test_matched': len(pd),
  'paper_plantdoc_test_reported': 236,
  'split_801010': {'train': len(tr), 'val': len(va), 'test': len(te)},
  'plantdoc_per_class': dict(sorted(Counter(r['label'] for r in pd).items())),
  'missing_pv': [c['name'] for c in cm['classes'] if not any(r['label']==c['id'] for r in pv)],
  'missing_pd': [c['name'] for c in cm['classes'] if not any(r['label']==c['id'] for r in pd)],
}
Path('dataset/metadata/verify_report.json').write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
PY
