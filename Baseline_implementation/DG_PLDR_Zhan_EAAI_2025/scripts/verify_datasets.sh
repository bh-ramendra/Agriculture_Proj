#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source /DATA/ramendra_2511ai39/miniconda3/etc/profile.d/conda.sh
conda activate plantdg
python - <<'PY'
from pathlib import Path
from collections import Counter
import json
from src.data import index_domain, load_class_map, stratified_split

cm = load_class_map("dataset/metadata/dg_plant_27_class_map.json")
src = Path("dataset/raw/PlantVillage-Dataset/raw/color")
tgt = Path("dataset/raw/PlantDoc-Dataset")
assert src.is_dir(), src
assert tgt.is_dir(), tgt
source = index_domain(src, cm, "source")
target = index_domain(tgt, cm, "target")
print("source_images", len(source), "classes", len(Counter(r['label'] for r in source)))
print("target_images", len(target), "classes", len(Counter(r['label'] for r in target)))
print("per_class_source", dict(sorted(Counter(r['label'] for r in source).items())))
print("per_class_target", dict(sorted(Counter(r['label'] for r in target).items())))
missing_src = [c['name'] for c in cm['classes'] if not any(r['label']==c['id'] for r in source)]
missing_tgt = [c['name'] for c in cm['classes'] if not any(r['label']==c['id'] for r in target)]
print("missing_source_classes", missing_src)
print("missing_target_classes", missing_tgt)
train, val = stratified_split(source, 0.6, 42)
print("split_6_4", len(train), len(val))
Path("dataset/metadata").mkdir(exist_ok=True)
Path("dataset/metadata/verify_report.json").write_text(json.dumps({
  "n_source": len(source), "n_target": len(target),
  "n_train_60": len(train), "n_val_40": len(val),
  "missing_source_classes": missing_src, "missing_target_classes": missing_tgt,
}, indent=2))
print("WROTE dataset/metadata/verify_report.json")
PY
