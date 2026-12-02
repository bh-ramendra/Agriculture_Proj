"""Build PlantVillage 80/10/10 and PlantDoc-test CSVs for a given seed."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import (
    index_plantdoc_test,
    index_plantvillage,
    load_class_map,
    stratified_801010,
    write_csv,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    cm = load_class_map(cfg["class_map"])
    pv = index_plantvillage(Path(cfg["plantvillage_color"]), cm)
    pd = index_plantdoc_test(Path(cfg["plantdoc_root"]), cm)
    train, val, test = stratified_801010(pv, int(cfg["seed"]))
    split_dir = Path(cfg["split_dir"]) / f"seed_{cfg['seed']}"
    write_csv(train, split_dir / "pv_train.csv")
    write_csv(val, split_dir / "pv_val.csv")
    write_csv(test, split_dir / "pv_test.csv")
    write_csv(pd, split_dir / "plantdoc_test.csv")
    meta = {
        "seed": cfg["seed"],
        "n_pv_total": len(pv),
        "n_train": len(train),
        "n_val": len(val),
        "n_pv_test": len(test),
        "n_plantdoc_test": len(pd),
        "paper_plantdoc_test_reported": 236,
    }
    (split_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
