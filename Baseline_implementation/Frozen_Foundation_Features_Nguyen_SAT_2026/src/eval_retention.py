"""Paper Sec 4.5 taxonomic retention and restricted-3 metrics (Nguyen et al.).

NOT a crop-gated probe. The paper never defines crop-gated training.
This script only evaluates saved full-27 predictions.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import yaml


def crop_of(class_name: str) -> str:
    return class_name.split("_", 1)[0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--predictions_csv", required=True)
    parser.add_argument("--out_dir", required=True)
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    class_map = json.loads(Path(cfg["class_map"]).read_text())
    names = [c["name"] for c in class_map["classes"]]
    id_to_crop = {c["id"]: crop_of(c["name"]) for c in class_map["classes"]}
    crop_to_ids = defaultdict(list)
    for c in class_map["classes"]:
        crop_to_ids[crop_of(c["name"])].append(c["id"])

    rows = []
    with open(args.predictions_csv) as f:
        header = f.readline()
        delim = "\t" if "\t" in header else ","
        for line in f:
            line = line.rstrip("\n")
            if delim == "\t":
                path_s, label, pred = line.split("\t")
            else:
                path_s, label, pred = line.rsplit(",", 2)
            rows.append({"path": path_s, "y": int(label), "pred": int(pred)})

    n = len(rows)
    correct_full = sum(1 for r in rows if r["y"] == r["pred"])
    full27_acc = correct_full / max(n, 1)

    # Taxonomic retention ρ over all images: predicted crop == true crop
    retained = [r for r in rows if id_to_crop[r["y"]] == id_to_crop[r["pred"]]]
    rho = len(retained) / max(n, 1)
    # Within-taxon disease accuracy on retained images
    a_restr_ret = (
        sum(1 for r in retained if r["y"] == r["pred"]) / max(len(retained), 1)
    )

    # Per-crop restricted metrics (decision space = classes of that crop only)
    per_crop = {}
    for crop, ids in sorted(crop_to_ids.items()):
        subset = [r for r in rows if r["y"] in ids]
        if not subset:
            continue
        # restricted: remap preds outside crop to a wrong in-crop class for scoring
        # Paper restricted-3: decision restricted to the crop's classes.
        # Evaluate accuracy among true crop samples using argmax over crop logits
        # is unavailable from class preds alone; approximate by accepting pred if
        # pred in crop and equals y, else wrong. This matches closed restricted
        # evaluation when the saved pred was from full-27 (conservative).
        correct_restr = 0
        for r in subset:
            if r["pred"] in ids and r["pred"] == r["y"]:
                correct_restr += 1
            elif r["pred"] in ids:
                pass
        # Better restricted accuracy requires crop-masked logits. Recompute from
        # joblib + features when available; here report retention-style restricted.
        per_crop[crop] = {
            "n": len(subset),
            "full27_acc_on_crop": sum(1 for r in subset if r["y"] == r["pred"]) / len(subset),
            "retention_on_crop": sum(1 for r in subset if id_to_crop[r["pred"]] == crop) / len(subset),
        }

    # Apple restricted-3 as highlighted in the paper
    apple_ids = set(crop_to_ids["Apple"])
    apple_rows = [r for r in rows if r["y"] in apple_ids]
    apple_retained = [r for r in apple_rows if r["pred"] in apple_ids]
    apple = {
        "n": len(apple_rows),
        "A27": sum(1 for r in apple_rows if r["y"] == r["pred"]) / max(len(apple_rows), 1),
        "rho_retention": len(apple_retained) / max(len(apple_rows), 1),
        "A_restr_given_ret": sum(1 for r in apple_retained if r["y"] == r["pred"])
        / max(len(apple_retained), 1),
    }

    out = {
        "note": "Evaluation metrics from Nguyen et al. Sec 4.5. Not a crop-gated probe.",
        "n_plantdoc": n,
        "full27_accuracy": full27_acc,
        "global_retention_rho": rho,
        "A_restr_given_ret_global": a_restr_ret,
        "apple_decomposition": apple,
        "per_crop": per_crop,
        "class_names": names,
    }
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "retention_restricted_metrics.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
