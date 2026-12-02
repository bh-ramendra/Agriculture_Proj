"""Sklearn L2-regularized multinomial logistic regression probe (paper Sec 3.2).

C=1.0, solver=lbfgs, max_iter=3000. Fit on PlantVillage train features only.
No field data used for hyperparameter selection.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import torch
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import load_class_map


def load_feat(path: Path):
    obj = torch.load(path, map_location="cpu")
    return obj["features"].numpy(), obj["labels"].numpy(), obj.get("paths", [])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--train_features", required=True)
    parser.add_argument("--val_features", required=True)
    parser.add_argument("--test_features", default="")
    parser.add_argument("--target_features", required=True)
    parser.add_argument("--out_dir", required=True)
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    class_map = load_class_map(cfg["class_map"])
    names = [c["name"] for c in class_map["classes"]]

    x_tr, y_tr, _ = load_feat(Path(args.train_features))
    x_va, y_va, _ = load_feat(Path(args.val_features))
    x_tg, y_tg, p_tg = load_feat(Path(args.target_features))

    clf = LogisticRegression(
        penalty="l2",
        C=float(cfg.get("logistic_C", 1.0)),
        solver="lbfgs",
        max_iter=int(cfg.get("logistic_max_iter", 3000)),
        multi_class="multinomial",
        random_state=int(cfg["seed"]),
    )
    clf.fit(x_tr, y_tr)

    def pack(x, y, split_name):
        pred = clf.predict(x)
        return {
            "split": split_name,
            "accuracy": float(accuracy_score(y, pred)),
            "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
            "classification_report": classification_report(y, pred, target_names=names, zero_division=0, digits=4),
            "confusion_matrix": confusion_matrix(y, pred, labels=list(range(len(names)))).tolist(),
            "y_true": y.tolist(),
            "y_pred": pred.tolist(),
        }

    results = {
        "train": pack(x_tr, y_tr, "pv_train"),
        "val": pack(x_va, y_va, "pv_val"),
        "plantdoc_test": pack(x_tg, y_tg, "plantdoc_test"),
    }
    if args.test_features:
        x_te, y_te, _ = load_feat(Path(args.test_features))
        results["pv_test"] = pack(x_te, y_te, "pv_test")

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(clf, out / "logistic_regression.joblib")
    serializable = {}
    for k, v in results.items():
        serializable[k] = {kk: vv for kk, vv in v.items() if kk != "classification_report"}
        (out / f"{k}_classification_report.txt").write_text(v["classification_report"])
    (out / "metrics.json").write_text(json.dumps(serializable, indent=2))
    # predictions on PlantDoc (TSV: paths may contain commas)
    pred = clf.predict(x_tg)
    with (out / "plantdoc_predictions.csv").open("w") as f:
        f.write("path\tlabel\tpred\n")
        for p, yt, yp in zip(p_tg, y_tg, pred):
            f.write(f"{p}\t{int(yt)}\t{int(yp)}\n")
    # also rewrite a recoverable copy from arrays if an old comma-broken file exists
    with (out / "plantdoc_predictions.tsv").open("w") as f:
        f.write("path\tlabel\tpred\n")
        for p, yt, yp in zip(p_tg, y_tg, pred):
            f.write(f"{p}\t{int(yt)}\t{int(yp)}\n")

    summary = {
        "plantdoc_acc": results["plantdoc_test"]["accuracy"],
        "plantdoc_macro_f1": results["plantdoc_test"]["macro_f1"],
        "pv_val_acc": results["val"]["accuracy"],
        "pv_val_macro_f1": results["val"]["macro_f1"],
        "paper_reference_dinov2b_224": {"acc": 0.483, "macro_f1": 0.455},
        "paper_reference_dinov2b_518": {"acc": 0.511, "macro_f1": 0.495},
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
