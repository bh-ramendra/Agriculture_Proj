"""Restricted-k accuracy using saved features + logistic probe (paper Sec 3.1/4.5).

For each sample, restrict softmax/decision to the true crop's class subset.
This is the paper's restricted metric, not a crop-gated training architecture.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import joblib
import numpy as np
import torch
import yaml


def crop_of(name: str) -> str:
    return name.split("_", 1)[0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--features", required=True)
    parser.add_argument("--probe", required=True)
    parser.add_argument("--out_dir", required=True)
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    class_map = json.loads(Path(cfg["class_map"]).read_text())
    names = [c["name"] for c in class_map["classes"]]
    crop_to_ids = defaultdict(list)
    id_to_crop = {}
    for c in class_map["classes"]:
        crop = crop_of(c["name"])
        crop_to_ids[crop].append(c["id"])
        id_to_crop[c["id"]] = crop

    obj = torch.load(args.features, map_location="cpu")
    x = obj["features"].numpy()
    y = obj["labels"].numpy()
    clf = joblib.load(args.probe)
    # decision_function / predict_proba over full 27
    if hasattr(clf, "predict_proba"):
        probs = clf.predict_proba(x)
    else:
        scores = clf.decision_function(x)
        # softmax
        scores = scores - scores.max(axis=1, keepdims=True)
        probs = np.exp(scores)
        probs = probs / probs.sum(axis=1, keepdims=True)

    pred_full = probs.argmax(axis=1)
    full_acc = float((pred_full == y).mean())

    pred_restr = np.zeros_like(y)
    for i, yi in enumerate(y):
        ids = crop_to_ids[id_to_crop[int(yi)]]
        local = probs[i, ids]
        pred_restr[i] = ids[int(local.argmax())]
    restr_acc = float((pred_restr == y).mean())

    retained = id_to_crop_arr = np.array([id_to_crop[int(t)] == id_to_crop[int(p)] for t, p in zip(y, pred_full)])
    rho = float(retained.mean())
    if retained.any():
        a_ret = float((pred_full[retained] == y[retained]).mean())
    else:
        a_ret = 0.0

    # Apple restricted-3
    apple_ids = np.array(crop_to_ids["Apple"])
    apple_mask = np.isin(y, apple_ids)
    if apple_mask.any():
        ya = y[apple_mask]
        pa = pred_full[apple_mask]
        probs_a = probs[apple_mask][:, apple_ids]
        pred_a_restr = apple_ids[probs_a.argmax(axis=1)]
        apple = {
            "n": int(apple_mask.sum()),
            "full27_acc": float((pa == ya).mean()),
            "restricted3_acc": float((pred_a_restr == ya).mean()),
            "retention": float(np.isin(pa, apple_ids).mean()),
        }
    else:
        apple = {}

    out = {
        "note": "Paper restricted metric via crop-masked logits at eval time. Not crop-gated training.",
        "n": int(len(y)),
        "full27_accuracy": full_acc,
        "restricted_within_true_crop_accuracy": restr_acc,
        "retention_rho": rho,
        "A_restr_given_retention": a_ret,
        "apple": apple,
    }
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "restricted_from_features.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
