"""Apply our crop gate to the Nguyen et al. reproduction features.

Same frozen DINOv2 features, same PlantVillage train split, same 236-image
PlantDoc official test set. The disease probe is the reproduction's saved
sklearn logistic regression (the paper's exact head). The only change is a
crop head that masks diseases of other crops. PlantDoc is the final score only.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score

BASE = Path(__file__).resolve().parents[2] / "Baseline_implementation" / "Frozen_Foundation_Features_Nguyen_SAT_2026"


def load(path: Path):
    obj = torch.load(path, map_location="cpu")
    return obj["features"].numpy(), obj["labels"].numpy()


def train_crop_head(x_tr, crop_tr, x_va, crop_va, num_crops: int, seed: int, epochs: int = 40) -> torch.nn.Linear:
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mean = x_tr.mean(0, keepdims=True)
    std = x_tr.std(0, keepdims=True) + 1e-6
    xt = torch.tensor((x_tr - mean) / std, dtype=torch.float32, device=device)
    yt = torch.tensor(crop_tr, dtype=torch.long, device=device)
    xv = torch.tensor((x_va - mean) / std, dtype=torch.float32, device=device)
    counts = torch.bincount(yt, minlength=num_crops).float().clamp_min(1)
    weights = counts.sum() / (num_crops * counts)
    head = torch.nn.Linear(xt.shape[1], num_crops).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-4)
    best_acc, best_state = -1.0, None
    for _ in range(epochs):
        order = torch.randperm(len(yt), device=device)
        for start in range(0, len(yt), 512):
            index = order[start : start + 512]
            loss = F.cross_entropy(head(xt[index]), yt[index], weight=weights)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            acc = float((head(xv).argmax(1).cpu().numpy() == crop_va).mean())
        if acc >= best_acc:
            best_acc, best_state = acc, {k: v.clone() for k, v in head.state_dict().items()}
    head.load_state_dict(best_state)
    head = head.cpu()
    head.mean, head.std = mean, std
    return head


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", default=str(BASE / "dataset/processed/features/res224_seed42"))
    parser.add_argument("--probe", default=str(BASE / "results/frozen_dinov2b_linear_224/seed_42/logistic_regression.joblib"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    names = [c["name"] for c in json.loads((BASE / "dataset/metadata/joint_27_class_map.json").read_text())["classes"]]
    crops = sorted({name.split("_")[0] for name in names})
    class_to_crop = np.array([crops.index(name.split("_")[0]) for name in names])

    feature_dir = Path(args.features)
    x_tr, y_tr = load(feature_dir / "pv_train.pt")
    x_va, y_va = load(feature_dir / "pv_val.pt")
    x_tg, y_tg = load(feature_dir / "plantdoc_test.pt")

    disease = joblib.load(args.probe)
    crop = train_crop_head(x_tr, class_to_crop[y_tr], x_va, class_to_crop[y_va], len(crops), args.seed)

    def predict(x, mode: str):
        logits = disease.predict_log_proba(x)
        if mode == "paper_linear_probe":
            return logits.argmax(1)
        if mode == "crop_gated":
            with torch.no_grad():
                crop_id = crop(torch.tensor((x - crop.mean) / crop.std, dtype=torch.float32)).argmax(1).numpy()
        else:
            crop_prob = np.zeros((len(x), len(crops)))
            np.add.at(crop_prob.T, class_to_crop, np.exp(logits).T)
            crop_id = crop_prob.argmax(1)
        allowed = class_to_crop[None, :] == crop_id[:, None]
        return np.where(allowed, logits, -1e9).argmax(1)

    report = {"features": str(feature_dir), "probe": args.probe, "seed": args.seed, "n_plantdoc": int(len(y_tg))}
    for mode in ("paper_linear_probe", "crop_gated", "crop_marginal_gate"):
        pred_va = predict(x_va, mode)
        pred_tg = predict(x_tg, mode)
        retention = float((class_to_crop[pred_tg] == class_to_crop[y_tg]).mean())
        report[mode] = {
            "pv_val_acc": float(accuracy_score(y_va, pred_va)),
            "pv_val_macro_f1": float(f1_score(y_va, pred_va, average="macro", zero_division=0)),
            "plantdoc_acc": float(accuracy_score(y_tg, pred_tg)),
            "plantdoc_macro_f1": float(f1_score(y_tg, pred_tg, average="macro", zero_division=0)),
            "plantdoc_crop_retention": retention,
        }
        r = report[mode]
        print(f"{mode}: plantdoc acc={r['plantdoc_acc']:.4f} macro_f1={r['plantdoc_macro_f1']:.4f} retention={retention:.4f}")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
