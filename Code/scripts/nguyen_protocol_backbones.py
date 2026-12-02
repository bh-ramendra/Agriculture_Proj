"""Nguyen et al. (SAT 2026) protocol with a larger frozen backbone.

Same 27-class map, same 80/10/10 PlantVillage split code, same 236-image
PlantDoc official test set, same preprocessing (shorter side 1.15x, center
crop, ImageNet normalization) and the same L2 multinomial logistic regression
(C=1.0). The paper tested ViT-S and ViT-B only. PlantDoc is the final score
only and never selects anything.

Image features do not depend on the split seed, so every image is encoded
once and the seed 42 / 7 / 1337 splits are rebuilt from the cached features.

The logistic regression is solved with full-batch L-BFGS on the GPU. It
minimizes the same objective as scikit-learn: sum of cross-entropy plus
||W||^2 / (2C), intercept unpenalized.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader
from tqdm import tqdm

CODE = Path(__file__).resolve().parents[1]
BASE = CODE.parent / "Baseline_implementation" / "Frozen_Foundation_Features_Nguyen_SAT_2026"


def _module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# Both projects ship a top-level `src` package, so load each file directly.
_paper = _module("nguyen_data", BASE / "src/data.py")
ImageDataset = _paper.ImageDataset
index_plantdoc_test = _paper.index_plantdoc_test
index_plantvillage = _paper.index_plantvillage
load_class_map = _paper.load_class_map
paper_preprocess = _paper.paper_preprocess
read_csv = _paper.read_csv
stratified_801010 = _paper.stratified_801010

CACHE = CODE / "results/features/nguyen_protocol"
CLASS_MAP = BASE / "dataset/metadata/joint_27_class_map.json"
PAPER = {("vitb14", 224): (0.483, 0.455), ("vitb14", 518): (0.511, 0.495)}


def _records():
    class_map = load_class_map(CLASS_MAP)
    pv = index_plantvillage(BASE / "dataset/raw/PlantVillage-Dataset/raw/color", class_map)
    pd = index_plantdoc_test(BASE / "dataset/raw/PlantDoc-Dataset", class_map)
    return pv, pd


def _load_encoder(backbone: str):
    if backbone == "vitl14":
        encoder = _module("ours_dinov2_encoder", CODE / "src/dinov2_encoder.py")
        return encoder.load_dinov2(CODE.parent / "Resource/models/dinov2_vitl14_pretrain.pth")
    raise ValueError(f"extraction is only wired for vitl14, got {backbone}")


def extract(backbone: str, size: int, batch_size: int, workers: int) -> Path:
    pv, pd = _records()
    records = pv + pd
    device = torch.device("cuda")
    model = _load_encoder(backbone).to(device)
    loader = DataLoader(
        ImageDataset(records, paper_preprocess(size)),
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=True,
    )
    features = []
    with torch.no_grad():
        for images, _, _ in tqdm(loader, desc=f"extract {backbone}@{size}"):
            features.append(model(images.to(device, non_blocking=True)).float().cpu())
    out = CACHE / f"{backbone}_{size}.pt"
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "features": torch.cat(features),
            "labels": torch.tensor([r["label"] for r in records]),
            "paths": [r["path"] for r in records],
            "is_plantdoc": torch.tensor([r["split"] == "plantdoc_test" for r in records]),
            "backbone": backbone,
            "image_size": size,
        },
        out,
    )
    print(f"cached {len(records)} images -> {out}")
    return out


def _bank(backbone: str, size: int) -> dict[str, np.ndarray]:
    """Map image path -> feature vector."""
    if backbone == "vitb14" and size == 224 and not (CACHE / "vitb14_224.pt").exists():
        bank = {}
        for name in ("pv_train", "pv_val", "pv_test", "plantdoc_test"):
            obj = torch.load(BASE / f"dataset/processed/features/res224_seed42/{name}.pt", map_location="cpu")
            for path, vector in zip(obj["paths"], obj["features"].numpy()):
                bank[path] = vector
        return bank
    obj = torch.load(CACHE / f"{backbone}_{size}.pt", map_location="cpu")
    return dict(zip(obj["paths"], obj["features"].numpy()))


def _split(seed: int, pv):
    train, val, test = stratified_801010(pv, seed)
    if seed == 42:
        expected = [r["path"] for r in read_csv(BASE / "dataset/splits/seed_42/pv_train.csv")]
        if expected != [r["path"] for r in train]:
            raise RuntimeError("rebuilt seed 42 split does not match the reproduction CSV")
    return train, val, test


def fit_logistic(x: torch.Tensor, y: torch.Tensor, num_classes: int, c: float = 1.0, max_iter: int = 3000):
    x = x.double()
    weight = torch.zeros(x.shape[1], num_classes, dtype=torch.float64, device=x.device, requires_grad=True)
    bias = torch.zeros(num_classes, dtype=torch.float64, device=x.device, requires_grad=True)
    optimizer = torch.optim.LBFGS(
        [weight, bias],
        lr=1.0,
        max_iter=max_iter,
        history_size=10,
        tolerance_grad=1e-4,
        tolerance_change=1e-12,
        line_search_fn="strong_wolfe",
    )

    def closure():
        optimizer.zero_grad()
        loss = F.cross_entropy(x @ weight + bias, y, reduction="sum") + weight.pow(2).sum() / (2.0 * c)
        loss.backward()
        return loss

    optimizer.step(closure)
    return weight.detach(), bias.detach()


def probe(backbone: str, size: int, seeds: list[int], out_dir: Path) -> None:
    names = [c["name"] for c in load_class_map(CLASS_MAP)["classes"]]
    crops = sorted({n.split("_")[0] for n in names})
    class_to_crop = np.array([crops.index(n.split("_")[0]) for n in names])
    pv, pd = _records()
    bank = _bank(backbone, size)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def stack(rows):
        x = torch.tensor(np.stack([bank[r["path"]] for r in rows]), device=device)
        y = torch.tensor([r["label"] for r in rows], device=device)
        return x, y

    x_tg, y_tg = stack(pd)
    summary = {"backbone": backbone, "image_size": size, "n_plantdoc": len(pd), "seeds": {}}
    for seed in seeds:
        train, val, _ = _split(seed, pv)
        x_tr, y_tr = stack(train)
        x_va, y_va = stack(val)
        weight, bias = fit_logistic(x_tr, y_tr, len(names))
        row = {}
        for mode in ("linear", "crop_marginal_gate"):
            for split, (x, y) in (("pv_val", (x_va, y_va)), ("plantdoc", (x_tg, y_tg))):
                logits = (x.double() @ weight + bias).cpu().numpy()
                if mode == "crop_marginal_gate":
                    prob = np.exp(logits - logits.max(1, keepdims=True))
                    crop_prob = np.zeros((len(prob), len(crops)))
                    np.add.at(crop_prob.T, class_to_crop, prob.T)
                    allowed = class_to_crop[None, :] == crop_prob.argmax(1)[:, None]
                    logits = np.where(allowed, logits, -1e30)
                pred = logits.argmax(1)
                truth = y.cpu().numpy()
                row[f"{mode}_{split}_acc"] = float(accuracy_score(truth, pred))
                row[f"{mode}_{split}_macro_f1"] = float(f1_score(truth, pred, average="macro", zero_division=0))
                if split == "plantdoc":
                    row[f"{mode}_plantdoc_crop_retention"] = float((class_to_crop[pred] == class_to_crop[truth]).mean())
        summary["seeds"][str(seed)] = row
        print(
            f"{backbone}@{size} seed {seed}: linear plantdoc acc={row['linear_plantdoc_acc']:.4f} "
            f"f1={row['linear_plantdoc_macro_f1']:.4f} rho={row['linear_plantdoc_crop_retention']:.4f} | "
            f"pv_val acc={row['linear_pv_val_acc']:.4f}"
        )
    for key in ("linear_plantdoc_acc", "linear_plantdoc_macro_f1", "linear_plantdoc_crop_retention"):
        values = [summary["seeds"][str(s)][key] for s in seeds]
        summary[f"mean_{key}"] = float(np.mean(values))
        summary[f"std_{key}"] = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
    if (backbone, size) in PAPER:
        summary["paper_reported_acc_macro_f1"] = PAPER[(backbone, size)]
    print(
        f"{backbone}@{size} MEAN over seeds {seeds}: acc={summary['mean_linear_plantdoc_acc']:.4f}"
        f"±{summary['std_linear_plantdoc_acc']:.4f} macro_f1={summary['mean_linear_plantdoc_macro_f1']:.4f}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{backbone}_{size}.json").write_text(json.dumps(summary, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone", default="vitl14", choices=["vitl14", "vitb14"])
    parser.add_argument("--size", type=int, default=224)
    parser.add_argument("--extract", action="store_true")
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 7, 1337])
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out-dir", default=str(CODE / "results/nguyen_protocol"))
    args = parser.parse_args()
    if args.extract:
        extract(args.backbone, args.size, args.batch_size, args.workers)
    if args.probe:
        probe(args.backbone, args.size, args.seeds, Path(args.out_dir))
    if not args.extract and not args.probe:
        raise SystemExit("Pass --extract and/or --probe.")


if __name__ == "__main__":
    main()
