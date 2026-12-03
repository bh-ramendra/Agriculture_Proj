"""Source-only frozen multi-backbone fusion on the Nguyen et al. protocol.

Trains only on PlantVillage. PlantDoc is the final score and never selects.
Backbones:
  - dinov2_vitl14  (cached Code/results/features/nguyen_protocol/vitl14_224.pt)
  - dinov2_vitb14  (paper reproduction res224_seed42 features)
  - clip_vitl14    (OpenAI CLIP ViT-L/14 JIT, extracted here)
  - clip_vitb16    (OpenAI CLIP ViT-B/16 JIT, extracted here)

Fusion modes (k / weight selected on PlantVillage validation only):
  - single            : one backbone's L2 logistic probe
  - concat            : L2-normalize each bank, concatenate, one probe
  - late_avg          : average logits of independently fit probes
  - late_weighted     : alpha * logits_a + (1-alpha) * logits_b, alpha on a grid
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nguyen_protocol_backbones as npb  # noqa: E402

CACHE = npb.CACHE
CLIP_ROOT = Path("/DATA/ramendra_2511ai39/.cache/clip")
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
ALPHAS = [0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0]


def clip_preprocess(image_size: int = 224):
    return transforms.Compose(
        [
            transforms.Resize(image_size, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(CLIP_MEAN, CLIP_STD),
        ]
    )


class PathDataset(Dataset):
    def __init__(self, records, transform):
        self.records = records
        self.transform = transform

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        rec = self.records[idx]
        return self.transform(Image.open(rec["path"]).convert("RGB")), idx


def extract_clip(name: str, batch_size: int, workers: int) -> Path:
    weights = {"clip_vitl14": "ViT-L-14.pt", "clip_vitb16": "ViT-B-16.pt"}[name]
    pv, pd = npb._records()
    records = pv + pd
    device = torch.device("cuda")
    model = torch.jit.load(str(CLIP_ROOT / weights), map_location=device).eval()
    loader = DataLoader(
        PathDataset(records, clip_preprocess(224)),
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=True,
    )
    features = []
    with torch.no_grad():
        for images, _ in tqdm(loader, desc=f"extract {name}"):
            feat = model.encode_image(images.to(device, non_blocking=True)).float().cpu()
            features.append(feat)
    out = CACHE / f"{name}_224.pt"
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "features": torch.cat(features),
            "labels": torch.tensor([r["label"] for r in records]),
            "paths": [r["path"] for r in records],
            "is_plantdoc": torch.tensor([r["split"] == "plantdoc_test" for r in records]),
            "backbone": name,
            "image_size": 224,
        },
        out,
    )
    print(f"cached {len(records)} images -> {out}")
    return out


def _bank(name: str) -> dict[str, np.ndarray]:
    if name == "dinov2_vitb14":
        return npb._bank("vitb14", 224)
    if name == "dinov2_vitl14":
        return npb._bank("vitl14", 224)
    obj = torch.load(CACHE / f"{name}_224.pt", map_location="cpu")
    return dict(zip(obj["paths"], obj["features"].numpy()))


def _l2(x: torch.Tensor) -> torch.Tensor:
    return x / x.norm(dim=1, keepdim=True).clamp_min(1e-8)


def _stack(bank: dict[str, np.ndarray], rows, device, normalize: bool = False) -> torch.Tensor:
    x = torch.tensor(np.stack([bank[r["path"]] for r in rows]), device=device, dtype=torch.float64)
    return _l2(x) if normalize else x


def _scores(logits: np.ndarray, y: np.ndarray, class_to_crop: np.ndarray) -> dict:
    pred = logits.argmax(1)
    return {
        "acc": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "crop_retention": float((class_to_crop[pred] == class_to_crop[y]).mean()),
    }


def _fit_probe(x_tr, y_tr, x_va, y_va, x_tg, y_tg, n_classes, class_to_crop):
    weight, bias = npb.fit_logistic(x_tr, y_tr, n_classes)
    out = {}
    for split, x, y in (("pv_val", x_va, y_va), ("plantdoc", x_tg, y_tg)):
        logits = (x @ weight + bias).cpu().numpy()
        out[split] = _scores(logits, y.cpu().numpy(), class_to_crop)
        out[f"{split}_logits"] = logits
    return out


def probe(pairs: list[str], seeds: list[int], out_dir: Path) -> None:
    names = [c["name"] for c in npb.load_class_map(npb.CLASS_MAP)["classes"]]
    crops = sorted({n.split("_")[0] for n in names})
    class_to_crop = np.array([crops.index(n.split("_")[0]) for n in names])
    pv, pd = npb._records()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    needed = set()
    for pair in pairs:
        a, b = pair.split("+")
        needed.update([a, b])
    banks = {name: _bank(name) for name in needed}
    y_tg = torch.tensor([r["label"] for r in pd], device=device)
    summary = {"seeds": {}, "methods": {}}

    for seed in seeds:
        train, val, _ = npb._split(seed, pv)
        y_tr = torch.tensor([r["label"] for r in train], device=device)
        y_va = torch.tensor([r["label"] for r in val], device=device)
        singles = {}
        for name in needed:
            x_tr = _stack(banks[name], train, device)
            x_va = _stack(banks[name], val, device)
            x_tg = _stack(banks[name], pd, device)
            singles[name] = _fit_probe(x_tr, y_tr, x_va, y_va, x_tg, y_tg, len(names), class_to_crop)
            print(
                f"seed {seed} single {name}: pv_val={singles[name]['pv_val']['acc']:.4f} "
                f"plantdoc={singles[name]['plantdoc']['acc']:.4f} "
                f"f1={singles[name]['plantdoc']['macro_f1']:.4f}",
                flush=True,
            )
        row = {"singles": {k: {s: v[s] for s in ("pv_val", "plantdoc")} for k, v in singles.items()}}
        for pair in pairs:
            a, b = pair.split("+")
            # concat of L2-normalized features
            x_tr = torch.cat(
                [_stack(banks[a], train, device, True), _stack(banks[b], train, device, True)], dim=1
            )
            x_va = torch.cat(
                [_stack(banks[a], val, device, True), _stack(banks[b], val, device, True)], dim=1
            )
            x_tg = torch.cat(
                [_stack(banks[a], pd, device, True), _stack(banks[b], pd, device, True)], dim=1
            )
            concat = _fit_probe(x_tr, y_tr, x_va, y_va, x_tg, y_tg, len(names), class_to_crop)
            late = {}
            for alpha in ALPHAS:
                logits_va = alpha * singles[a]["pv_val_logits"] + (1 - alpha) * singles[b]["pv_val_logits"]
                logits_tg = alpha * singles[a]["plantdoc_logits"] + (1 - alpha) * singles[b]["plantdoc_logits"]
                late[str(alpha)] = {
                    "pv_val": _scores(logits_va, y_va.cpu().numpy(), class_to_crop),
                    "plantdoc": _scores(logits_tg, y_tg.cpu().numpy(), class_to_crop),
                }
            best_alpha = max(ALPHAS, key=lambda al: late[str(al)]["pv_val"]["acc"])
            avg = late["0.5"]
            row[pair] = {
                "concat": {s: concat[s] for s in ("pv_val", "plantdoc")},
                "late_avg": avg,
                "late_weighted": late[str(best_alpha)],
                "selected_alpha": best_alpha,
                "late_grid": {k: v for k, v in late.items()},
            }
            print(
                f"seed {seed} {pair} concat={concat['plantdoc']['acc']:.4f} "
                f"late_avg={avg['plantdoc']['acc']:.4f} "
                f"late_w(a={best_alpha})={late[str(best_alpha)]['plantdoc']['acc']:.4f} "
                f"(pv_val select {late[str(best_alpha)]['pv_val']['acc']:.4f})",
                flush=True,
            )
        summary["seeds"][str(seed)] = row

    def mean_std(vals):
        return float(np.mean(vals)), float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0

    def plantdoc_metric(seed: int, method: str, metric: str) -> float:
        row = summary["seeds"][str(seed)]
        if method.startswith("single_"):
            return row["singles"][method[len("single_") :]]["plantdoc"][metric]
        for prefix, field in (
            ("concat_", "concat"),
            ("late_avg_", "late_avg"),
            ("late_weighted_", "late_weighted"),
        ):
            if method.startswith(prefix):
                return row[method[len(prefix) :]][field]["plantdoc"][metric]
        raise KeyError(method)

    method_names = [f"single_{name}" for name in sorted(needed)]
    for pair in pairs:
        method_names += [f"concat_{pair}", f"late_avg_{pair}", f"late_weighted_{pair}"]
    for method in method_names:
        stats = {}
        for metric in ("acc", "macro_f1", "crop_retention"):
            vals = [plantdoc_metric(s, method, metric) for s in seeds]
            stats[f"plantdoc_{metric}_mean"], stats[f"plantdoc_{metric}_std"] = mean_std(vals)
        summary["methods"][method] = stats
        print(
            f"MEAN {method}: acc={stats['plantdoc_acc_mean']:.4f}±{stats['plantdoc_acc_std']:.4f} "
            f"f1={stats['plantdoc_macro_f1_mean']:.4f} rho={stats['plantdoc_crop_retention_mean']:.4f}"
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "vitl_fusion_224.json"
    # drop logit arrays if any leaked (they shouldn't)
    path.write_text(json.dumps(summary, indent=2))
    print(f"wrote {path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--extract", choices=["clip_vitl14", "clip_vitb16"], nargs="*")
    parser.add_argument("--probe", action="store_true")
    parser.add_argument(
        "--pairs",
        nargs="+",
        default=["dinov2_vitl14+clip_vitl14", "dinov2_vitl14+dinov2_vitb14", "dinov2_vitl14+clip_vitb16"],
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 7, 1337])
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out-dir", default=str(npb.CODE / "results/nguyen_protocol"))
    args = parser.parse_args()
    if args.extract:
        for name in args.extract:
            extract_clip(name, args.batch_size, args.workers)
    if args.probe:
        probe(args.pairs, args.seeds, Path(args.out_dir))
    if not args.extract and not args.probe:
        raise SystemExit("Pass --extract and/or --probe.")


if __name__ == "__main__":
    main()
