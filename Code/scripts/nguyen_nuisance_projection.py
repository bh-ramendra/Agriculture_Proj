"""Nuisance-subspace projection on frozen features, Nguyen et al. protocol.

Invariant pairs come from PlantVillage only: each colour image is paired with
a composite of the same leaf (PlantVillage "segmented" mask) pasted on a new
background (blurred clutter from another-crop PlantVillage image, smooth
gradient, or soil-like noise), with random leaf scale / position / rotation and
photometric + JPEG corruption. The top-k directions of the pair feature
differences are projected out before the paper's L2 logistic regression
(GRIT-style, arXiv 2505.24843).

Per seed, pairs come from that seed's training split only. k is selected on
composites of that seed's PlantVillage validation images. PlantDoc is the final
score only and never selects anything.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFilter
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nguyen_protocol_backbones as npb  # noqa: E402

CACHE = npb.CACHE
K_GRID = [0, 4, 8, 16, 32, 64, 128]


def segmented_path(path: str) -> Path:
    p = Path(path)
    parts = list(p.parts)
    parts[len(parts) - 3] = "segmented"
    return Path(*parts[:-1]) / f"{p.stem}_final_masked.jpg"


def _background(rng: np.random.Generator, size: int, donors: list[str]) -> Image.Image:
    kind = rng.integers(3)
    if kind == 0:
        donor = Image.open(donors[rng.integers(len(donors))]).convert("RGB").resize((size, size))
        crop = int(size * rng.uniform(0.3, 0.6))
        x, y = rng.integers(0, size - crop, size=2)
        bg = donor.crop((x, y, x + crop, y + crop)).resize((size, size), Image.BICUBIC)
        return bg.filter(ImageFilter.GaussianBlur(rng.uniform(1.5, 5.0)))
    if kind == 1:
        a, b = rng.uniform(0, 255, size=(2, 3))
        t = np.linspace(0, 1, size)[None, :, None]
        if rng.random() < 0.5:
            t = t.transpose(1, 0, 2)
        arr = a * (1 - t) + b * t + rng.normal(0, 12, (size, size, 3))
        return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.0))
    base = np.array([rng.uniform(60, 140), rng.uniform(50, 120), rng.uniform(20, 80)])
    arr = np.zeros((size, size, 3))
    for scale in (4, 16, 64):
        noise = rng.normal(0, 25, (scale, scale, 3))
        arr += np.asarray(Image.fromarray(np.clip(noise + 128, 0, 255).astype(np.uint8)).resize((size, size), Image.BICUBIC), float) - 128
    return Image.fromarray(np.clip(base + arr, 0, 255).astype(np.uint8))


def composite(path: str, rng: np.random.Generator, donors: list[str]) -> Image.Image:
    seg = Image.open(segmented_path(path)).convert("RGB")
    size = seg.size[0]
    mask = Image.fromarray(((np.asarray(seg, int).sum(2) >= 30) * 255).astype(np.uint8))
    mask = mask.filter(ImageFilter.MinFilter(3)).filter(ImageFilter.GaussianBlur(1.0))
    leaf = Image.open(path).convert("RGB").resize(seg.size)
    angle = rng.uniform(-30, 30)
    scale = rng.uniform(0.55, 1.0)
    side = int(size * scale)
    leaf = leaf.rotate(angle, resample=Image.BILINEAR).resize((side, side), Image.BILINEAR)
    mask = mask.rotate(angle, resample=Image.BILINEAR).resize((side, side), Image.BILINEAR)
    out = _background(rng, size, donors)
    x, y = rng.integers(0, size - side + 1, size=2)
    out.paste(leaf, (int(x), int(y)), mask)
    arr = np.asarray(out, float)
    arr = (arr - arr.mean()) * rng.uniform(0.7, 1.3) + arr.mean() * rng.uniform(0.6, 1.4)
    gray = arr.mean(2, keepdims=True)
    arr = gray + (arr - gray) * rng.uniform(0.7, 1.3)
    out = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    if rng.random() < 0.5:
        out = out.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.5)))
    buf = io.BytesIO()
    out.save(buf, format="JPEG", quality=int(rng.integers(30, 91)))
    return Image.open(io.BytesIO(buf.getvalue())).convert("RGB")


class CompositeDataset(Dataset):
    def __init__(self, records, views: int, transform, crop_of: dict[str, str]):
        self.records = records
        self.views = views
        self.transform = transform
        by_crop: dict[str, list[str]] = {}
        for r in records:
            by_crop.setdefault(crop_of[r["path"]], []).append(r["path"])
        self.donors = {c: [p for o, ps in by_crop.items() if o != c for p in ps] for c in by_crop}
        self.crop_of = crop_of

    def __len__(self):
        return len(self.records) * self.views

    def __getitem__(self, idx):
        rec = self.records[idx // self.views]
        rng = np.random.default_rng(idx)
        img = composite(rec["path"], rng, self.donors[self.crop_of[rec["path"]]])
        return self.transform(img), idx


def _pair_records(pv, n: int):
    have = [r for r in pv if segmented_path(r["path"]).exists()]
    rng = np.random.default_rng(0)
    return [have[i] for i in sorted(rng.choice(len(have), size=min(n, len(have)), replace=False))]


def extract_pairs(size: int, n: int, views: int, batch_size: int, workers: int) -> Path:
    pv, _ = npb._records()
    records = _pair_records(pv, n)
    crop_of = {r["path"]: r["class_name"].split("_")[0] for r in records}
    device = torch.device("cuda")
    model = npb._load_encoder("vitl14").to(device)
    loader = DataLoader(
        CompositeDataset(records, views, npb.paper_preprocess(size), crop_of),
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=True,
    )
    features = []
    with torch.no_grad():
        for images, _ in tqdm(loader, desc=f"composites vitl14@{size}"):
            features.append(model(images.to(device, non_blocking=True)).float().cpu())
    out = CACHE / f"vitl14_{size}_composites.pt"
    torch.save(
        {
            "features": torch.cat(features).view(len(records), views, -1),
            "paths": [r["path"] for r in records],
            "image_size": size,
        },
        out,
    )
    print(f"cached {len(records)}x{views} composites -> {out}")
    return out


def _scores(weight, bias, x, y, class_to_crop):
    pred = (x.double() @ weight + bias).argmax(1).cpu().numpy()
    truth = y.cpu().numpy()
    return {
        "acc": float(accuracy_score(truth, pred)),
        "macro_f1": float(f1_score(truth, pred, average="macro", zero_division=0)),
        "crop_retention": float((class_to_crop[pred] == class_to_crop[truth]).mean()),
    }


def probe(size: int, seeds: list[int], out_dir: Path) -> None:
    names = [c["name"] for c in npb.load_class_map(npb.CLASS_MAP)["classes"]]
    crops = sorted({n.split("_")[0] for n in names})
    class_to_crop = np.array([crops.index(n.split("_")[0]) for n in names])
    pv, pd = npb._records()
    bank = npb._bank("vitl14", size)
    comp = torch.load(CACHE / f"vitl14_{size}_composites.pt", map_location="cpu")
    comp_index = {p: i for i, p in enumerate(comp["paths"])}
    comp_feat = comp["features"]
    label_of = {r["path"]: r["label"] for r in pv}
    device = torch.device("cuda")

    def stack(rows):
        x = torch.tensor(np.stack([bank[r["path"]] for r in rows]), device=device)
        return x, torch.tensor([r["label"] for r in rows], device=device)

    def composites(rows):
        paths = [r["path"] for r in rows if r["path"] in comp_index]
        idx = torch.tensor([comp_index[p] for p in paths])
        clean = torch.tensor(np.stack([bank[p] for p in paths]))
        views = comp_feat[idx]
        y = torch.tensor([label_of[p] for p in paths]).repeat_interleave(views.shape[1])
        return clean, views, y

    x_tg, y_tg = stack(pd)
    summary = {"backbone": "vitl14", "image_size": size, "k_grid": K_GRID, "seeds": {}}
    for seed in seeds:
        train, val, _ = npb._split(seed, pv)
        x_tr, y_tr = stack(train)
        x_va, y_va = stack(val)
        clean_tr, views_tr, y_comp_tr = composites(train)
        _, views_va, y_comp_va = composites(val)
        delta = (views_tr - clean_tr[:, None, :]).reshape(-1, clean_tr.shape[1]).double().to(device)
        basis = torch.linalg.svd(delta, full_matrices=False)[2].T
        x_comp_va = views_va.reshape(-1, views_va.shape[2]).to(device)
        x_comp_tr = views_tr.reshape(-1, views_tr.shape[2]).to(device)
        y_comp_va, y_comp_tr = y_comp_va.to(device), y_comp_tr.to(device)
        row = {"n_pairs_train": int(delta.shape[0]), "n_composites_val": int(len(y_comp_va)), "by_k": {}}
        for augment in (False, True):
            for k in K_GRID:
                u = basis[:, :k]

                def project(x):
                    x = x.double()
                    return x - (x @ u) @ u.T if k else x

                xs = torch.cat([x_tr, x_comp_tr]) if augment else x_tr
                ys = torch.cat([y_tr, y_comp_tr]) if augment else y_tr
                weight, bias = npb.fit_logistic(project(xs), ys, len(names))
                result = {
                    "pv_val": _scores(weight, bias, project(x_va), y_va, class_to_crop),
                    "pv_val_composite": _scores(weight, bias, project(x_comp_va), y_comp_va, class_to_crop),
                    "plantdoc": _scores(weight, bias, project(x_tg), y_tg, class_to_crop),
                }
                tag = f"{'aug_' if augment else ''}k{k}"
                row["by_k"][tag] = result
                print(
                    f"seed {seed} {tag}: pv_val={result['pv_val']['acc']:.4f} "
                    f"pv_val_comp={result['pv_val_composite']['acc']:.4f} "
                    f"plantdoc acc={result['plantdoc']['acc']:.4f} f1={result['plantdoc']['macro_f1']:.4f}",
                    flush=True,
                )
        for prefix in ("", "aug_"):
            tags = [f"{prefix}k{k}" for k in K_GRID]
            best = max(tags, key=lambda t: row["by_k"][t]["pv_val_composite"]["acc"])
            row[f"selected_{prefix or 'plain_'}tag"] = best
        summary["seeds"][str(seed)] = row

    def mean_std(values):
        return float(np.mean(values)), float(np.std(values, ddof=1)) if len(values) > 1 else 0.0

    summary["methods"] = {}
    for method, pick in (
        ("baseline_k0", lambda r: "k0"),
        ("augment_only", lambda r: "aug_k0"),
        ("projection_selected", lambda r: r["selected_plain_tag"]),
        ("augment_projection_selected", lambda r: r["selected_aug_tag"]),
    ):
        stats = {"tags": [pick(summary["seeds"][str(s)]) for s in seeds]}
        for metric in ("acc", "macro_f1", "crop_retention"):
            vals = [summary["seeds"][str(s)]["by_k"][pick(summary["seeds"][str(s)])]["plantdoc"][metric] for s in seeds]
            stats[f"plantdoc_{metric}_mean"], stats[f"plantdoc_{metric}_std"] = mean_std(vals)
        summary["methods"][method] = stats
        print(
            f"MEAN {method} tags={stats['tags']}: plantdoc acc={stats['plantdoc_acc_mean']:.4f}"
            f"±{stats['plantdoc_acc_std']:.4f} f1={stats['plantdoc_macro_f1_mean']:.4f} "
            f"rho={stats['plantdoc_crop_retention_mean']:.4f}"
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"vitl14_{size}_nuisance_projection.json").write_text(json.dumps(summary, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, default=224)
    parser.add_argument("--extract", action="store_true")
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--n-images", type=int, default=8000)
    parser.add_argument("--views", type=int, default=2)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 7, 1337])
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--save-examples", type=int, default=0)
    parser.add_argument("--out-dir", default=str(npb.CODE / "results/nguyen_protocol"))
    args = parser.parse_args()
    if args.save_examples:
        pv, _ = npb._records()
        records = _pair_records(pv, args.n_images)
        crop_of = {r["path"]: r["class_name"].split("_")[0] for r in records}
        ds = CompositeDataset(records, 1, lambda im: im, crop_of)
        out = npb.CODE / "results/nguyen_protocol/composite_examples"
        out.mkdir(parents=True, exist_ok=True)
        step = len(records) // args.save_examples
        for i in range(args.save_examples):
            Image.open(records[i * step]["path"]).convert("RGB").save(out / f"{i}_orig.jpg")
            ds[i * step][0].save(out / f"{i}_comp.jpg")
        print(f"saved {args.save_examples} examples -> {out}")
        return
    if args.extract:
        extract_pairs(args.size, args.n_images, args.views, args.batch_size, args.workers)
    if args.probe:
        probe(args.size, args.seeds, Path(args.out_dir))


if __name__ == "__main__":
    main()
