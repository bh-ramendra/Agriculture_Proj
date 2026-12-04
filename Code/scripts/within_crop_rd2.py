"""Retention–Discrimination Decoupled probe (RD2) for within-crop errors.

Motivation (Nguyen SAT 2026): full-label accuracy ≈ crop retention × within-crop
discrimination. Frozen DINOv2 already retains crops well; remaining errors are
mostly within-crop (esp. tomato). HiLeaD / AdapterMoE / our crop-gate+experts
already cover plain crop→disease routing — RD2 is different:

  1) Crop head on *raw* frozen features (keeps retention).
  2) Disease heads on features with the *crop-mean subspace removed*, optionally
     concatenated with a healthy-class residual (x − μ_healthy|crop).
  3) Soft / hard hierarchical combination; optional blend with the flat linear
     probe. All selection on PlantVillage val only (source-only).

Runs on:
  - Nguyen paper protocol caches (default: ViT-L/14 @ 518)
  - Our protocol feature cache (28-class / 2578 PlantDoc)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nguyen_protocol_backbones as npb  # noqa: E402

CODE = Path(__file__).resolve().parents[1]
ALPHAS = [0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0]


def _crop_names_from_class_names(names: list[str]) -> tuple[list[str], np.ndarray]:
    crops = sorted({n.split("_")[0] for n in names})
    class_to_crop = np.array([crops.index(n.split("_")[0]) for n in names], dtype=np.int64)
    return crops, class_to_crop


def _healthy_class_id(names: list[str], crop: str) -> int | None:
    for i, name in enumerate(names):
        if name.split("_")[0] != crop:
            continue
        rest = name[len(crop) + 1 :].lower() if name.startswith(crop + "_") else name.lower()
        if rest in {"healthy", "leaf"} or name.lower().endswith("_healthy") or name.lower().endswith("healthy"):
            # PlantDoc "Tomato leaf" maps to Tomato_healthy; our map uses tomato_healthy
            if "healthy" in name.lower() or name.lower().endswith("_leaf") and "spot" not in name.lower():
                if "healthy" in name.lower():
                    return i
    for i, name in enumerate(names):
        if name.split("_")[0] == crop and "healthy" in name.lower():
            return i
    return None


def _scores(pred: np.ndarray, y: np.ndarray, class_to_crop: np.ndarray) -> dict:
    retained = class_to_crop[pred] == class_to_crop[y]
    retention = float(retained.mean())
    # Within-crop discrimination among taxonomically retained predictions
    if retained.any():
        wc = float((pred[retained] == y[retained]).mean())
    else:
        wc = 0.0
    return {
        "acc": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "crop_retention": retention,
        "within_crop_acc_given_retention": wc,
        # Nguyen-style product check
        "retention_x_within": float(retention * wc),
    }


def _crop_orthogonalize(x_tr: torch.Tensor, crop_tr: torch.Tensor, n_crops: int):
    """Return a projector that removes the linear crop-mean subspace."""
    means = []
    for c in range(n_crops):
        sel = crop_tr == c
        if sel.any():
            means.append(x_tr[sel].mean(0))
        else:
            means.append(torch.zeros(x_tr.shape[1], dtype=x_tr.dtype, device=x_tr.device))
    M = torch.stack(means, 0)
    M = M - M.mean(0, keepdim=True)
    # economy SVD; keep numerically nonzero directions
    try:
        _, S, Vh = torch.linalg.svd(M, full_matrices=False)
    except RuntimeError:
        # float64 SVD can fail on some builds; fall back to float32
        _, S, Vh = torch.linalg.svd(M.float(), full_matrices=False)
        Vh = Vh.to(dtype=x_tr.dtype)
        S = S.to(dtype=x_tr.dtype)
    rank = int((S > 1e-5 * S.max().clamp_min(1e-12)).sum().item())
    rank = max(rank, 1)
    basis = Vh[:rank].T.contiguous()  # D x r

    def project(x: torch.Tensor) -> torch.Tensor:
        return x - (x @ basis) @ basis.T

    return project, rank


def _fit_crop_head(x_tr, crop_tr, x_va, crop_va, n_crops: int):
    w, b = npb.fit_logistic(x_tr, crop_tr, n_crops)
    with torch.no_grad():
        va_acc = float(((x_va @ w + b).argmax(1) == crop_va).float().mean().cpu())
    return w, b, va_acc


def _members(class_to_crop: np.ndarray, crop_id: int) -> np.ndarray:
    return np.where(class_to_crop == crop_id)[0]


def _fit_within_crop_experts(x_tr, y_tr, crop_tr, class_to_crop, n_crops: int):
    """Per-crop logistic on provided features; returns list of (W,b,member_ids)."""
    experts = []
    for c in range(n_crops):
        members = _members(class_to_crop, c)
        if len(members) == 0:
            experts.append(None)
            continue
        if len(members) == 1:
            # single-class crop: constant
            experts.append(("singleton", members))
            continue
        local_map = {int(g): i for i, g in enumerate(members)}
        sel = crop_tr == c
        if int(sel.sum()) < 2:
            experts.append(None)
            continue
        y_local = torch.tensor([local_map[int(v)] for v in y_tr[sel].cpu().tolist()], device=x_tr.device)
        w, b = npb.fit_logistic(x_tr[sel], y_local, len(members))
        experts.append((w, b, members))
    return experts


def _expert_logits(experts, x, n_classes: int, class_to_crop: np.ndarray) -> torch.Tensor:
    logits = x.new_full((x.shape[0], n_classes), -1e9)
    for item in experts:
        if item is None:
            continue
        if item[0] == "singleton":
            members = item[1]
            logits[:, int(members[0])] = 0.0
            continue
        w, b, members = item
        local = x @ w + b
        for j, g in enumerate(members):
            logits[:, int(g)] = local[:, j]
    return logits


def _hard_hier_pred(crop_logits, disease_logits, class_to_crop: np.ndarray) -> np.ndarray:
    crop_id = crop_logits.argmax(1).cpu().numpy()
    allowed = class_to_crop[None, :] == crop_id[:, None]
    masked = disease_logits.cpu().numpy()
    masked = np.where(allowed, masked, -1e30)
    return masked.argmax(1)


def _soft_hier_logits(crop_logits, disease_logits, class_to_crop: np.ndarray, n_crops: int) -> torch.Tensor:
    """log p(crop) + log-softmax within crop disease."""
    crop_lp = F.log_softmax(crop_logits, dim=1)  # N x Crops
    out = disease_logits.new_full(disease_logits.shape, -1e9)
    for c in range(n_crops):
        members = _members(class_to_crop, c)
        if len(members) == 0:
            continue
        local = disease_logits[:, members]
        local_lp = F.log_softmax(local, dim=1)
        out[:, members] = local_lp + crop_lp[:, c : c + 1]
    return out


def _build_healthy_means(x_tr, y_tr, names, crops):
    means = {}
    for crop in crops:
        hid = _healthy_class_id(names, crop)
        if hid is None:
            means[crop] = None
            continue
        sel = y_tr == hid
        if sel.any():
            means[crop] = x_tr[sel].mean(0)
        else:
            means[crop] = None
    return means


def _augment_healthy_residual(x, crop_ids, crops, healthy_means):
    parts = []
    for i in range(x.shape[0]):
        crop = crops[int(crop_ids[i])]
        mu = healthy_means.get(crop)
        if mu is None:
            parts.append(torch.zeros_like(x[i]))
        else:
            parts.append(x[i] - mu)
    residual = torch.stack(parts, 0)
    return torch.cat([x, residual], dim=1)


def _load_nguyen(backbone: str, size: int, seed: int, device):
    names = [c["name"] for c in npb.load_class_map(npb.CLASS_MAP)["classes"]]
    crops, class_to_crop = _crop_names_from_class_names(names)
    pv, pd = npb._records()
    bank = npb._bank(backbone, size)
    train, val, _ = npb._split(seed, pv)

    def stack(rows):
        x = torch.tensor(np.stack([bank[r["path"]] for r in rows]), device=device, dtype=torch.float64)
        y = torch.tensor([r["label"] for r in rows], device=device)
        return x, y

    x_tr, y_tr = stack(train)
    x_va, y_va = stack(val)
    x_tg, y_tg = stack(pd)
    return names, crops, class_to_crop, x_tr, y_tr, x_va, y_va, x_tg, y_tg


def _load_ours(feature_cache: Path, class_map_path: Path, device):
    class_map = json.loads(Path(class_map_path).read_text())
    ordered = sorted(class_map["classes"], key=lambda e: int(e["id"]))
    names = [c["name"] for c in ordered]
    # our map stores crop field
    crops = sorted({c["crop"] for c in ordered})
    class_to_crop = np.array([crops.index(c["crop"]) for c in ordered], dtype=np.int64)
    obj = torch.load(feature_cache, map_location="cpu")
    x_tr = obj["train_x"].to(device=device, dtype=torch.float64)
    y_tr = obj["train_y"].to(device=device)
    x_va = obj["val_x"].to(device=device, dtype=torch.float64)
    y_va = obj["val_y"].to(device=device)
    x_tg = obj["target_x"].to(device=device, dtype=torch.float64)
    y_tg = obj["target_y"].to(device=device)
    return names, crops, class_to_crop, x_tr, y_tr, x_va, y_va, x_tg, y_tg


def run_seed(names, crops, class_to_crop, x_tr, y_tr, x_va, y_va, x_tg, y_tg):
    n_classes = len(names)
    n_crops = len(crops)
    crop_tr = torch.tensor(class_to_crop[y_tr.cpu().numpy()], device=x_tr.device)
    crop_va = torch.tensor(class_to_crop[y_va.cpu().numpy()], device=x_tr.device)
    crop_tg = torch.tensor(class_to_crop[y_tg.cpu().numpy()], device=x_tr.device)

    # --- flat linear baseline ---
    flat_w, flat_b = npb.fit_logistic(x_tr, y_tr, n_classes)
    flat = {
        "tr": x_tr @ flat_w + flat_b,
        "va": x_va @ flat_w + flat_b,
        "tg": x_tg @ flat_w + flat_b,
    }

    # --- crop head ---
    crop_w, crop_b, crop_va_acc = _fit_crop_head(x_tr, crop_tr, x_va, crop_va, n_crops)
    crop_logits = {
        "va": x_va @ crop_w + crop_b,
        "tg": x_tg @ crop_w + crop_b,
    }

    # --- crop-orthogonal disease features ---
    project, rank = _crop_orthogonalize(x_tr, crop_tr, n_crops)
    x_tr_o, x_va_o, x_tg_o = project(x_tr), project(x_va), project(x_tg)

    # experts on raw vs orthogonal features
    experts_raw = _fit_within_crop_experts(x_tr, y_tr, crop_tr, class_to_crop, n_crops)
    experts_orth = _fit_within_crop_experts(x_tr_o, y_tr, crop_tr, class_to_crop, n_crops)

    # healthy residual on orth features (use GT crop at train; predicted crop at val/test)
    healthy_means = _build_healthy_means(x_tr, y_tr, names, crops)

    def hr_feats(x_raw, x_orth, crop_ids_np):
        return _augment_healthy_residual(x_orth, crop_ids_np, crops, healthy_means)

    # train HR experts with GT crop
    x_tr_hr = hr_feats(x_tr, x_tr_o, crop_tr.cpu().numpy())
    experts_hr = _fit_within_crop_experts(x_tr_hr, y_tr, crop_tr, class_to_crop, n_crops)

    def disease_from_experts(experts, x):
        return _expert_logits(experts, x, n_classes, class_to_crop)

    variants = {}

    # flat
    for split, logits, y in (("pv_val", flat["va"], y_va), ("plantdoc", flat["tg"], y_tg)):
        pred = logits.argmax(1).cpu().numpy()
        variants.setdefault("flat_linear", {})[split] = _scores(pred, y.cpu().numpy(), class_to_crop)

    # hard gate on flat (HiLeaD-style control)
    for split, dlogits, clogits, y in (
        ("pv_val", flat["va"], crop_logits["va"], y_va),
        ("plantdoc", flat["tg"], crop_logits["tg"], y_tg),
    ):
        pred = _hard_hier_pred(clogits, dlogits, class_to_crop)
        variants.setdefault("hard_gate_flat", {})[split] = _scores(pred, y.cpu().numpy(), class_to_crop)

    # hard / soft hierarchical on orth experts
    for split, x_o, clogits, y in (
        ("pv_val", x_va_o, crop_logits["va"], y_va),
        ("plantdoc", x_tg_o, crop_logits["tg"], y_tg),
    ):
        d_orth = disease_from_experts(experts_orth, x_o)
        pred_h = _hard_hier_pred(clogits, d_orth, class_to_crop)
        variants.setdefault("hard_hier_orth", {})[split] = _scores(pred_h, y.cpu().numpy(), class_to_crop)
        soft = _soft_hier_logits(clogits, d_orth, class_to_crop, n_crops)
        variants.setdefault("soft_hier_orth", {})[split] = _scores(
            soft.argmax(1).cpu().numpy(), y.cpu().numpy(), class_to_crop
        )

    # classic per-crop experts on raw features (HiLeaD-like control)
    for split, x, clogits, y in (
        ("pv_val", x_va, crop_logits["va"], y_va),
        ("plantdoc", x_tg, crop_logits["tg"], y_tg),
    ):
        d_raw = disease_from_experts(experts_raw, x)
        pred = _hard_hier_pred(clogits, d_raw, class_to_crop)
        variants.setdefault("hard_hier_raw_experts", {})[split] = _scores(pred, y.cpu().numpy(), class_to_crop)
        soft = _soft_hier_logits(clogits, d_raw, class_to_crop, n_crops)
        variants.setdefault("soft_hier_raw_experts", {})[split] = _scores(
            soft.argmax(1).cpu().numpy(), y.cpu().numpy(), class_to_crop
        )

    # healthy-residual experts with predicted crop for residual
    for split, x_raw, x_o, clogits, y in (
        ("pv_val", x_va, x_va_o, crop_logits["va"], y_va),
        ("plantdoc", x_tg, x_tg_o, crop_logits["tg"], y_tg),
    ):
        crop_ids = clogits.argmax(1).cpu().numpy()
        x_hr = hr_feats(x_raw, x_o, crop_ids)
        d_hr = disease_from_experts(experts_hr, x_hr)
        pred = _hard_hier_pred(clogits, d_hr, class_to_crop)
        variants.setdefault("hard_hier_orth_healthy_res", {})[split] = _scores(
            pred, y.cpu().numpy(), class_to_crop
        )
        soft = _soft_hier_logits(clogits, d_hr, class_to_crop, n_crops)
        variants.setdefault("soft_hier_orth_healthy_res", {})[split] = _scores(
            soft.argmax(1).cpu().numpy(), y.cpu().numpy(), class_to_crop
        )

    # Blend flat + soft_hier_orth, select alpha on PV val accuracy
    d_orth_va = disease_from_experts(experts_orth, x_va_o)
    d_orth_tg = disease_from_experts(experts_orth, x_tg_o)
    soft_va = _soft_hier_logits(crop_logits["va"], d_orth_va, class_to_crop, n_crops)
    soft_tg = _soft_hier_logits(crop_logits["tg"], d_orth_tg, class_to_crop, n_crops)
    best_alpha, best_va = None, -1.0
    blend_grid = {}
    y_va_np, y_tg_np = y_va.cpu().numpy(), y_tg.cpu().numpy()
    for a in ALPHAS:
        va_logits = a * flat["va"] + (1.0 - a) * soft_va
        tg_logits = a * flat["tg"] + (1.0 - a) * soft_tg
        va_s = _scores(va_logits.argmax(1).cpu().numpy(), y_va_np, class_to_crop)
        tg_s = _scores(tg_logits.argmax(1).cpu().numpy(), y_tg_np, class_to_crop)
        blend_grid[str(a)] = {"pv_val": va_s, "plantdoc": tg_s}
        if va_s["acc"] > best_va:
            best_va, best_alpha = va_s["acc"], a
    variants["blend_flat_soft_orth"] = {
        "selected_alpha": best_alpha,
        "pv_val": blend_grid[str(best_alpha)]["pv_val"],
        "plantdoc": blend_grid[str(best_alpha)]["plantdoc"],
        "grid": blend_grid,
    }

    # Same blend with healthy residual soft hierarchy
    crop_ids_va = crop_logits["va"].argmax(1).cpu().numpy()
    crop_ids_tg = crop_logits["tg"].argmax(1).cpu().numpy()
    soft_hr_va = _soft_hier_logits(
        crop_logits["va"], disease_from_experts(experts_hr, hr_feats(x_va, x_va_o, crop_ids_va)), class_to_crop, n_crops
    )
    soft_hr_tg = _soft_hier_logits(
        crop_logits["tg"], disease_from_experts(experts_hr, hr_feats(x_tg, x_tg_o, crop_ids_tg)), class_to_crop, n_crops
    )
    best_alpha_hr, best_va_hr = None, -1.0
    blend_hr_grid = {}
    for a in ALPHAS:
        va_logits = a * flat["va"] + (1.0 - a) * soft_hr_va
        tg_logits = a * flat["tg"] + (1.0 - a) * soft_hr_tg
        va_s = _scores(va_logits.argmax(1).cpu().numpy(), y_va_np, class_to_crop)
        tg_s = _scores(tg_logits.argmax(1).cpu().numpy(), y_tg_np, class_to_crop)
        blend_hr_grid[str(a)] = {"pv_val": va_s, "plantdoc": tg_s}
        if va_s["acc"] > best_va_hr:
            best_va_hr, best_alpha_hr = va_s["acc"], a
    variants["blend_flat_soft_orth_hr"] = {
        "selected_alpha": best_alpha_hr,
        "pv_val": blend_hr_grid[str(best_alpha_hr)]["pv_val"],
        "plantdoc": blend_hr_grid[str(best_alpha_hr)]["plantdoc"],
        "grid": blend_hr_grid,
    }

    # Select best method by PV val accuracy (source-only)
    selectable = [
        "flat_linear",
        "hard_gate_flat",
        "hard_hier_raw_experts",
        "soft_hier_raw_experts",
        "hard_hier_orth",
        "soft_hier_orth",
        "hard_hier_orth_healthy_res",
        "soft_hier_orth_healthy_res",
        "blend_flat_soft_orth",
        "blend_flat_soft_orth_hr",
    ]
    best_name, best_val_acc = None, -1.0
    for name in selectable:
        va_acc = variants[name]["pv_val"]["acc"]
        if va_acc > best_val_acc:
            best_val_acc, best_name = va_acc, name

    meta = {
        "crop_subspace_rank": rank,
        "crop_head_pv_val_acc": crop_va_acc,
        "selected_by_pv_val": best_name,
        "selected_pv_val": variants[best_name]["pv_val"],
        "selected_plantdoc": variants[best_name]["plantdoc"],
        "healthy_classes": {crop: _healthy_class_id(names, crop) for crop in crops},
    }
    return variants, meta


def _summarize(seed_rows: dict, method: str) -> dict:
    accs = [seed_rows[s]["variants"][method]["plantdoc"]["acc"] for s in seed_rows]
    f1s = [seed_rows[s]["variants"][method]["plantdoc"]["macro_f1"] for s in seed_rows]
    rets = [seed_rows[s]["variants"][method]["plantdoc"]["crop_retention"] for s in seed_rows]
    wcs = [seed_rows[s]["variants"][method]["plantdoc"]["within_crop_acc_given_retention"] for s in seed_rows]
    return {
        "mean_acc": float(np.mean(accs)),
        "std_acc": float(np.std(accs, ddof=1)) if len(accs) > 1 else 0.0,
        "mean_macro_f1": float(np.mean(f1s)),
        "std_macro_f1": float(np.std(f1s, ddof=1)) if len(f1s) > 1 else 0.0,
        "mean_retention": float(np.mean(rets)),
        "mean_within_crop_acc_given_retention": float(np.mean(wcs)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", choices=["nguyen", "ours"], default="nguyen")
    parser.add_argument("--backbone", default="vitl14")
    parser.add_argument("--size", type=int, default=518)
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument(
        "--ours-features",
        default=str(CODE / "results/features/dinov2_vitl14_224.pt"),
    )
    parser.add_argument(
        "--ours-class-map",
        default=str(CODE / "data/class_maps/plantvillage_plantdoc.json"),
    )
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.protocol == "nguyen":
        seeds = args.seeds or [42, 7, 1337]
        out = Path(args.out or CODE / f"results/nguyen_protocol/within_crop_rd2_{args.backbone}_{args.size}.json")
    else:
        seeds = args.seeds or [42]  # our feature cache is a single fixed split
        out = Path(args.out or CODE / "results/within_crop_rd2_ours_vitl14_224.json")

    seed_rows = {}
    for seed in seeds:
        print(f"\n=== protocol={args.protocol} seed={seed} device={device} ===")
        if args.protocol == "nguyen":
            packed = _load_nguyen(args.backbone, args.size, seed, device)
        else:
            packed = _load_ours(Path(args.ours_features), Path(args.ours_class_map), device)
        names, crops, class_to_crop, x_tr, y_tr, x_va, y_va, x_tg, y_tg = packed
        variants, meta = run_seed(names, crops, class_to_crop, x_tr, y_tr, x_va, y_va, x_tg, y_tg)
        seed_rows[str(seed)] = {"variants": variants, "meta": meta}
        sel = meta["selected_by_pv_val"]
        pd = meta["selected_plantdoc"]
        print(
            f"selected={sel} | plantdoc acc={pd['acc']:.4f} f1={pd['macro_f1']:.4f} "
            f"ret={pd['crop_retention']:.4f} wc|ret={pd['within_crop_acc_given_retention']:.4f}"
        )
        for name in (
            "flat_linear",
            "hard_gate_flat",
            "soft_hier_orth",
            "soft_hier_orth_healthy_res",
            "blend_flat_soft_orth",
            "blend_flat_soft_orth_hr",
        ):
            r = variants[name]["plantdoc"]
            print(
                f"  {name:28s} acc={r['acc']:.4f} f1={r['macro_f1']:.4f} "
                f"ret={r['crop_retention']:.4f} wc={r['within_crop_acc_given_retention']:.4f}"
            )

    # Aggregate means for each method over seeds
    methods = list(next(iter(seed_rows.values()))["variants"].keys())
    summary = {
        "protocol": args.protocol,
        "backbone": args.backbone if args.protocol == "nguyen" else "vitl14",
        "image_size": args.size if args.protocol == "nguyen" else 224,
        "seeds": seeds,
        "device": str(device),
        "per_seed": seed_rows,
        "means": {m: _summarize(seed_rows, m) for m in methods},
    }
    # Source-only selected method: majority / mean of per-seed selected plantdoc
    selected_accs = [seed_rows[str(s)]["meta"]["selected_plantdoc"]["acc"] for s in seeds]
    selected_names = [seed_rows[str(s)]["meta"]["selected_by_pv_val"] for s in seeds]
    summary["source_selected"] = {
        "methods_per_seed": selected_names,
        "mean_plantdoc_acc": float(np.mean(selected_accs)),
        "std_plantdoc_acc": float(np.std(selected_accs, ddof=1)) if len(selected_accs) > 1 else 0.0,
        "mean_plantdoc_macro_f1": float(
            np.mean([seed_rows[str(s)]["meta"]["selected_plantdoc"]["macro_f1"] for s in seeds])
        ),
    }

    out.parent.mkdir(parents=True, exist_ok=True)
    # Drop bulky grids from disk? keep them — useful. Write JSON.
    out.write_text(json.dumps(summary, indent=2))
    print(f"\nWrote {out}")
    print("MEAN plantdoc by method:")
    for m, stats in sorted(summary["means"].items(), key=lambda kv: -kv[1]["mean_acc"]):
        print(
            f"  {m:28s} acc={stats['mean_acc']:.4f}±{stats['std_acc']:.4f} "
            f"f1={stats['mean_macro_f1']:.4f} ret={stats['mean_retention']:.4f} "
            f"wc={stats['mean_within_crop_acc_given_retention']:.4f}"
        )
    print(
        "source-selected mean "
        f"acc={summary['source_selected']['mean_plantdoc_acc']:.4f}±"
        f"{summary['source_selected']['std_plantdoc_acc']:.4f}"
    )


if __name__ == "__main__":
    main()
