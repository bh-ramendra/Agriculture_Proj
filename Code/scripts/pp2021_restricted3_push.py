"""Push PP2021 restricted-3 Acc above Nguyen DINOv2 61.9%.

Source-only. PP2021 never selects anything.

Phases (all run by default):
  1) Apple-only 3-way specialist on existing ViT-L/14 @518 features
     (raw / class-balanced / C-sweep selected on PV apple val).
  2) Frozen EfficientNet-B0 disease branch @224 + DINO⊕CNN concat 3-way.
  3) Diagnostic: paper DINOv2 ViT-B/14 @518 flat + apple3 specialist
     (reuses baseline PV/PlantDoc caches; extracts PP2021 vitb if missing).

Dual reporting:
  - full-27: 27-way flat / hard-gate (retention story unchanged)
  - restricted-3: argmax over apple logits (specialist or 27-way slice)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from torch.utils.data import DataLoader
from tqdm import tqdm
from torchvision import models

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nguyen_protocol_backbones as npb  # noqa: E402
import tomato_within_crop as twc  # noqa: E402
import within_crop_rd2 as rd2  # noqa: E402

CODE = Path(__file__).resolve().parents[1]
ROOT = CODE.parent
BASE = ROOT / "Baseline_implementation" / "Frozen_Foundation_Features_Nguyen_SAT_2026"
DATA = ROOT / "Resource/datasets/pp2021"
CACHE = CODE / "results/features/nguyen_protocol"
OUT_DIR = CODE / "results/nguyen_protocol"
PAPER_RESTR3 = 0.619
SEEDS = [42, 7, 1337]
PP_TO_NAME = {"healthy": "Apple_healthy", "scab": "Apple_scab", "rust": "Apple_rust"}
C_GRID = [0.1, 0.5, 1.0, 2.0, 5.0, 10.0]


def class_maps():
    names = [c["name"] for c in npb.load_class_map(npb.CLASS_MAP)["classes"]]
    name_to_id = {n: i for i, n in enumerate(names)}
    crops, class_to_crop = rd2._crop_names_from_class_names(names)
    apple_crop = crops.index("Apple")
    apple_ids = np.array([name_to_id[PP_TO_NAME[k]] for k in ("healthy", "scab", "rust")])
    return names, name_to_id, crops, class_to_crop, apple_crop, apple_ids


def load_pp_index():
    path = DATA / "pp2021_apple3_index.json"
    if not path.exists():
        raise FileNotFoundError(f"missing {path}; run pp2021_prepare_and_eval.py first")
    return json.loads(path.read_text())


def stack_bank(bank, rows, device):
    x = torch.tensor(np.stack([bank[r["path"]] for r in rows]), device=device, dtype=torch.float64)
    y = torch.tensor([r["label"] for r in rows], device=device)
    return x, y


def l2_np(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.clip(n, 1e-12, None)


def soft_crop_gate(logits: np.ndarray, class_to_crop: np.ndarray) -> np.ndarray:
    """Hard crop gate: keep only classes in argmax crop."""
    prob = np.exp(logits - logits.max(1, keepdims=True))
    crops = int(class_to_crop.max()) + 1
    crop_prob = np.zeros((len(prob), crops), dtype=np.float64)
    np.add.at(crop_prob.T, class_to_crop, prob.T)
    allowed = class_to_crop[None, :] == crop_prob.argmax(1)[:, None]
    out = np.where(allowed, logits, -1e30)
    return out


def metrics_full_restr(pred_full, pred_restr, y, class_to_crop, apple_crop, apple_ids):
    retained = class_to_crop[pred_full] == apple_crop
    rho = float(retained.mean())
    within = float((pred_restr[retained] == y[retained]).mean()) if retained.any() else 0.0
    return {
        "full27_acc": float(accuracy_score(y, pred_full)),
        "full27_macro_f1": float(f1_score(y, pred_full, average="macro", zero_division=0)),
        "restricted3_acc": float(accuracy_score(y, pred_restr)),
        "apple_retention": rho,
        "within_apple_acc_given_retention": within,
        "n": int(len(y)),
    }


def apple_mask(y, apple_ids):
    return torch.isin(y, torch.tensor(apple_ids, device=y.device))


def remap_local(y, apple_ids):
    # global label -> {0,1,2}
    table = {int(g): i for i, g in enumerate(apple_ids.tolist())}
    return torch.tensor([table[int(v)] for v in y.tolist()], device=y.device)


def fit_apple3(x_tr, y_tr_local, balanced: bool, c: float):
    sw = twc._inv_freq_weights(y_tr_local, 3) if balanced else None
    return twc.fit_logistic_weighted(x_tr, y_tr_local, 3, sample_weight=sw, c=c)


def score_apple3(x, w, b, apple_ids):
    logits3 = (x.double() @ w + b).cpu().numpy()
    pred_local = logits3.argmax(1)
    pred_global = apple_ids[pred_local]
    return logits3, pred_global


def select_c_on_pv(x_tr, y_tr_local, x_va, y_va_local, balanced: bool):
    best_c, best_acc = 1.0, -1.0
    for c in C_GRID:
        w, b = fit_apple3(x_tr, y_tr_local, balanced=balanced, c=c)
        pred = (x_va.double() @ w + b).argmax(1).cpu().numpy()
        acc = float(accuracy_score(y_va_local.cpu().numpy(), pred))
        if acc > best_acc:
            best_acc, best_c = acc, c
    w, b = fit_apple3(x_tr, y_tr_local, balanced=balanced, c=best_c)
    return w, b, best_c, best_acc


# ---------------------------------------------------------------------------
# EfficientNet-B0 extract
# ---------------------------------------------------------------------------
class EffNetEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        try:
            weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1
            net = models.efficientnet_b0(weights=weights)
        except Exception:
            net = models.efficientnet_b0(pretrained=True)
        self.features = net.features
        self.pool = net.avgpool
        self.out_dim = 1280

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x).flatten(1)
        return x


def extract_effnet(records, out_path: Path, size: int, batch_size: int, workers: int):
    if out_path.exists():
        print(f"effnet cache exists: {out_path}", flush=True)
        return out_path
    device = torch.device("cuda")
    model = EffNetEncoder().to(device).eval()
    for p in model.parameters():
        p.requires_grad = False
    rows = [{"path": r["path"], "label": int(r["label"]), "split": r.get("split", "x")} for r in records]
    loader = DataLoader(
        npb.ImageDataset(rows, npb.paper_preprocess(size)),
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=True,
    )
    feats = []
    with torch.no_grad():
        for images, _, _ in tqdm(loader, desc=f"effnet@{size}"):
            feats.append(model(images.to(device, non_blocking=True)).float().cpu())
    torch.save(
        {
            "features": torch.cat(feats),
            "labels": torch.tensor([r["label"] for r in records]),
            "paths": [r["path"] for r in records],
            "backbone": "efficientnet_b0",
            "image_size": size,
        },
        out_path,
    )
    print(f"cached {out_path} shape={torch.cat(feats).shape}", flush=True)
    return out_path


def ensure_effnet_caches(size: int, batch_size: int, workers: int):
    pv, _ = npb._records()
    pp = load_pp_index()["records"]
    pv_out = CACHE / f"pv_plantdoc_effnet_b0_{size}.pt"
    # combine PV + PlantDoc paths already in vitl bank order? simpler: extract PV+PD from _records
    pd = npb._records()[1]
    all_rec = pv + pd
    extract_effnet(all_rec, pv_out, size, batch_size, workers)
    pp_out = CACHE / f"pp2021_apple3_effnet_b0_{size}.pt"
    extract_effnet(pp, pp_out, size, batch_size, workers)
    return pv_out, pp_out


# ---------------------------------------------------------------------------
# ViT-B PP2021 extract (diagnostic)
# ---------------------------------------------------------------------------
def load_vitb():
    mod = npb._module("dinov2_vitb14", BASE / "src/dinov2_vitb14.py")
    weights = BASE / "dataset/processed/models/dinov2_vitb14_pretrain.pth"
    return mod.load_dinov2_vitb14(weights)


def ensure_pp_vitb(size: int, batch_size: int, workers: int) -> Path:
    out = CACHE / f"pp2021_apple3_vitb14_{size}.pt"
    if out.exists():
        print(f"vitb pp cache exists: {out}", flush=True)
        return out
    records = load_pp_index()["records"]
    rows = [{"path": r["path"], "label": r["label"], "split": "pp2021"} for r in records]
    device = torch.device("cuda")
    model = load_vitb().to(device)
    loader = DataLoader(
        npb.ImageDataset(rows, npb.paper_preprocess(size)),
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=True,
    )
    feats = []
    with torch.no_grad():
        for images, _, _ in tqdm(loader, desc=f"extract pp vitb@{size}"):
            feats.append(model(images.to(device, non_blocking=True)).float().cpu())
    torch.save(
        {
            "features": torch.cat(feats),
            "labels": torch.tensor([r["label"] for r in records]),
            "paths": [r["path"] for r in records],
            "backbone": "vitb14",
            "image_size": size,
            "n": len(records),
        },
        out,
    )
    print(f"cached {out}", flush=True)
    return out


def vitb_pv_bank(size: int = 518) -> dict[str, np.ndarray]:
    """Paper reproduction caches (seed42 extract; features seed-independent)."""
    bank = {}
    feat_dir = BASE / f"dataset/processed/features/res{size}_seed42"
    for name in ("pv_train", "pv_val", "pv_test", "plantdoc_test"):
        obj = torch.load(feat_dir / f"{name}.pt", map_location="cpu")
        for path, vec in zip(obj["paths"], obj["features"].numpy()):
            bank[path] = vec
    return bank


def bank_from_pt(path: Path) -> dict[str, np.ndarray]:
    obj = torch.load(path, map_location="cpu")
    return dict(zip(obj["paths"], obj["features"].numpy()))


# ---------------------------------------------------------------------------
# Core eval for one feature family
# ---------------------------------------------------------------------------
def eval_feature_family(
    name: str,
    x_tr,
    y_tr,
    x_va,
    y_va,
    x_pp,
    y_pp_np,
    apple_ids,
    class_to_crop,
    apple_crop,
    fuse_tr=None,
    fuse_va=None,
    fuse_pp=None,
):
    """Returns dict of predictor -> force metrics on PP2021 + PV apple val Acc."""
    device = x_tr.device
    n_classes = int(y_tr.max().item()) + 1
    tr_m = apple_mask(y_tr, apple_ids)
    va_m = apple_mask(y_va, apple_ids)
    y_tr_a = remap_local(y_tr[tr_m], apple_ids)
    y_va_a = remap_local(y_va[va_m], apple_ids)
    y_pp_t = torch.tensor(y_pp_np, device=device)

    # 27-way flat
    flat_w, flat_b = npb.fit_logistic(x_tr, y_tr, n_classes)
    logits27_pp = (x_pp.double() @ flat_w + flat_b).cpu().numpy()
    logits27_va = (x_va.double() @ flat_w + flat_b).cpu().numpy()
    pred_flat = logits27_pp.argmax(1)
    pred_flat_restr = apple_ids[logits27_pp[:, apple_ids].argmax(1)]
    gated = soft_crop_gate(logits27_pp, class_to_crop)
    pred_gate = gated.argmax(1)

    out = {}
    va_logits_apple = logits27_va[va_m.cpu().numpy()][:, apple_ids]
    flat_pv_apple = float(accuracy_score(y_va_a.cpu().numpy(), va_logits_apple.argmax(1)))
    out["flat_linear"] = {
        "pv_apple_val_restr3": flat_pv_apple,
        "force": metrics_full_restr(pred_flat, pred_flat_restr, y_pp_np, class_to_crop, apple_crop, apple_ids),
    }
    out["hard_gate_flat"] = {
        "pv_apple_val_restr3": out["flat_linear"]["pv_apple_val_restr3"],
        "force": metrics_full_restr(pred_gate, pred_flat_restr, y_pp_np, class_to_crop, apple_crop, apple_ids),
    }

    def add_specialist(tag, feat_tr, feat_va, feat_pp, balanced, c=None):
        if c is None:
            w, b, best_c, pv_acc = select_c_on_pv(feat_tr[tr_m], y_tr_a, feat_va[va_m], y_va_a, balanced)
        else:
            w, b = fit_apple3(feat_tr[tr_m], y_tr_a, balanced=balanced, c=c)
            pred = (feat_va[va_m].double() @ w + b).argmax(1).cpu().numpy()
            pv_acc = float(accuracy_score(y_va_a.cpu().numpy(), pred))
            best_c = c
        _, pred_restr = score_apple3(feat_pp, w, b, apple_ids)
        # full-27: keep hard-gate for retention, swap apple predictions with specialist
        pred_full = pred_gate.copy()
        # wherever gate says apple OR always replace if true is apple? For force Acc on apple-only set,
        # specialist as full pred is fair for restr-3; for full-27 use specialist when gate keeps apple,
        # else keep gate (cross-crop).
        apple_pred_mask = class_to_crop[pred_gate] == apple_crop
        pred_full = pred_gate.copy()
        pred_full[apple_pred_mask] = pred_restr[apple_pred_mask]
        # Also report pure-specialist full (all images forced to apple) — same as restr-3 on this set
        force = metrics_full_restr(pred_full, pred_restr, y_pp_np, class_to_crop, apple_crop, apple_ids)
        cm = confusion_matrix(y_pp_np, pred_restr, labels=apple_ids.tolist())
        out[tag] = {
            "pv_apple_val_restr3": pv_acc,
            "selected_C": best_c,
            "force": force,
            "confusion_apple": cm.tolist(),
        }

    add_specialist(f"{name}_apple3_raw_C1", x_tr, x_va, x_pp, balanced=False, c=1.0)
    add_specialist(f"{name}_apple3_bal_C1", x_tr, x_va, x_pp, balanced=True, c=1.0)
    add_specialist(f"{name}_apple3_raw_Csel", x_tr, x_va, x_pp, balanced=False, c=None)
    add_specialist(f"{name}_apple3_bal_Csel", x_tr, x_va, x_pp, balanced=True, c=None)

    if fuse_tr is not None:
        # L2-normalize each stream then concat
        def fuse(a, b):
            return torch.tensor(
                np.concatenate([l2_np(a.cpu().numpy()), l2_np(b.cpu().numpy())], axis=1),
                device=device,
                dtype=torch.float64,
            )

        f_tr = fuse(x_tr, fuse_tr)
        f_va = fuse(x_va, fuse_va)
        f_pp = fuse(x_pp, fuse_pp)
        add_specialist(f"{name}+effnet_apple3_raw_Csel", f_tr, f_va, f_pp, balanced=False, c=None)
        add_specialist(f"{name}+effnet_apple3_bal_Csel", f_tr, f_va, f_pp, balanced=True, c=None)
        # CNN-only specialist
        add_specialist("effnet_apple3_bal_Csel", fuse_tr, fuse_va, fuse_pp, balanced=True, c=None)
        add_specialist("effnet_apple3_raw_Csel", fuse_tr, fuse_va, fuse_pp, balanced=False, c=None)

    return out


def run_seed_family(seed, dino_bank, pp_dino, eff_bank, pp_eff, apple_ids, class_to_crop, apple_crop, family_name):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pv, _ = npb._records()
    train, val, _ = npb._split(seed, pv)
    x_tr, y_tr = stack_bank(dino_bank, train, device)
    x_va, y_va = stack_bank(dino_bank, val, device)
    x_pp = pp_dino.to(device=device, dtype=torch.float64)
    y_pp = load_pp_index()
    y_pp_np = np.array([r["label"] for r in y_pp["records"]], dtype=np.int64)
    assert len(y_pp_np) == x_pp.shape[0]

    fuse = None
    if eff_bank is not None:
        fuse_tr, _ = stack_bank(eff_bank, train, device)
        fuse_va, _ = stack_bank(eff_bank, val, device)
        fuse_pp = pp_eff.to(device=device, dtype=torch.float64)
        fuse = (fuse_tr, fuse_va, fuse_pp)

    return eval_feature_family(
        family_name,
        x_tr,
        y_tr,
        x_va,
        y_va,
        x_pp,
        y_pp_np,
        apple_ids,
        class_to_crop,
        apple_crop,
        fuse_tr=None if fuse is None else fuse[0],
        fuse_va=None if fuse is None else fuse[1],
        fuse_pp=None if fuse is None else fuse[2],
    )


def summarize(per_seed: dict):
    # gather all predictor names
    names = sorted({p for s in per_seed.values() for p in s.keys()})
    means = {}
    for pname in names:
        restr = [per_seed[s][pname]["force"]["restricted3_acc"] for s in per_seed if pname in per_seed[s]]
        full = [per_seed[s][pname]["force"]["full27_acc"] for s in per_seed if pname in per_seed[s]]
        pv = [per_seed[s][pname]["pv_apple_val_restr3"] for s in per_seed if pname in per_seed[s]]
        rho = [per_seed[s][pname]["force"]["apple_retention"] for s in per_seed if pname in per_seed[s]]
        means[pname] = {
            "force_restricted3_acc_mean": float(np.mean(restr)),
            "force_restricted3_acc_std": float(np.std(restr, ddof=1)) if len(restr) > 1 else 0.0,
            "force_full27_acc_mean": float(np.mean(full)),
            "force_full27_acc_std": float(np.std(full, ddof=1)) if len(full) > 1 else 0.0,
            "force_retention_mean": float(np.mean(rho)),
            "pv_apple_val_restr3_mean": float(np.mean(pv)),
            "delta_vs_paper_restr3": float(np.mean(restr) - PAPER_RESTR3),
            "beats_paper_restr3": bool(np.mean(restr) > PAPER_RESTR3),
        }
    # source-selected: pick predictor with best mean PV apple val (among specialists + flat)
    ranked = sorted(means.items(), key=lambda kv: kv[1]["pv_apple_val_restr3_mean"], reverse=True)
    best_src = ranked[0][0]
    # also report best PP restr3 (oracle, not for claim)
    ranked_pp = sorted(means.items(), key=lambda kv: kv[1]["force_restricted3_acc_mean"], reverse=True)
    return means, best_src, ranked_pp[0][0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-effnet", action="store_true")
    ap.add_argument("--skip-vitb", action="store_true")
    ap.add_argument("--effnet-size", type=int, default=224)
    ap.add_argument("--dino-size", type=int, default=518)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    args = ap.parse_args()

    names, name_to_id, crops, class_to_crop, apple_crop, apple_ids = class_maps()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)

    # --- ViT-L family ---
    print("=== Phase 1: ViT-L apple3 specialist (+ optional EffNet) ===", flush=True)
    vitl_bank = npb._bank("vitl14", args.dino_size)
    pp_vitl = torch.load(CACHE / f"pp2021_apple3_vitl14_{args.dino_size}.pt", map_location="cpu")["features"]

    eff_bank = pp_eff = None
    if not args.skip_effnet:
        print("=== Phase 2: extract EfficientNet-B0 ===", flush=True)
        pv_eff_path, pp_eff_path = ensure_effnet_caches(args.effnet_size, args.batch_size, args.workers)
        eff_bank = bank_from_pt(pv_eff_path)
        pp_eff = torch.load(pp_eff_path, map_location="cpu")["features"]

    per_seed = {}
    for seed in args.seeds:
        print(f"\n--- seed {seed} vitl14 ---", flush=True)
        per_seed[str(seed)] = run_seed_family(
            seed, vitl_bank, pp_vitl, eff_bank, pp_eff, apple_ids, class_to_crop, apple_crop, "vitl14"
        )
        for pname, row in per_seed[str(seed)].items():
            f = row["force"]
            print(
                f"  {pname}: restr3={f['restricted3_acc']:.4f} full27={f['full27_acc']:.4f} "
                f"ρ={f['apple_retention']:.4f} pv_apple={row['pv_apple_val_restr3']:.4f}",
                flush=True,
            )

    means, best_src, best_pp = summarize(per_seed)
    result = {
        "goal": "beat paper PP2021 restricted-3 61.9%",
        "paper_dinov2_restricted3": PAPER_RESTR3,
        "paper_dinov2_full27": 0.582,
        "family": "vitl14@518 + optional effnet@224",
        "seeds": args.seeds,
        "per_seed": per_seed,
        "means": means,
        "source_selected_predictor": best_src,
        "source_selected": means[best_src],
        "oracle_pp_best_predictor": best_pp,
        "oracle_pp_best": means[best_pp],
    }

    # --- ViT-B diagnostic ---
    if not args.skip_vitb:
        print("\n=== Phase 3: ViT-B @518 diagnostic ===", flush=True)
        ensure_pp_vitb(args.dino_size, max(8, args.batch_size // 2), args.workers)
        vitb_bank = vitb_pv_bank(args.dino_size)
        pp_vitb = torch.load(CACHE / f"pp2021_apple3_vitb14_{args.dino_size}.pt", map_location="cpu")["features"]
        per_seed_b = {}
        for seed in args.seeds:
            print(f"\n--- seed {seed} vitb14 ---", flush=True)
            # no effnet fuse for vitb pass (keep diagnostic clean); still can fuse if caches exist
            per_seed_b[str(seed)] = run_seed_family(
                seed, vitb_bank, pp_vitb, None, None, apple_ids, class_to_crop, apple_crop, "vitb14"
            )
            for pname, row in per_seed_b[str(seed)].items():
                f = row["force"]
                print(
                    f"  {pname}: restr3={f['restricted3_acc']:.4f} full27={f['full27_acc']:.4f} "
                    f"pv_apple={row['pv_apple_val_restr3']:.4f}",
                    flush=True,
                )
        means_b, best_src_b, best_pp_b = summarize(per_seed_b)
        result["vitb14_diagnostic"] = {
            "per_seed": per_seed_b,
            "means": means_b,
            "source_selected_predictor": best_src_b,
            "source_selected": means_b[best_src_b],
            "oracle_pp_best_predictor": best_pp_b,
            "oracle_pp_best": means_b[best_pp_b],
        }

    out_path = OUT_DIR / "pp2021_restricted3_push.json"
    out_path.write_text(json.dumps(result, indent=2))
    print("\n=== SUMMARY vs paper restr-3 61.9% ===", flush=True)
    for pname, st in sorted(means.items(), key=lambda kv: -kv[1]["force_restricted3_acc_mean"]):
        flag = "BEATS" if st["beats_paper_restr3"] else "below"
        print(
            f"  {pname}: restr3={st['force_restricted3_acc_mean']:.4f}±{st['force_restricted3_acc_std']:.4f} "
            f"({flag} {st['delta_vs_paper_restr3']:+.4f}) full27={st['force_full27_acc_mean']:.4f} "
            f"pv_sel={st['pv_apple_val_restr3_mean']:.4f}",
            flush=True,
        )
    print(f"source-selected: {best_src} -> restr3={means[best_src]['force_restricted3_acc_mean']:.4f}", flush=True)
    print(f"oracle PP best: {best_pp} -> restr3={means[best_pp]['force_restricted3_acc_mean']:.4f}", flush=True)
    print(f"wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
