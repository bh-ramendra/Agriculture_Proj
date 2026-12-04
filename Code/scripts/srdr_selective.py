"""SRDR: Selective Retention–Discrimination Recognition (source-only).

Builds on RD2 (crop head on raw frozen features; disease on crop-orthogonal
features + optional healthy residual; soft hierarchy blended with flat linear).

Novelty vs Nguyen SAT 2026 / HiLeaD / AdapterMoE:
  - Forced prediction still aims to beat the paper Acc on PlantDoc.
  - Additionally: *within-crop selective commitment* — abstain when the
    disease decision is unreliable. Thresholds are chosen on PlantVillage
    validation only (never PlantDoc).

Confidence scores (higher = more confident):
  msp          max softmax over full label space
  margin       top1 - top2 softmax
  neg_entropy  -H(softmax)
  within_msp   max softmax restricted to predicted crop's diseases
  within_margin  top1-top2 within predicted crop
  joint        crop_msp * within_msp

Reports risk-coverage curves and selective accuracy at fixed coverages.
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
import within_crop_rd2 as rd2  # noqa: E402

CODE = Path(__file__).resolve().parents[1]
COVERAGES = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5]
ALPHAS = [0.0, 0.25, 0.5, 0.75, 1.0]


def _softmax_np(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def _scores_dict(pred: np.ndarray, y: np.ndarray, class_to_crop: np.ndarray) -> dict:
    retained = class_to_crop[pred] == class_to_crop[y]
    retention = float(retained.mean()) if len(y) else 0.0
    wc = float((pred[retained] == y[retained]).mean()) if retained.any() else 0.0
    return {
        "acc": float(accuracy_score(y, pred)) if len(y) else 0.0,
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)) if len(y) else 0.0,
        "crop_retention": retention,
        "within_crop_acc_given_retention": wc,
        "n": int(len(y)),
    }


def _tomato_stats(pred, y, class_to_crop, tomato_crop, members):
    m = class_to_crop[y] == tomato_crop
    if not m.any():
        return {"tomato_acc": 0.0, "tomato_macro_f1": 0.0, "n_tomato": 0}
    return {
        "tomato_acc": float(accuracy_score(y[m], pred[m])),
        "tomato_macro_f1": float(f1_score(y[m], pred[m], labels=members, average="macro", zero_division=0)),
        "n_tomato": int(m.sum()),
    }


def confidence_maps(logits: np.ndarray, crop_logits: np.ndarray, class_to_crop: np.ndarray, n_crops: int) -> dict:
    """Return dict of confidence vectors (higher = keep)."""
    prob = _softmax_np(logits)
    crop_prob = _softmax_np(crop_logits)
    pred_crop = crop_prob.argmax(1)
    # sort for margin
    part = np.partition(prob, -2, axis=1)
    top2 = part[:, -2:]
    margin = top2.max(1) - top2.min(1)
    msp = prob.max(1)
    # entropy
    ent = -(prob * np.log(prob + 1e-12)).sum(1)

    within_msp = np.zeros(len(logits))
    within_margin = np.zeros(len(logits))
    for i in range(len(logits)):
        members = np.where(class_to_crop == pred_crop[i])[0]
        local = prob[i, members]
        local = local / local.sum().clip(min=1e-12)
        within_msp[i] = local.max()
        if len(local) >= 2:
            p2 = np.partition(local, -2)[-2:]
            within_margin[i] = p2.max() - p2.min()
        else:
            within_margin[i] = 1.0

    crop_msp = crop_prob.max(1)
    return {
        "msp": msp,
        "margin": margin,
        "neg_entropy": -ent,
        "within_msp": within_msp,
        "within_margin": within_margin,
        "joint": crop_msp * within_msp,
        "crop_msp": crop_msp,
    }


def selective_at_coverage(pred, y, conf, coverage: float, class_to_crop) -> dict:
    n = len(y)
    if n == 0:
        return {"coverage": 0.0, "n_kept": 0, "selective_acc": 0.0}
    if coverage >= 1.0 - 1e-12:
        kept = np.ones(n, dtype=bool)
        thr = float(conf.min() - 1.0)
    else:
        k = max(1, int(round(coverage * n)))
        # keep top-k by confidence
        order = np.argsort(-conf)
        kept = np.zeros(n, dtype=bool)
        kept[order[:k]] = True
        thr = float(conf[order[k - 1]])
    sel = _scores_dict(pred[kept], y[kept], class_to_crop)
    return {
        "target_coverage": coverage,
        "coverage": float(kept.mean()),
        "n_kept": int(kept.sum()),
        "threshold": thr,
        "selective_acc": sel["acc"],
        "selective_macro_f1": sel["macro_f1"],
        "selective_retention": sel["crop_retention"],
        "selective_within_crop": sel["within_crop_acc_given_retention"],
    }


def calibrate_threshold_on_source(conf_va: np.ndarray, target_coverage: float) -> float:
    """Threshold so that fraction of VA with conf >= thr ≈ target_coverage."""
    if target_coverage >= 1.0 - 1e-12:
        return float(conf_va.min() - 1.0)
    q = 100.0 * (1.0 - target_coverage)
    return float(np.percentile(conf_va, q))


def apply_threshold(pred, y, conf, thr, class_to_crop) -> dict:
    kept = conf >= thr
    if not kept.any():
        return {
            "coverage": 0.0,
            "n_kept": 0,
            "threshold": float(thr),
            "selective_acc": 0.0,
            "selective_macro_f1": 0.0,
            "selective_retention": 0.0,
            "selective_within_crop": 0.0,
        }
    sel = _scores_dict(pred[kept], y[kept], class_to_crop)
    return {
        "coverage": float(kept.mean()),
        "n_kept": int(kept.sum()),
        "threshold": float(thr),
        "selective_acc": sel["acc"],
        "selective_macro_f1": sel["macro_f1"],
        "selective_retention": sel["crop_retention"],
        "selective_within_crop": sel["within_crop_acc_given_retention"],
    }


def build_rd2_logits(x_tr, y_tr, x_va, x_tg, crop_tr, crop_va, names, crops, class_to_crop):
    """Return flat, crop, soft-orth-hr, and selected blend logits for va/tg."""
    n_classes = len(names)
    n_crops = len(crops)
    device = x_tr.device

    flat_w, flat_b = npb.fit_logistic(x_tr, y_tr, n_classes)
    crop_w, crop_b, crop_va_acc = rd2._fit_crop_head(x_tr, crop_tr, x_va, crop_va, n_crops)
    project, rank = rd2._crop_orthogonalize(x_tr, crop_tr, n_crops)
    x_tr_o, x_va_o, x_tg_o = project(x_tr), project(x_va), project(x_tg)

    healthy_means = rd2._build_healthy_means(x_tr, y_tr, names, crops)

    def hr(x_orth, crop_ids):
        return rd2._augment_healthy_residual(x_orth, crop_ids, crops, healthy_means)

    # train HR experts with GT crop
    x_tr_hr = hr(x_tr_o, crop_tr.cpu().numpy())
    experts_hr = rd2._fit_within_crop_experts(x_tr_hr, y_tr, crop_tr, class_to_crop, n_crops)

    flat = {"va": x_va @ flat_w + flat_b, "tg": x_tg @ flat_w + flat_b}
    crop = {"va": x_va @ crop_w + crop_b, "tg": x_tg @ crop_w + crop_b}

    # soft hier orth+HR using predicted crop for residual at va/tg
    def soft_hr(split, x_o, clogits):
        crop_ids = clogits.argmax(1).cpu().numpy()
        x_hr = hr(x_o, crop_ids)
        d = rd2._expert_logits(experts_hr, x_hr, n_classes, class_to_crop)
        return rd2._soft_hier_logits(clogits, d, class_to_crop, n_crops)

    soft = {
        "va": soft_hr("va", x_va_o, crop["va"]),
        "tg": soft_hr("tg", x_tg_o, crop["tg"]),
    }

    # select blend alpha on PV val overall acc
    y_va_np = None  # filled by caller via returned preds — select here needs labels
    return {
        "flat": flat,
        "crop": crop,
        "soft_hr": soft,
        "meta": {"crop_va_acc": crop_va_acc, "rank": rank, "flat_w": flat_w, "flat_b": flat_b},
    }


def select_blend(flat, soft, y_va, class_to_crop):
    best_a, best_acc = 1.0, -1.0
    grid = {}
    y = y_va.cpu().numpy()
    for a in ALPHAS:
        va = (a * flat["va"] + (1 - a) * soft["va"]).argmax(1).cpu().numpy()
        acc = float(accuracy_score(y, va))
        grid[str(a)] = acc
        if acc > best_acc:
            best_acc, best_a = acc, a
    return best_a, grid


def run_seed(names, crops, class_to_crop, x_tr, y_tr, x_va, y_va, x_tg, y_tg):
    n_crops = len(crops)
    tomato_name = "Tomato" if "Tomato" in crops else "tomato"
    tomato_crop = crops.index(tomato_name)
    members = np.where(class_to_crop == tomato_crop)[0]

    crop_tr = torch.tensor(class_to_crop[y_tr.cpu().numpy()], device=x_tr.device)
    crop_va = torch.tensor(class_to_crop[y_va.cpu().numpy()], device=x_tr.device)

    pack = build_rd2_logits(x_tr, y_tr, x_va, x_tg, crop_tr, crop_va, names, crops, class_to_crop)
    flat, crop, soft = pack["flat"], pack["crop"], pack["soft_hr"]
    best_a, blend_grid = select_blend(flat, soft, y_va, class_to_crop)

    blend = {
        "va": best_a * flat["va"] + (1 - best_a) * soft["va"],
        "tg": best_a * flat["tg"] + (1 - best_a) * soft["tg"],
    }
    hard_flat = {
        "va": rd2._hard_hier_pred(crop["va"], flat["va"], class_to_crop),
        "tg": rd2._hard_hier_pred(crop["tg"], flat["tg"], class_to_crop),
    }

    predictors = {
        "flat_linear": {
            "va_pred": flat["va"].argmax(1).cpu().numpy(),
            "tg_pred": flat["tg"].argmax(1).cpu().numpy(),
            "va_logits": flat["va"].detach().cpu().numpy(),
            "tg_logits": flat["tg"].detach().cpu().numpy(),
        },
        "hard_gate_flat": {
            "va_pred": hard_flat["va"],
            "tg_pred": hard_flat["tg"],
            "va_logits": flat["va"].detach().cpu().numpy(),
            "tg_logits": flat["tg"].detach().cpu().numpy(),
        },
        "rd2_blend_soft_hr": {
            "va_pred": blend["va"].argmax(1).cpu().numpy(),
            "tg_pred": blend["tg"].argmax(1).cpu().numpy(),
            "va_logits": blend["va"].detach().cpu().numpy(),
            "tg_logits": blend["tg"].detach().cpu().numpy(),
        },
    }

    y_va_np = y_va.cpu().numpy()
    y_tg_np = y_tg.cpu().numpy()
    crop_va_np = crop["va"].detach().cpu().numpy()
    crop_tg_np = crop["tg"].detach().cpu().numpy()

    report = {
        "blend_alpha": best_a,
        "blend_grid_pv_val_acc": blend_grid,
        "rd2_meta": {"crop_va_acc": pack["meta"]["crop_va_acc"], "rank": pack["meta"]["rank"]},
        "predictors": {},
    }

    for pname, pdata in predictors.items():
        force_va = _scores_dict(pdata["va_pred"], y_va_np, class_to_crop)
        force_tg = _scores_dict(pdata["tg_pred"], y_tg_np, class_to_crop)
        force_tg.update(_tomato_stats(pdata["tg_pred"], y_tg_np, class_to_crop, tomato_crop, members))

        conf_va = confidence_maps(pdata["va_logits"], crop_va_np, class_to_crop, n_crops)
        conf_tg = confidence_maps(pdata["tg_logits"], crop_tg_np, class_to_crop, n_crops)

        # pick best confidence family on PV val: maximize selective_acc at 70% oracle coverage
        best_score_name, best_score_key = None, -1.0
        score_rank = {}
        for sname, cva in conf_va.items():
            oracle70 = selective_at_coverage(pdata["va_pred"], y_va_np, cva, 0.7, class_to_crop)
            score_rank[sname] = oracle70["selective_acc"]
            if oracle70["selective_acc"] > best_score_key:
                best_score_key, best_score_name = oracle70["selective_acc"], sname

        # Also evaluate all scores on PlantDoc with source-calibrated thresholds
        selective = {}
        for sname in conf_va:
            selective[sname] = {"oracle_coverage_curve": {}, "source_calibrated": {}}
            for cov in COVERAGES:
                selective[sname]["oracle_coverage_curve"][str(cov)] = selective_at_coverage(
                    pdata["tg_pred"], y_tg_np, conf_tg[sname], cov, class_to_crop
                )
                thr = calibrate_threshold_on_source(conf_va[sname], cov)
                row = apply_threshold(pdata["tg_pred"], y_tg_np, conf_tg[sname], thr, class_to_crop)
                row["target_coverage"] = cov
                # tomato among kept
                kept = conf_tg[sname] >= thr
                if kept.any():
                    tom = _tomato_stats(
                        pdata["tg_pred"][kept], y_tg_np[kept], class_to_crop, tomato_crop, members
                    )
                    row.update(tom)
                else:
                    row.update({"tomato_acc": 0.0, "n_tomato": 0})
                selective[sname]["source_calibrated"][str(cov)] = row

        report["predictors"][pname] = {
            "force_predict_pv_val": force_va,
            "force_predict_plantdoc": force_tg,
            "selected_confidence": best_score_name,
            "confidence_rank_pv_val_selacc@0.7": score_rank,
            "selective": selective,
            # convenience: selected score's source-calibrated curve
            "selected_source_calibrated": selective[best_score_name]["source_calibrated"],
            "selected_oracle_curve": selective[best_score_name]["oracle_coverage_curve"],
        }

        print(
            f"  {pname}: force PlantDoc acc={force_tg['acc']:.4f} "
            f"ret={force_tg['crop_retention']:.4f} tom={force_tg['tomato_acc']:.4f} | "
            f"conf={best_score_name} "
            f"sel@0.7={selective[best_score_name]['source_calibrated']['0.7']['selective_acc']:.4f} "
            f"(cov={selective[best_score_name]['source_calibrated']['0.7']['coverage']:.3f})",
            flush=True,
        )

    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", choices=["nguyen", "ours"], default="nguyen")
    parser.add_argument("--backbone", default="vitl14")
    parser.add_argument("--size", type=int, default=518)
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--ours-features", default=str(CODE / "results/features/dinov2_vitl14_224.pt"))
    parser.add_argument("--ours-class-map", default=str(CODE / "data/class_maps/plantvillage_plantdoc.json"))
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.protocol == "nguyen":
        seeds = args.seeds or [42, 7, 1337]
        out = Path(args.out or CODE / f"results/nguyen_protocol/srdr_{args.backbone}_{args.size}.json")
    else:
        seeds = args.seeds or [42]
        out = Path(args.out or CODE / "results/srdr_ours_vitl14_224.json")

    seed_rows = {}
    for seed in seeds:
        print(f"\n=== SRDR protocol={args.protocol} seed={seed} device={device} ===", flush=True)
        if args.protocol == "nguyen":
            names, crops, class_to_crop, x_tr, y_tr, x_va, y_va, x_tg, y_tg = rd2._load_nguyen(
                args.backbone, args.size, seed, device
            )
        else:
            names, crops, class_to_crop, x_tr, y_tr, x_va, y_va, x_tg, y_tg = rd2._load_ours(
                Path(args.ours_features), Path(args.ours_class_map), device
            )
        seed_rows[str(seed)] = run_seed(names, crops, class_to_crop, x_tr, y_tr, x_va, y_va, x_tg, y_tg)

    # Aggregate means for rd2_blend force + selective
    summary = {
        "method": "SRDR",
        "protocol": args.protocol,
        "backbone": args.backbone if args.protocol == "nguyen" else "vitl14",
        "image_size": args.size if args.protocol == "nguyen" else 224,
        "seeds": seeds,
        "coverages": COVERAGES,
        "per_seed": seed_rows,
        "means": {},
    }

    for pname in seed_rows[str(seeds[0])]["predictors"]:
        force_accs = [
            seed_rows[str(s)]["predictors"][pname]["force_predict_plantdoc"]["acc"] for s in seeds
        ]
        force_f1 = [
            seed_rows[str(s)]["predictors"][pname]["force_predict_plantdoc"]["macro_f1"] for s in seeds
        ]
        force_ret = [
            seed_rows[str(s)]["predictors"][pname]["force_predict_plantdoc"]["crop_retention"] for s in seeds
        ]
        entry = {
            "force_mean_acc": float(np.mean(force_accs)),
            "force_std_acc": float(np.std(force_accs, ddof=1)) if len(seeds) > 1 else 0.0,
            "force_mean_macro_f1": float(np.mean(force_f1)),
            "force_mean_retention": float(np.mean(force_ret)),
            "selective_source_calibrated": {},
        }
        # average selected-confidence curve (may differ per seed — also report joint fixed joint score)
        for cov in COVERAGES:
            sel_accs, covs, wc = [], [], []
            for s in seeds:
                row = seed_rows[str(s)]["predictors"][pname]["selected_source_calibrated"][str(cov)]
                sel_accs.append(row["selective_acc"])
                covs.append(row["coverage"])
                wc.append(row["selective_within_crop"])
            entry["selective_source_calibrated"][str(cov)] = {
                "mean_selective_acc": float(np.mean(sel_accs)),
                "std_selective_acc": float(np.std(sel_accs, ddof=1)) if len(seeds) > 1 else 0.0,
                "mean_coverage": float(np.mean(covs)),
                "mean_within_crop": float(np.mean(wc)),
            }
        # Fixed confidence = joint (pre-registered, no score search on target)
        entry["joint_source_calibrated"] = {}
        for cov in COVERAGES:
            sel_accs, covs = [], []
            for s in seeds:
                row = seed_rows[str(s)]["predictors"][pname]["selective"]["joint"]["source_calibrated"][
                    str(cov)
                ]
                sel_accs.append(row["selective_acc"])
                covs.append(row["coverage"])
            entry["joint_source_calibrated"][str(cov)] = {
                "mean_selective_acc": float(np.mean(sel_accs)),
                "std_selective_acc": float(np.std(sel_accs, ddof=1)) if len(seeds) > 1 else 0.0,
                "mean_coverage": float(np.mean(covs)),
            }
        summary["means"][pname] = entry

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2))
    print(f"\nWrote {out}", flush=True)
    print("\n=== SUMMARY (PlantDoc) ===", flush=True)
    for pname, st in summary["means"].items():
        print(
            f"{pname}: force_acc={st['force_mean_acc']:.4f}±{st['force_std_acc']:.4f} "
            f"ret={st['force_mean_retention']:.4f}",
            flush=True,
        )
        for cov in ("0.8", "0.7", "0.6"):
            j = st["joint_source_calibrated"][cov]
            s = st["selective_source_calibrated"][cov]
            print(
                f"  cov~{cov}: joint_sel_acc={j['mean_selective_acc']:.4f} "
                f"(realized_cov={j['mean_coverage']:.3f}) | "
                f"chosen_sel_acc={s['mean_selective_acc']:.4f} "
                f"(realized_cov={s['mean_coverage']:.3f})",
                flush=True,
            )


if __name__ == "__main__":
    main()
