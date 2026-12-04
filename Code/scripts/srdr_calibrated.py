"""SRDR-v2: calibrated selective recognition (source-only).

Fixes v1 failure mode: absolute PV-val percentiles do not transfer to PlantDoc
(realized coverage collapsed to ~10% when targeting 70%).

Correct selective protocol:
  1) Fit predictor + temperature + confidence ranker on PlantVillage only.
  2) On PlantDoc, rank by confidence (no labels) and keep top-c fraction.
  3) Labels used only to *measure* selective Acc (standard risk-coverage curve).

Confidence rankers (chosen on PV val @70% keep):
  raw scores: msp, margin, neg_entropy, within_msp, within_margin, joint
  temp-scaled versions of the above
  meta: logistic P(correct | score-features) fitted on PV val
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nguyen_protocol_backbones as npb  # noqa: E402
import srdr_selective as v1  # noqa: E402
import within_crop_rd2 as rd2  # noqa: E402

CODE = Path(__file__).resolve().parents[1]
COVERAGES = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5]
ALPHAS = [0.0, 0.25, 0.5, 0.75, 1.0]


def fit_temperature(logits: np.ndarray, y: np.ndarray, max_iter: int = 100) -> float:
    """Scalar temperature T>0 minimizing NLL on logits/T."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    z = torch.tensor(logits, device=device, dtype=torch.float64)
    y_t = torch.tensor(y, device=device)
    log_t = torch.zeros((), device=device, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.5, max_iter=max_iter, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        t = log_t.exp().clamp(1e-2, 100.0)
        loss = F.cross_entropy(z / t, y_t)
        loss.backward()
        return loss

    opt.step(closure)
    return float(log_t.exp().clamp(1e-2, 100.0).detach().cpu())


def score_features(logits: np.ndarray, crop_logits: np.ndarray, class_to_crop: np.ndarray) -> dict:
    conf = v1.confidence_maps(logits, crop_logits, class_to_crop, int(class_to_crop.max()) + 1)
    # energy: logsumexp
    energy = np.logaddexp.reduce(logits, axis=1)
    conf["neg_energy"] = -energy  # higher = more confident if wrong for energy OOD; for ID keep low energy → -energy
    # actually for correct classification, max logit tends high → energy high; use energy as confidence
    conf["energy"] = energy
    return conf


def meta_feature_matrix(conf: dict) -> np.ndarray:
    keys = ["msp", "margin", "neg_entropy", "within_msp", "within_margin", "joint", "crop_msp", "energy"]
    return np.stack([conf[k] for k in keys], axis=1)


def selective_curve(pred, y, conf, coverages, class_to_crop, tomato_crop=None, members=None):
    out = {}
    for cov in coverages:
        row = v1.selective_at_coverage(pred, y, conf, cov, class_to_crop)
        if tomato_crop is not None and members is not None and row["n_kept"] > 0:
            k = max(1, int(round(cov * len(y))))
            order = np.argsort(-conf)
            kept = np.zeros(len(y), dtype=bool)
            kept[order[:k]] = True
            tom = v1._tomato_stats(pred[kept], y[kept], class_to_crop, tomato_crop, members)
            row.update(tom)
        out[str(cov)] = row
    return out


def aurc(pred, y, conf) -> float:
    """Area under risk-coverage (lower better). Discrete over all prefixes."""
    order = np.argsort(-conf)
    correct = (pred == y).astype(np.float64)[order]
    n = len(y)
    risks = []
    for k in range(1, n + 1):
        risks.append(1.0 - correct[:k].mean())
    return float(np.mean(risks))


def build_predictors(x_tr, y_tr, x_va, y_va, x_tg, names, crops, class_to_crop):
    crop_tr = torch.tensor(class_to_crop[y_tr.cpu().numpy()], device=x_tr.device)
    crop_va = torch.tensor(class_to_crop[y_va.cpu().numpy()], device=x_tr.device)
    pack = v1.build_rd2_logits(x_tr, y_tr, x_va, x_tg, crop_tr, crop_va, names, crops, class_to_crop)
    flat, crop, soft = pack["flat"], pack["crop"], pack["soft_hr"]
    best_a, blend_grid = v1.select_blend(flat, soft, y_va, class_to_crop)
    blend = {
        "va": best_a * flat["va"] + (1 - best_a) * soft["va"],
        "tg": best_a * flat["tg"] + (1 - best_a) * soft["tg"],
    }
    hard_pred = {
        "va": rd2._hard_hier_pred(crop["va"], flat["va"], class_to_crop),
        "tg": rd2._hard_hier_pred(crop["tg"], flat["tg"], class_to_crop),
    }
    return {
        "flat_linear": {
            "va_logits": flat["va"].detach().cpu().numpy(),
            "tg_logits": flat["tg"].detach().cpu().numpy(),
            "va_pred": flat["va"].argmax(1).cpu().numpy(),
            "tg_pred": flat["tg"].argmax(1).cpu().numpy(),
        },
        "hard_gate_flat": {
            "va_logits": flat["va"].detach().cpu().numpy(),
            "tg_logits": flat["tg"].detach().cpu().numpy(),
            "va_pred": hard_pred["va"],
            "tg_pred": hard_pred["tg"],
        },
        "rd2_blend_soft_hr": {
            "va_logits": blend["va"].detach().cpu().numpy(),
            "tg_logits": blend["tg"].detach().cpu().numpy(),
            "va_pred": blend["va"].argmax(1).cpu().numpy(),
            "tg_pred": blend["tg"].argmax(1).cpu().numpy(),
        },
        "crop_logits": {
            "va": crop["va"].detach().cpu().numpy(),
            "tg": crop["tg"].detach().cpu().numpy(),
        },
        "blend_alpha": best_a,
        "blend_grid": blend_grid,
        "rd2_meta": {"crop_va_acc": pack["meta"]["crop_va_acc"], "rank": pack["meta"]["rank"]},
    }


def run_seed(names, crops, class_to_crop, x_tr, y_tr, x_va, y_va, x_tg, y_tg):
    tomato_name = "Tomato" if "Tomato" in crops else "tomato"
    tomato_crop = crops.index(tomato_name)
    members = np.where(class_to_crop == tomato_crop)[0]
    y_va_np, y_tg_np = y_va.cpu().numpy(), y_tg.cpu().numpy()

    built = build_predictors(x_tr, y_tr, x_va, y_va, x_tg, names, crops, class_to_crop)
    crop_va, crop_tg = built["crop_logits"]["va"], built["crop_logits"]["tg"]
    report = {
        "blend_alpha": built["blend_alpha"],
        "blend_grid": built["blend_grid"],
        "rd2_meta": built["rd2_meta"],
        "predictors": {},
    }

    for pname in ("flat_linear", "hard_gate_flat", "rd2_blend_soft_hr"):
        pdata = built[pname]
        # temperature on this predictor's logits using PV val
        T = fit_temperature(pdata["va_logits"], y_va_np)
        va_logits_t = pdata["va_logits"] / T
        tg_logits_t = pdata["tg_logits"] / T
        # preds from temp-scaled (same argmax as unscaled for T>0)
        va_pred, tg_pred = pdata["va_pred"], pdata["tg_pred"]

        force_tg = v1._scores_dict(tg_pred, y_tg_np, class_to_crop)
        force_tg.update(v1._tomato_stats(tg_pred, y_tg_np, class_to_crop, tomato_crop, members))
        force_va = v1._scores_dict(va_pred, y_va_np, class_to_crop)

        conf_va_raw = score_features(pdata["va_logits"], crop_va, class_to_crop)
        conf_tg_raw = score_features(pdata["tg_logits"], crop_tg, class_to_crop)
        conf_va_t = score_features(va_logits_t, crop_va / T, class_to_crop)
        conf_tg_t = score_features(tg_logits_t, crop_tg / T, class_to_crop)

        # meta calibrator: P(correct | features) on PV val (temp-scaled features)
        X_va = meta_feature_matrix(conf_va_t)
        correct_va = (va_pred == y_va_np).astype(np.int64)
        meta = LogisticRegression(max_iter=2000, C=1.0)
        if correct_va.min() != correct_va.max():
            meta.fit(X_va, correct_va)
            meta_va = meta.predict_proba(X_va)[:, 1]
            meta_tg = meta.predict_proba(meta_feature_matrix(conf_tg_t))[:, 1]
            meta_ok = True
        else:
            meta_va = conf_va_t["msp"]
            meta_tg = conf_tg_t["msp"]
            meta_ok = False

        candidates = {}
        for name, cva, ctg in (
            *[(f"raw_{k}", conf_va_raw[k], conf_tg_raw[k]) for k in conf_va_raw],
            *[(f"temp_{k}", conf_va_t[k], conf_tg_t[k]) for k in conf_va_t],
            ("meta_pcorrect", meta_va, meta_tg),
        ):
            candidates[name] = (cva, ctg)

        # select confidence on PV val: maximize selective_acc @ 0.7 keep; tie-break AUROC / -AURC
        best_name, best_key = None, (-1.0, -1.0, -1e9)
        rank_table = {}
        for name, (cva, _) in candidates.items():
            sel = v1.selective_at_coverage(va_pred, y_va_np, cva, 0.7, class_to_crop)
            try:
                auc = float(roc_auc_score(correct_va, cva)) if correct_va.min() != correct_va.max() else 0.5
            except ValueError:
                auc = 0.5
            a = aurc(va_pred, y_va_np, cva)
            key = (sel["selective_acc"], auc, -a)
            rank_table[name] = {
                "sel_acc@0.7": sel["selective_acc"],
                "auroc": auc,
                "aurc": a,
            }
            if key > best_key:
                best_key, best_name = key, name

        chosen_va, chosen_tg = candidates[best_name]

        # Pre-registered joint (temp) for honest comparison without score search
        prereg_name = "temp_joint"
        curves = {}
        for cname in (best_name, prereg_name, "temp_within_msp", "meta_pcorrect", "raw_msp"):
            if cname not in candidates:
                continue
            _, ctg = candidates[cname]
            curves[cname] = selective_curve(
                tg_pred, y_tg_np, ctg, COVERAGES, class_to_crop, tomato_crop, members
            )
            curves[cname]["_aurc"] = aurc(tg_pred, y_tg_np, ctg)
            try:
                curves[cname]["_auroc_correct"] = float(
                    roc_auc_score((tg_pred == y_tg_np).astype(int), ctg)
                )
            except ValueError:
                curves[cname]["_auroc_correct"] = None

        report["predictors"][pname] = {
            "temperature": T,
            "meta_fitted": meta_ok,
            "force_predict_pv_val": force_va,
            "force_predict_plantdoc": force_tg,
            "selected_confidence": best_name,
            "confidence_rank_pv_val": rank_table,
            "risk_coverage_plantdoc": curves,
            "selected_curve": curves[best_name],
            "prereg_temp_joint_curve": curves.get(prereg_name),
        }
        sel70 = curves[best_name]["0.7"]
        print(
            f"  {pname}: T={T:.3f} force={force_tg['acc']:.4f} | "
            f"conf={best_name} sel@0.7={sel70['selective_acc']:.4f} "
            f"(cov={sel70['coverage']:.3f}) auroc={curves[best_name]['_auroc_correct']}",
            flush=True,
        )

    return report


def aggregate(seed_rows, seeds):
    means = {}
    pnames = list(seed_rows[str(seeds[0])]["predictors"].keys())
    for pname in pnames:
        force = [seed_rows[str(s)]["predictors"][pname]["force_predict_plantdoc"]["acc"] for s in seeds]
        entry = {
            "force_mean_acc": float(np.mean(force)),
            "force_std_acc": float(np.std(force, ddof=1)) if len(seeds) > 1 else 0.0,
            "selected_methods": [
                seed_rows[str(s)]["predictors"][pname]["selected_confidence"] for s in seeds
            ],
            "selected_curve": {},
            "prereg_temp_joint_curve": {},
        }
        for cov in COVERAGES:
            sel = [
                seed_rows[str(s)]["predictors"][pname]["selected_curve"][str(cov)]["selective_acc"]
                for s in seeds
            ]
            cov_r = [
                seed_rows[str(s)]["predictors"][pname]["selected_curve"][str(cov)]["coverage"]
                for s in seeds
            ]
            entry["selected_curve"][str(cov)] = {
                "mean_selective_acc": float(np.mean(sel)),
                "std_selective_acc": float(np.std(sel, ddof=1)) if len(seeds) > 1 else 0.0,
                "mean_coverage": float(np.mean(cov_r)),
            }
            pref = []
            covp = []
            for s in seeds:
                curve = seed_rows[str(s)]["predictors"][pname].get("prereg_temp_joint_curve")
                if not curve:
                    continue
                pref.append(curve[str(cov)]["selective_acc"])
                covp.append(curve[str(cov)]["coverage"])
            if pref:
                entry["prereg_temp_joint_curve"][str(cov)] = {
                    "mean_selective_acc": float(np.mean(pref)),
                    "std_selective_acc": float(np.std(pref, ddof=1)) if len(pref) > 1 else 0.0,
                    "mean_coverage": float(np.mean(covp)),
                }
        # mean AURC
        entry["mean_aurc_selected"] = float(
            np.mean([seed_rows[str(s)]["predictors"][pname]["selected_curve"]["_aurc"] for s in seeds])
        )
        means[pname] = entry
    return means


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
        out = Path(args.out or CODE / f"results/nguyen_protocol/srdr_v2_{args.backbone}_{args.size}.json")
    else:
        seeds = args.seeds or [42]
        out = Path(args.out or CODE / "results/srdr_v2_ours_vitl14_224.json")

    seed_rows = {}
    for seed in seeds:
        print(f"\n=== SRDR-v2 protocol={args.protocol} seed={seed} ===", flush=True)
        if args.protocol == "nguyen":
            names, crops, class_to_crop, x_tr, y_tr, x_va, y_va, x_tg, y_tg = rd2._load_nguyen(
                args.backbone, args.size, seed, device
            )
        else:
            names, crops, class_to_crop, x_tr, y_tr, x_va, y_va, x_tg, y_tg = rd2._load_ours(
                Path(args.ours_features), Path(args.ours_class_map), device
            )
        seed_rows[str(seed)] = run_seed(names, crops, class_to_crop, x_tr, y_tr, x_va, y_va, x_tg, y_tg)

    summary = {
        "method": "SRDR-v2",
        "protocol": args.protocol,
        "backbone": args.backbone if args.protocol == "nguyen" else "vitl14",
        "image_size": args.size if args.protocol == "nguyen" else 224,
        "seeds": seeds,
        "note": (
            "Selective Acc at coverage c = accuracy on top-c fraction ranked by confidence. "
            "Confidence family + temperature chosen on PlantVillage val only. "
            "PlantDoc labels used only for metrics."
        ),
        "per_seed": seed_rows,
        "means": aggregate(seed_rows, seeds),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2))
    print(f"\nWrote {out}", flush=True)
    print("\n=== SUMMARY PlantDoc (rank-based coverage) ===", flush=True)
    for pname, st in summary["means"].items():
        print(
            f"{pname}: force={st['force_mean_acc']:.4f}±{st['force_std_acc']:.4f} "
            f"aurc={st['mean_aurc_selected']:.4f} confs={st['selected_methods']}",
            flush=True,
        )
        for cov in ("0.8", "0.7", "0.6", "0.5"):
            s = st["selected_curve"][cov]
            p = st["prereg_temp_joint_curve"].get(cov, {})
            extra = (
                f" | prereg_joint={p['mean_selective_acc']:.4f}" if p else ""
            )
            print(
                f"  @{cov}: sel_acc={s['mean_selective_acc']:.4f}±{s['std_selective_acc']:.4f} "
                f"cov={s['mean_coverage']:.3f}{extra}",
                flush=True,
            )


if __name__ == "__main__":
    main()
