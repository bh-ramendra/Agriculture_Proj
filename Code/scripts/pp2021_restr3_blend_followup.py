"""PP2021 restricted-3 follow-up on cached features only.

PV apple Acc is saturated (~100%), so Acc cannot select the disease head.
This script selects by PV apple NLL / Brier and searches:
  - C grid for DINO, EffNet, DINO⊕EffNet apple3 heads
  - logit-blend α · DINO_bal + (1-α) · EffNet_bal
  - logit-blend with flat 27-way apple slice
  - probability averaging

Source-only. Goal: mean restr-3 > 61.9%.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, log_loss

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nguyen_protocol_backbones as npb  # noqa: E402
import tomato_within_crop as twc  # noqa: E402
import within_crop_rd2 as rd2  # noqa: E402
from pp2021_restricted3_push import (  # noqa: E402
    PAPER_RESTR3,
    SEEDS,
    apple_mask,
    bank_from_pt,
    class_maps,
    fit_apple3,
    l2_np,
    load_pp_index,
    metrics_full_restr,
    remap_local,
    soft_crop_gate,
    stack_bank,
)

CODE = Path(__file__).resolve().parents[1]
CACHE = CODE / "results/features/nguyen_protocol"
OUT = CODE / "results/nguyen_protocol/pp2021_restricted3_blend.json"
C_GRID = [0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0]
ALPHAS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]


def nll_local(logits, y_local):
    return float(log_loss(y_local, F.softmax(torch.tensor(logits), dim=1).numpy(), labels=[0, 1, 2]))


def eval_seed(seed, vitl_bank, pp_vitl, eff_bank, pp_eff, apple_ids, class_to_crop, apple_crop):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pv, _ = npb._records()
    train, val, _ = npb._split(seed, pv)
    x_tr, y_tr = stack_bank(vitl_bank, train, device)
    x_va, y_va = stack_bank(vitl_bank, val, device)
    e_tr, _ = stack_bank(eff_bank, train, device)
    e_va, _ = stack_bank(eff_bank, val, device)
    x_pp = pp_vitl.to(device=device, dtype=torch.float64)
    e_pp = pp_eff.to(device=device, dtype=torch.float64)
    y_pp = np.array([r["label"] for r in load_pp_index()["records"]], dtype=np.int64)

    tr_m = apple_mask(y_tr, apple_ids)
    va_m = apple_mask(y_va, apple_ids)
    y_tr_a = remap_local(y_tr[tr_m], apple_ids)
    y_va_a = remap_local(y_va[va_m], apple_ids)
    y_va_np = y_va_a.cpu().numpy()

    def fuse(a, b):
        return torch.tensor(
            np.concatenate([l2_np(a.cpu().numpy()), l2_np(b.cpu().numpy())], axis=1),
            device=device,
            dtype=torch.float64,
        )

    f_tr, f_va, f_pp = fuse(x_tr, e_tr), fuse(x_va, e_va), fuse(x_pp, e_pp)

    # flat 27-way apple slice
    n_classes = int(y_tr.max().item()) + 1
    flat_w, flat_b = npb.fit_logistic(x_tr, y_tr, n_classes)
    flat_va = (x_va.double() @ flat_w + flat_b).cpu().numpy()[:, apple_ids]
    flat_pp = (x_pp.double() @ flat_w + flat_b).cpu().numpy()[:, apple_ids]
    gated = soft_crop_gate((x_pp.double() @ flat_w + flat_b).cpu().numpy(), class_to_crop)
    pred_gate = gated.argmax(1)

    candidates = {}

    def register(tag, logits_va, logits_pp, meta=None):
        pred_local = logits_pp.argmax(1)
        pred_restr = apple_ids[pred_local]
        apple_pred_mask = class_to_crop[pred_gate] == apple_crop
        pred_full = pred_gate.copy()
        pred_full[apple_pred_mask] = pred_restr[apple_pred_mask]
        force = metrics_full_restr(pred_full, pred_restr, y_pp, class_to_crop, apple_crop, apple_ids)
        candidates[tag] = {
            "pv_nll": nll_local(logits_va, y_va_np),
            "pv_acc": float(accuracy_score(y_va_np, logits_va.argmax(1))),
            "force": force,
            "meta": meta or {},
        }

    # search specialists
    for tag, tr, va, pp, bal in (
        ("dino_bal", x_tr, x_va, x_pp, True),
        ("dino_raw", x_tr, x_va, x_pp, False),
        ("eff_bal", e_tr, e_va, e_pp, True),
        ("eff_raw", e_tr, e_va, e_pp, False),
        ("fuse_bal", f_tr, f_va, f_pp, True),
        ("fuse_raw", f_tr, f_va, f_pp, False),
    ):
        best = None
        for c in C_GRID:
            w, b = fit_apple3(tr[tr_m], y_tr_a, balanced=bal, c=c)
            lv = (va[va_m].double() @ w + b).cpu().numpy()
            nll = nll_local(lv, y_va_np)
            if best is None or nll < best[0]:
                best = (nll, c, w, b, lv)
        _, c, w, b, lv = best
        lp = (pp.double() @ w + b).cpu().numpy()
        register(f"{tag}_C{c}", lv, lp, {"C": c})
        # stash best heads for blending
        candidates[f"{tag}_C{c}"]["_logits_va"] = lv
        candidates[f"{tag}_C{c}"]["_logits_pp"] = lp

    # retrieve best by NLL for blending
    def best_of(prefix):
        items = [(k, v) for k, v in candidates.items() if k.startswith(prefix) and "_logits_va" in v]
        return min(items, key=lambda kv: kv[1]["pv_nll"])

    dino_k, dino_v = best_of("dino_bal")
    eff_k, eff_v = best_of("eff_bal")
    fuse_k, fuse_v = best_of("fuse_bal")

    # blends
    for a in ALPHAS:
        lv = a * dino_v["_logits_va"] + (1 - a) * eff_v["_logits_va"]
        lp = a * dino_v["_logits_pp"] + (1 - a) * eff_v["_logits_pp"]
        register(f"blend_dino_eff_a{a:.1f}", lv, lp, {"alpha": a, "dino": dino_k, "eff": eff_k})

        lv = a * fuse_v["_logits_va"] + (1 - a) * flat_va[va_m.cpu().numpy()]
        lp = a * fuse_v["_logits_pp"] + (1 - a) * flat_pp
        register(f"blend_fuse_flat_a{a:.1f}", lv, lp, {"alpha": a, "fuse": fuse_k})

        # prob average
        pv = a * F.softmax(torch.tensor(dino_v["_logits_va"]), 1).numpy() + (1 - a) * F.softmax(
            torch.tensor(eff_v["_logits_va"]), 1
        ).numpy()
        pp = a * F.softmax(torch.tensor(dino_v["_logits_pp"]), 1).numpy() + (1 - a) * F.softmax(
            torch.tensor(eff_v["_logits_pp"]), 1
        ).numpy()
        # convert probs to log-probs for scoring interface
        register(f"probmix_dino_eff_a{a:.1f}", np.log(pv + 1e-12), np.log(pp + 1e-12), {"alpha": a})

    register("flat_apple_slice", flat_va[va_m.cpu().numpy()], flat_pp, {})

    # strip private logits
    clean = {}
    for k, v in candidates.items():
        clean[k] = {
            "pv_nll": v["pv_nll"],
            "pv_acc": v["pv_acc"],
            "force": v["force"],
            "meta": v.get("meta", {}),
        }
    # source select by lowest PV NLL
    best_src = min(clean.items(), key=lambda kv: kv[1]["pv_nll"])[0]
    best_pp = max(clean.items(), key=lambda kv: kv[1]["force"]["restricted3_acc"])[0]
    return {
        "predictors": clean,
        "source_selected": best_src,
        "oracle_pp": best_pp,
    }


def main():
    names, _, crops, class_to_crop, apple_crop, apple_ids = class_maps()
    vitl_bank = npb._bank("vitl14", 518)
    pp_vitl = torch.load(CACHE / "pp2021_apple3_vitl14_518.pt", map_location="cpu")["features"]
    eff_bank = bank_from_pt(CACHE / "pv_plantdoc_effnet_b0_224.pt")
    pp_eff = torch.load(CACHE / "pp2021_apple3_effnet_b0_224.pt", map_location="cpu")["features"]

    per_seed = {}
    for seed in SEEDS:
        print(f"=== seed {seed} ===", flush=True)
        row = eval_seed(seed, vitl_bank, pp_vitl, eff_bank, pp_eff, apple_ids, class_to_crop, apple_crop)
        per_seed[str(seed)] = row
        src = row["source_selected"]
        ora = row["oracle_pp"]
        print(
            f"  src={src} restr3={row['predictors'][src]['force']['restricted3_acc']:.4f} "
            f"nll={row['predictors'][src]['pv_nll']:.4f}",
            flush=True,
        )
        print(
            f"  ora={ora} restr3={row['predictors'][ora]['force']['restricted3_acc']:.4f}",
            flush=True,
        )

    # aggregate: for each predictor name present in all seeds
    names_all = sorted(set.intersection(*[set(per_seed[s]["predictors"]) for s in per_seed]))
    means = {}
    for pname in names_all:
        restr = [per_seed[s]["predictors"][pname]["force"]["restricted3_acc"] for s in per_seed]
        nlls = [per_seed[s]["predictors"][pname]["pv_nll"] for s in per_seed]
        means[pname] = {
            "force_restricted3_acc_mean": float(np.mean(restr)),
            "force_restricted3_acc_std": float(np.std(restr, ddof=1)),
            "pv_nll_mean": float(np.mean(nlls)),
            "delta_vs_paper": float(np.mean(restr) - PAPER_RESTR3),
            "beats_paper": bool(np.mean(restr) > PAPER_RESTR3),
        }

    # source protocol: pick predictor with best mean PV NLL
    best_src = min(means.items(), key=lambda kv: kv[1]["pv_nll_mean"])[0]
    best_pp = max(means.items(), key=lambda kv: kv[1]["force_restricted3_acc_mean"])[0]

    # alternate: per-seed source select then average restr3
    src_restr = [
        per_seed[s]["predictors"][per_seed[s]["source_selected"]]["force"]["restricted3_acc"]
        for s in per_seed
    ]

    out = {
        "paper_restricted3": PAPER_RESTR3,
        "per_seed": per_seed,
        "means": means,
        "global_nll_selected": best_src,
        "global_nll_selected_stats": means[best_src],
        "oracle_pp_best": best_pp,
        "oracle_pp_stats": means[best_pp],
        "per_seed_nll_selected_restr3_mean": float(np.mean(src_restr)),
        "per_seed_nll_selected_restr3_std": float(np.std(src_restr, ddof=1)),
        "per_seed_nll_selected_beats": bool(np.mean(src_restr) > PAPER_RESTR3),
    }
    OUT.write_text(json.dumps(out, indent=2))

    print("\n=== TOP by PP restr3 ===", flush=True)
    for pname, st in sorted(means.items(), key=lambda kv: -kv[1]["force_restricted3_acc_mean"])[:12]:
        flag = "BEATS" if st["beats_paper"] else "below"
        print(
            f"  {pname}: {st['force_restricted3_acc_mean']:.4f}±{st['force_restricted3_acc_std']:.4f} "
            f"({flag} {st['delta_vs_paper']:+.4f}) nll={st['pv_nll_mean']:.4f}",
            flush=True,
        )
    print(
        f"\nNLL-selected (global): {best_src} -> {means[best_src]['force_restricted3_acc_mean']:.4f}",
        flush=True,
    )
    print(
        f"Per-seed NLL-selected mean restr3: {np.mean(src_restr):.4f}±{np.std(src_restr, ddof=1):.4f} "
        f"beats={np.mean(src_restr) > PAPER_RESTR3}",
        flush=True,
    )
    print(f"wrote {OUT}", flush=True)


if __name__ == "__main__":
    main()
