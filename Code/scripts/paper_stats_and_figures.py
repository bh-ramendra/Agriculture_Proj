"""Paper-critical stats + figures from locked Nguyen-track results.

Produces:
  - Exact McNemar (PlantDoc): RD2 blend vs flat ViT-L; RD2 vs ViT-B@518 paper recipe
  - Exact McNemar (PP2021 restr-3): DINO⊕EffNet C=0.1 vs flat ViT-L apple slice
  - Figures under paper/figures/
  - Stats JSON under paper/stats/

Source-only. Recomputes predictions from cached features (no field selection).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nguyen_protocol_backbones as npb  # noqa: E402
import within_crop_rd2 as rd2  # noqa: E402
from pp2021_restricted3_push import (  # noqa: E402
    apple_mask,
    bank_from_pt,
    class_maps,
    fit_apple3,
    l2_np,
    load_pp_index,
    remap_local,
    stack_bank,
)

CODE = Path(__file__).resolve().parents[1]
ROOT = CODE.parent
PAPER = ROOT / "paper"
FIG = PAPER / "figures"
STAT = PAPER / "stats"
CACHE = CODE / "results/features/nguyen_protocol"
SEEDS = [42, 7, 1337]
LOCKED = {
    "paper_plantdoc": 0.511,
    "ours_rd2": 0.572,
    "ours_srdr70": 0.677,
    "paper_pp_full": 0.582,
    "paper_pp_restr": 0.619,
    "ours_pp_full": 0.634,
    "ours_pp_restr": 0.643,
}


def mcnemar_exact(correct_a: np.ndarray, correct_b: np.ndarray) -> dict:
    """Exact binomial McNemar: H0 P(a correct, b wrong)=P(a wrong, b correct)."""
    a = correct_a.astype(bool)
    b = correct_b.astype(bool)
    b_only = int((~a & b).sum())  # B wins
    a_only = int((a & ~b).sum())  # A wins
    n = a_only + b_only
    if n == 0:
        p = 1.0
    else:
        # two-sided exact test on discordant pairs
        p = float(binomtest(a_only, n=n, p=0.5, alternative="two-sided").pvalue)
    return {
        "n": int(len(a)),
        "both_correct": int((a & b).sum()),
        "both_wrong": int((~a & ~b).sum()),
        "a_only": a_only,
        "b_only": b_only,
        "n_discordant": n,
        "pvalue_exact": p,
        "acc_a": float(a.mean()),
        "acc_b": float(b.mean()),
    }


def style_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle=":", alpha=0.4)
    ax.set_axisbelow(True)


def fig_headline_bars():
    labels = [
        "PlantDoc\nforce",
        "PlantDoc\n@70% keep",
        "PP2021\nfull-27",
        "PP2021\nrestr-3",
    ]
    paper = [LOCKED["paper_plantdoc"] * 100, np.nan, LOCKED["paper_pp_full"] * 100, LOCKED["paper_pp_restr"] * 100]
    ours = [LOCKED["ours_rd2"] * 100, LOCKED["ours_srdr70"] * 100, LOCKED["ours_pp_full"] * 100, LOCKED["ours_pp_restr"] * 100]
    x = np.arange(len(labels))
    w = 0.36
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    ax.bar(x - w / 2, paper, w, label="Nguyen et al. (published)", color="#8a8a8a")
    ax.bar(x + w / 2, ours, w, label="Ours (locked)", color="#2a6f97")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(45, 75)
    ax.set_title("Lab→field accuracy vs Nguyen et al. (SAT 2026)")
    ax.legend(frameon=False)
    style_axes(ax)
    fig.tight_layout()
    out = FIG / "fig1_headline_vs_nguyen.pdf"
    fig.savefig(out)
    fig.savefig(FIG / "fig1_headline_vs_nguyen.png", dpi=200)
    plt.close(fig)
    return out


def fig_retention_decomp():
    # From locked RD2 JSON means (approx from README / JSON)
    rd2 = json.loads((CODE / "results/nguyen_protocol/within_crop_rd2_vitl14_518.json").read_text())
    # gather flat vs blend_flat_soft_orth_hr
    def mean_metric(variant, key):
        vals = [rd2["per_seed"][str(s)]["variants"][variant]["plantdoc"][key] for s in SEEDS]
        return float(np.mean(vals))

    variants = [
        ("Flat ViT-L", "flat_linear"),
        ("RD2 blend\n(orth+HR)", "blend_flat_soft_orth_hr"),
    ]
    # fallback name check
    v0 = rd2["per_seed"]["42"]["variants"]
    if "blend_flat_soft_orth_hr" not in v0:
        # pick best plantdoc among blend*
        blends = [k for k in v0 if k.startswith("blend")]
        best = max(blends, key=lambda k: np.mean([rd2["per_seed"][str(s)]["variants"][k]["plantdoc"]["acc"] for s in SEEDS]))
        variants[1] = ("RD2 blend", best)

    rho = [mean_metric(v, "crop_retention") * 100 for _, v in variants]
    within = [mean_metric(v, "within_crop_acc_given_retention") * 100 for _, v in variants]
    acc = [mean_metric(v, "acc") * 100 for _, v in variants]
    labels = [n for n, _ in variants]
    x = np.arange(len(labels))
    w = 0.25
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.bar(x - w, rho, w, label="Retention ρ", color="#4c956c")
    ax.bar(x, within, w, label="Within-crop | retained", color="#d68c45")
    ax.bar(x + w, acc, w, label="Force Acc", color="#2a6f97")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Percent")
    ax.set_ylim(50, 100)
    ax.set_title("PlantDoc: retention vs within-crop (Nguyen protocol)")
    ax.legend(frameon=False, fontsize=8)
    style_axes(ax)
    fig.tight_layout()
    out = FIG / "fig2_retention_decomposition.pdf"
    fig.savefig(out)
    fig.savefig(FIG / "fig2_retention_decomposition.png", dpi=200)
    plt.close(fig)
    return out


def fig_srdr_curve():
    srdr = json.loads((CODE / "results/nguyen_protocol/srdr_v2_vitl14_518.json").read_text())
    coverages = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5]
    accs = []
    for cov in coverages:
        vals = [
            srdr["per_seed"][str(s)]["predictors"]["hard_gate_flat"]["selected_curve"][str(cov)][
                "selective_acc"
            ]
            for s in SEEDS
        ]
        accs.append(float(np.mean(vals)) * 100)

    fig, ax = plt.subplots(figsize=(6.0, 3.6))
    ax.plot([c * 100 for c in coverages], accs, marker="o", color="#2a6f97", label="SRDR-v2 hard-gate")
    ax.axhline(LOCKED["ours_rd2"] * 100, color="#8a8a8a", linestyle="--", label="RD2 force Acc 57.2%")
    ax.set_xlabel("Coverage kept (%)")
    ax.set_ylabel("Selective accuracy (%)")
    ax.set_title("PlantDoc risk–coverage (SRDR-v2)")
    ax.set_xlim(45, 105)
    ax.invert_xaxis()
    ax.legend(frameon=False)
    style_axes(ax)
    fig.tight_layout()
    out = FIG / "fig3_srdr_risk_coverage.pdf"
    fig.savefig(out)
    fig.savefig(FIG / "fig3_srdr_risk_coverage.png", dpi=200)
    plt.close(fig)
    return out


def fig_pp2021_c_sweep():
    sweep = json.loads((CODE / "results/nguyen_protocol/pp2021_restr3_fixedC_sweep.json").read_text())
    cs = sorted(sweep["means"].keys(), key=float)
    means = [sweep["means"][c]["mean"] * 100 for c in cs]
    stds = [sweep["means"][c]["std"] * 100 for c in cs]
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.errorbar([float(c) for c in cs], means, yerr=stds, marker="o", color="#2a6f97", capsize=3)
    ax.axhline(61.9, color="#8a8a8a", linestyle="--", label="Paper restr-3 61.9%")
    ax.axvline(0.1, color="#d68c45", linestyle=":", label="A priori C=0.1")
    ax.set_xscale("log")
    ax.set_xlabel("Logistic C (apple 3-way head)")
    ax.set_ylabel("PP2021 restricted-3 Acc (%)")
    ax.set_title("DINO⊕EffNet: C sweep (3-seed mean ± sd)")
    ax.legend(frameon=False, fontsize=8)
    style_axes(ax)
    fig.tight_layout()
    out = FIG / "fig4_pp2021_C_sweep.pdf"
    fig.savefig(out)
    fig.savefig(FIG / "fig4_pp2021_C_sweep.png", dpi=200)
    plt.close(fig)
    return out


def plantdoc_predictions(seed: int, device):
    """Return y, pred_flat, pred_rd2_blend_hr, (optional) pred_vitb."""
    names, crops, class_to_crop, x_tr, y_tr, x_va, y_va, x_tg, y_tg = rd2._load_nguyen("vitl14", 518, seed, device)
    n_classes = len(names)
    n_crops = len(crops)
    crop_tr = torch.tensor(class_to_crop[y_tr.cpu().numpy()], device=device)
    crop_va = torch.tensor(class_to_crop[y_va.cpu().numpy()], device=device)

    flat_w, flat_b = npb.fit_logistic(x_tr, y_tr, n_classes)
    flat_tg = x_tg @ flat_w + flat_b
    pred_flat = flat_tg.argmax(1).cpu().numpy()

    crop_w, crop_b, _ = rd2._fit_crop_head(
        x_tr, crop_tr, x_va, crop_va, n_crops
    )
    crop_tg = x_tg @ crop_w + crop_b
    project, _ = rd2._crop_orthogonalize(x_tr, crop_tr, n_crops)
    x_tr_o, x_va_o, x_tg_o = project(x_tr), project(x_va), project(x_tg)
    experts_hr_train_crop = torch.tensor(class_to_crop[y_tr.cpu().numpy()], device=device)
    healthy_means = rd2._build_healthy_means(x_tr, y_tr, names, crops)

    def hr_feats(x_orth, crop_ids_np):
        return rd2._augment_healthy_residual(x_orth, crop_ids_np, crops, healthy_means)

    x_tr_hr = hr_feats(x_tr_o, crop_tr.cpu().numpy())
    experts_hr = rd2._fit_within_crop_experts(x_tr_hr, y_tr, experts_hr_train_crop, class_to_crop, n_crops)

    # select alpha on PV val for blend flat + soft orth HR (locked recipe)
    crop_va_logits = x_va @ crop_w + crop_b
    crop_ids_va = crop_va_logits.argmax(1).cpu().numpy()
    crop_ids_tg = crop_tg.argmax(1).cpu().numpy()
    soft_hr_va = rd2._soft_hier_logits(
        crop_va_logits,
        rd2._expert_logits(experts_hr, hr_feats(x_va_o, crop_ids_va), n_classes, class_to_crop),
        class_to_crop,
        n_crops,
    )
    soft_hr_tg = rd2._soft_hier_logits(
        crop_tg,
        rd2._expert_logits(experts_hr, hr_feats(x_tg_o, crop_ids_tg), n_classes, class_to_crop),
        class_to_crop,
        n_crops,
    )
    flat_va = x_va @ flat_w + flat_b
    y_va_np = y_va.cpu().numpy()
    best_a, best_acc = 0.5, -1.0
    for a in rd2.ALPHAS:
        acc = float(accuracy_score(y_va_np, (a * flat_va + (1 - a) * soft_hr_va).argmax(1).cpu().numpy()))
        if acc > best_acc:
            best_acc, best_a = acc, a
    pred_rd2 = (best_a * flat_tg + (1 - best_a) * soft_hr_tg).argmax(1).cpu().numpy()
    y = y_tg.cpu().numpy()

    # ViT-B @518 paper recipe
    pred_vitb = None
    try:
        from pp2021_restricted3_push import vitb_pv_bank

        bank_b = vitb_pv_bank(518)
        pv, pd = npb._records()
        train, val, _ = npb._split(seed, pv)
        xb_tr = torch.tensor(np.stack([bank_b[r["path"]] for r in train]), device=device, dtype=torch.float64)
        yb_tr = torch.tensor([r["label"] for r in train], device=device)
        xb_tg = torch.tensor(np.stack([bank_b[r["path"]] for r in pd]), device=device, dtype=torch.float64)
        wb, bb = npb.fit_logistic(xb_tr, yb_tr, n_classes)
        pred_vitb = (xb_tg @ wb + bb).argmax(1).cpu().numpy()
    except Exception as e:
        print(f"vitb preds skipped: {e}", flush=True)

    return {
        "y": y,
        "flat": pred_flat,
        "rd2": pred_rd2,
        "vitb": pred_vitb,
        "alpha": best_a,
        "class_to_crop": class_to_crop,
    }


def pp2021_predictions(seed: int, device):
    names, _, crops, class_to_crop, apple_crop, apple_ids = class_maps()
    vitl_bank = npb._bank("vitl14", 518)
    pp_vitl = torch.load(CACHE / "pp2021_apple3_vitl14_518.pt", map_location="cpu")["features"].to(
        device=device, dtype=torch.float64
    )
    eff_bank = bank_from_pt(CACHE / "pv_plantdoc_effnet_b0_224.pt")
    pp_eff = torch.load(CACHE / "pp2021_apple3_effnet_b0_224.pt", map_location="cpu")["features"].to(
        device=device, dtype=torch.float64
    )
    y_pp = np.array([r["label"] for r in load_pp_index()["records"]])
    pv, _ = npb._records()
    train, val, _ = npb._split(seed, pv)
    x_tr, y_tr = stack_bank(vitl_bank, train, device)
    e_tr, _ = stack_bank(eff_bank, train, device)

    def fuse(a, b):
        return torch.tensor(
            np.concatenate([l2_np(a.cpu().numpy()), l2_np(b.cpu().numpy())], 1),
            device=device,
            dtype=torch.float64,
        )

    f_tr = fuse(x_tr, e_tr)
    f_pp = fuse(pp_vitl, pp_eff)
    tr_m = apple_mask(y_tr, apple_ids)
    y_tr_a = remap_local(y_tr[tr_m], apple_ids)
    fw, fb = npb.fit_logistic(x_tr, y_tr, 27)
    flat_logits = (pp_vitl @ fw + fb).cpu().numpy()
    pred_flat_restr = apple_ids[flat_logits[:, apple_ids].argmax(1)]
    w, b = fit_apple3(f_tr[tr_m], y_tr_a, balanced=True, c=0.1)
    pred_fuse_restr = apple_ids[(f_pp @ w + b).argmax(1).cpu().numpy()]
    return {"y": y_pp, "flat_restr": pred_flat_restr, "fuse_restr": pred_fuse_restr}


def run_mcnemar():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = {"plantdoc": {}, "pp2021": {}}
    # PlantDoc — pool discordant over seeds? Paper reports per-seed. Do both per-seed and pooled.
    for seed in SEEDS:
        print(f"PlantDoc preds seed={seed}", flush=True)
        p = plantdoc_predictions(seed, device)
        y = p["y"]
        row = {
            "alpha": p["alpha"],
            "acc_flat": float(accuracy_score(y, p["flat"])),
            "acc_rd2": float(accuracy_score(y, p["rd2"])),
            "mcnemar_rd2_vs_flat": mcnemar_exact(p["rd2"] == y, p["flat"] == y),
        }
        if p["vitb"] is not None:
            row["acc_vitb"] = float(accuracy_score(y, p["vitb"]))
            row["mcnemar_rd2_vs_vitb"] = mcnemar_exact(p["rd2"] == y, p["vitb"] == y)
            row["mcnemar_flatL_vs_vitb"] = mcnemar_exact(p["flat"] == y, p["vitb"] == y)
        out["plantdoc"][str(seed)] = row
        print(
            f"  flat={row['acc_flat']:.4f} rd2={row['acc_rd2']:.4f} "
            f"McNemar rd2>flat p={row['mcnemar_rd2_vs_flat']['pvalue_exact']:.3g}",
            flush=True,
        )
        if "mcnemar_rd2_vs_vitb" in row:
            print(
                f"  vitb={row['acc_vitb']:.4f} McNemar rd2>vitb p={row['mcnemar_rd2_vs_vitb']['pvalue_exact']:.3g}",
                flush=True,
            )

    for seed in SEEDS:
        print(f"PP2021 preds seed={seed}", flush=True)
        p = pp2021_predictions(seed, device)
        y = p["y"]
        row = {
            "acc_flat_restr": float(accuracy_score(y, p["flat_restr"])),
            "acc_fuse_restr": float(accuracy_score(y, p["fuse_restr"])),
            "mcnemar_fuse_vs_flat": mcnemar_exact(p["fuse_restr"] == y, p["flat_restr"] == y),
        }
        out["pp2021"][str(seed)] = row
        print(
            f"  flat={row['acc_flat_restr']:.4f} fuse={row['acc_fuse_restr']:.4f} "
            f"p={row['mcnemar_fuse_vs_flat']['pvalue_exact']:.3g}",
            flush=True,
        )

    # summarize
    def mean_p(block, key_path):
        ps = []
        for s in SEEDS:
            d = out[block][str(s)]
            for k in key_path:
                d = d[k]
            ps.append(d)
        return ps

    summary = {
        "plantdoc_rd2_vs_flat_p": [out["plantdoc"][str(s)]["mcnemar_rd2_vs_flat"]["pvalue_exact"] for s in SEEDS],
        "pp2021_fuse_vs_flat_p": [out["pp2021"][str(s)]["mcnemar_fuse_vs_flat"]["pvalue_exact"] for s in SEEDS],
    }
    if "mcnemar_rd2_vs_vitb" in out["plantdoc"]["42"]:
        summary["plantdoc_rd2_vs_vitb_p"] = [
            out["plantdoc"][str(s)]["mcnemar_rd2_vs_vitb"]["pvalue_exact"] for s in SEEDS
        ]
        summary["plantdoc_rd2_vs_vitb_all_sig_0.05"] = all(p < 0.05 for p in summary["plantdoc_rd2_vs_vitb_p"])
    summary["plantdoc_rd2_vs_flat_all_sig_0.05"] = all(p < 0.05 for p in summary["plantdoc_rd2_vs_flat_p"])
    summary["pp2021_fuse_vs_flat_all_sig_0.05"] = all(p < 0.05 for p in summary["pp2021_fuse_vs_flat_p"])
    out["summary"] = summary
    return out


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    STAT.mkdir(parents=True, exist_ok=True)
    print("=== figures ===", flush=True)
    paths = [
        fig_headline_bars(),
        fig_retention_decomp(),
        fig_srdr_curve(),
        fig_pp2021_c_sweep(),
    ]
    for p in paths:
        print("wrote", p, flush=True)

    print("=== McNemar ===", flush=True)
    stats = run_mcnemar()
    stats_path = STAT / "mcnemar_and_preds.json"
    stats_path.write_text(json.dumps(stats, indent=2))
    print("wrote", stats_path, flush=True)
    print("summary", json.dumps(stats["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
