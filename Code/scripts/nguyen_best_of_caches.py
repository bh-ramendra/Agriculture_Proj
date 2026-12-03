"""Best-of-cache experiments on the Nguyen protocol, no new backbone encoding.

Uses already-cached features only:
  - dinov2 vitl14 @224 and @518
  - dinov2 vitb14 @224
  - clip vitl14 / vitb16 @224

Heads / fusions (all selected on PlantVillage val only):
  - linear probe (sklearn-equivalent GPU L-BFGS)
  - hybrid = 0.5 * linear_logits + 0.5 * prototype_logits (K in {1,2,4})
  - late weighted fusion of any two linear probes (alpha grid)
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

ALPHAS = [0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0]
K_LIST = [1, 2, 4]


def _bank(name: str) -> dict[str, np.ndarray]:
    if name == "dinov2_vitb14_224":
        return npb._bank("vitb14", 224)
    if name == "dinov2_vitl14_224":
        return npb._bank("vitl14", 224)
    if name == "dinov2_vitl14_518":
        return npb._bank("vitl14", 518)
    obj = torch.load(npb.CACHE / f"{name}.pt", map_location="cpu")
    # clip caches are named clip_vitl14_224.pt
    return dict(zip(obj["paths"], obj["features"].numpy()))


def _stack(bank, rows, device):
    return torch.tensor(np.stack([bank[r["path"]] for r in rows]), device=device, dtype=torch.float64)


def _scores(logits, y, class_to_crop):
    pred = logits.argmax(1)
    return {
        "acc": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "crop_retention": float((class_to_crop[pred] == class_to_crop[y]).mean()),
    }


def _prototype_logits(x_tr, y_tr, x, n_classes, k, temperature=0.07):
    # x already float64 on device; L2-normalize
    x_tr_n = F.normalize(x_tr.float(), dim=1)
    x_n = F.normalize(x.float(), dim=1)
    protos = []
    for c in range(n_classes):
        xc = x_tr_n[y_tr == c]
        if len(xc) == 0:
            protos.append(torch.zeros(k, x_tr_n.shape[1], device=x.device))
            continue
        if k == 1 or len(xc) < k:
            protos.append(F.normalize(xc.mean(0, keepdim=True).expand(k, -1), dim=1))
            continue
        # k-means, few iters
        centers = xc[torch.randperm(len(xc), device=xc.device)[:k]].clone()
        for _ in range(15):
            dist = torch.cdist(xc, centers)
            assign = dist.argmin(1)
            for j in range(k):
                members = xc[assign == j]
                if len(members):
                    centers[j] = F.normalize(members.mean(0), dim=0)
        protos.append(centers)
    P = torch.stack(protos)  # C, K, D
    # logit_c = mean_k <x, p_ck> / tau
    sim = torch.einsum("nd,ckd->nck", x_n, P).mean(2) / temperature
    return sim.double()


def fit_linear_and_hybrid(x_tr, y_tr, x_va, y_va, x_tg, y_tg, n_classes, class_to_crop):
    weight, bias = npb.fit_logistic(x_tr, y_tr, n_classes)
    out = {"linear": {}, "hybrid": {}}
    for split, x, y in (("pv_val", x_va, y_va), ("plantdoc", x_tg, y_tg)):
        lin = (x @ weight + bias).cpu().numpy()
        out["linear"][split] = _scores(lin, y.cpu().numpy(), class_to_crop)
        out["linear"][f"{split}_logits"] = lin
    best_k, best_va = None, -1.0
    hybrids = {}
    for k in K_LIST:
        proto_va = _prototype_logits(x_tr, y_tr, x_va, n_classes, k).cpu().numpy()
        proto_tg = _prototype_logits(x_tr, y_tr, x_tg, n_classes, k).cpu().numpy()
        hyb_va = 0.5 * out["linear"]["pv_val_logits"] + 0.5 * proto_va
        hyb_tg = 0.5 * out["linear"]["plantdoc_logits"] + 0.5 * proto_tg
        va = _scores(hyb_va, y_va.cpu().numpy(), class_to_crop)
        tg = _scores(hyb_tg, y_tg.cpu().numpy(), class_to_crop)
        hybrids[k] = {"pv_val": va, "plantdoc": tg}
        if va["acc"] > best_va:
            best_va, best_k = va["acc"], k
    out["hybrid"] = {"selected_k": best_k, **hybrids[best_k], "by_k": hybrids}
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 7, 1337])
    parser.add_argument("--out", default=str(npb.CODE / "results/nguyen_protocol/best_of_caches.json"))
    args = parser.parse_args()

    banks_needed = {
        "dinov2_vitl14_518": "dinov2_vitl14_518",
        "dinov2_vitl14_224": "dinov2_vitl14_224",
        "dinov2_vitb14_224": "dinov2_vitb14_224",
        "clip_vitl14_224": "clip_vitl14_224",
        "clip_vitb16_224": "clip_vitb16_224",
    }
    banks = {k: _bank(v) for k, v in banks_needed.items()}
    names = [c["name"] for c in npb.load_class_map(npb.CLASS_MAP)["classes"]]
    crops = sorted({n.split("_")[0] for n in names})
    class_to_crop = np.array([crops.index(n.split("_")[0]) for n in names])
    pv, pd = npb._records()
    device = torch.device("cuda")
    y_tg_np = np.array([r["label"] for r in pd])

    fusion_pairs = [
        ("dinov2_vitl14_518", "dinov2_vitl14_224"),
        ("dinov2_vitl14_518", "dinov2_vitb14_224"),
        ("dinov2_vitl14_518", "clip_vitb16_224"),
        ("dinov2_vitl14_518", "clip_vitl14_224"),
        ("dinov2_vitl14_224", "clip_vitb16_224"),
    ]

    summary = {"seeds": {}, "methods": {}}
    for seed in args.seeds:
        train, val, _ = npb._split(seed, pv)
        y_tr = torch.tensor([r["label"] for r in train], device=device)
        y_va = torch.tensor([r["label"] for r in val], device=device)
        y_tg = torch.tensor(y_tg_np, device=device)
        row = {"singles": {}}
        logits = {}
        for name in banks:
            x_tr = _stack(banks[name], train, device)
            x_va = _stack(banks[name], val, device)
            x_tg = _stack(banks[name], pd, device)
            fitted = fit_linear_and_hybrid(x_tr, y_tr, x_va, y_va, x_tg, y_tg, len(names), class_to_crop)
            row["singles"][name] = {
                "linear": {s: fitted["linear"][s] for s in ("pv_val", "plantdoc")},
                "hybrid": {
                    "selected_k": fitted["hybrid"]["selected_k"],
                    "pv_val": fitted["hybrid"]["pv_val"],
                    "plantdoc": fitted["hybrid"]["plantdoc"],
                },
            }
            logits[name] = {
                "pv_val": fitted["linear"]["pv_val_logits"],
                "plantdoc": fitted["linear"]["plantdoc_logits"],
            }
            print(
                f"seed {seed} {name}: linear={fitted['linear']['plantdoc']['acc']:.4f} "
                f"hybrid_k{fitted['hybrid']['selected_k']}={fitted['hybrid']['plantdoc']['acc']:.4f}",
                flush=True,
            )
        row["fusions"] = {}
        for a, b in fusion_pairs:
            grid = {}
            for alpha in ALPHAS:
                va = _scores(
                    alpha * logits[a]["pv_val"] + (1 - alpha) * logits[b]["pv_val"],
                    y_va.cpu().numpy(),
                    class_to_crop,
                )
                tg = _scores(
                    alpha * logits[a]["plantdoc"] + (1 - alpha) * logits[b]["plantdoc"],
                    y_tg_np,
                    class_to_crop,
                )
                grid[str(alpha)] = {"pv_val": va, "plantdoc": tg}
            best = max(ALPHAS, key=lambda al: grid[str(al)]["pv_val"]["acc"])
            row["fusions"][f"{a}+{b}"] = {
                "selected_alpha": best,
                "late_weighted": grid[str(best)],
                "late_avg": grid["0.5"],
            }
            print(
                f"seed {seed} fuse {a}+{b}: avg={grid['0.5']['plantdoc']['acc']:.4f} "
                f"w(a={best})={grid[str(best)]['plantdoc']['acc']:.4f}",
                flush=True,
            )
        summary["seeds"][str(seed)] = row

    def mean_std(vals):
        return float(np.mean(vals)), float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0

    def collect(getter):
        stats = {}
        for metric in ("acc", "macro_f1", "crop_retention"):
            vals = [getter(s)[metric] for s in args.seeds]
            stats[f"plantdoc_{metric}_mean"], stats[f"plantdoc_{metric}_std"] = mean_std(vals)
        return stats

    for name in banks:
        summary["methods"][f"linear_{name}"] = collect(
            lambda s, n=name: summary["seeds"][str(s)]["singles"][n]["linear"]["plantdoc"]
        )
        summary["methods"][f"hybrid_{name}"] = collect(
            lambda s, n=name: summary["seeds"][str(s)]["singles"][n]["hybrid"]["plantdoc"]
        )
    for a, b in fusion_pairs:
        key = f"{a}+{b}"
        summary["methods"][f"late_avg_{key}"] = collect(
            lambda s, k=key: summary["seeds"][str(s)]["fusions"][k]["late_avg"]["plantdoc"]
        )
        summary["methods"][f"late_weighted_{key}"] = collect(
            lambda s, k=key: summary["seeds"][str(s)]["fusions"][k]["late_weighted"]["plantdoc"]
        )

    ranked = sorted(
        summary["methods"].items(),
        key=lambda kv: kv[1]["plantdoc_acc_mean"],
        reverse=True,
    )
    print("\n=== RANKED by PlantDoc accuracy ===")
    for name, stats in ranked:
        print(
            f"{stats['plantdoc_acc_mean']:.4f}±{stats['plantdoc_acc_std']:.4f}  "
            f"f1={stats['plantdoc_macro_f1_mean']:.4f}  {name}"
        )
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(summary, indent=2))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
