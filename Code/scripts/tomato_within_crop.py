"""Tomato within-crop specialist on top of RD2 / flat routing (source-only).

Audit (ViT-L@518, paper protocol, seed 42): tomato is ~69/236 PlantDoc images,
overall tomato acc ~36%, within-tomato|retention ~38%. Dominant attractors are
Tomato_Septoria_spot and Tomato_Late_blight. Crop retention for tomato is already
high (~94%), so RD2-style routing cannot fix this — need a tomato disease head.

Methods (PlantVillage val selects everything):
  - tomato logistic (raw / balanced / healthy-residual / orth+HR)
  - multi-prototype hybrid on tomato
  - confusion-pair margin refinement (top PV-val confusions)
  - small MLP tomato head
  - optional salient (cls+mean+salient) features if a cache is provided

Inference: keep non-tomato predictions from a base router (flat or RD2-like
hard crop-gate on flat); when predicted crop is tomato, replace with specialist.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nguyen_protocol_backbones as npb  # noqa: E402
import within_crop_rd2 as rd2  # noqa: E402

CODE = Path(__file__).resolve().parents[1]
ALPHAS = [0.0, 0.25, 0.5, 0.75, 1.0]


def fit_logistic_weighted(x, y, num_classes, sample_weight=None, c: float = 1.0, max_iter: int = 3000):
    x = x.double()
    weight = torch.zeros(x.shape[1], num_classes, dtype=torch.float64, device=x.device, requires_grad=True)
    bias = torch.zeros(num_classes, dtype=torch.float64, device=x.device, requires_grad=True)
    if sample_weight is None:
        sw = torch.ones(x.shape[0], dtype=torch.float64, device=x.device)
    else:
        sw = sample_weight.to(device=x.device, dtype=torch.float64)
        sw = sw * (sw.numel() / sw.sum().clamp_min(1e-12))
    opt = torch.optim.LBFGS(
        [weight, bias],
        lr=1.0,
        max_iter=max_iter,
        history_size=10,
        tolerance_grad=1e-4,
        tolerance_change=1e-12,
        line_search_fn="strong_wolfe",
    )

    def closure():
        opt.zero_grad()
        logits = x @ weight + bias
        per = F.cross_entropy(logits, y, reduction="none")
        loss = (per * sw).sum() + weight.pow(2).sum() / (2.0 * c)
        loss.backward()
        return loss

    opt.step(closure)
    return weight.detach(), bias.detach()


def _inv_freq_weights(y, n_classes):
    counts = torch.bincount(y, minlength=n_classes).double().clamp_min(1)
    w = counts.sum() / (n_classes * counts)
    return w[y]


def _prototype_logits(x_tr, y_tr, x, n_classes, k=2, temperature=0.07):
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
        centers = xc[torch.randperm(len(xc), device=xc.device)[:k]].clone()
        for _ in range(20):
            assign = torch.cdist(xc, centers).argmin(1)
            for j in range(k):
                members = xc[assign == j]
                if len(members):
                    centers[j] = F.normalize(members.mean(0), dim=0)
        protos.append(centers)
    P = torch.stack(protos)
    return torch.einsum("nd,ckd->nck", x_n, P).mean(2).double() / temperature


def _fit_mlp(x_tr, y_tr, x_va, y_va, n_classes, seed=0, epochs=80, hidden=256):
    torch.manual_seed(seed)
    device = x_tr.device
    mean = x_tr.mean(0, keepdim=True)
    std = x_tr.std(0, keepdim=True).clamp_min(1e-6)
    xt = ((x_tr - mean) / std).float()
    xv = ((x_va - mean) / std).float()
    model = torch.nn.Sequential(
        torch.nn.Linear(xt.shape[1], hidden),
        torch.nn.ReLU(),
        torch.nn.Dropout(0.2),
        torch.nn.Linear(hidden, n_classes),
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    counts = torch.bincount(y_tr, minlength=n_classes).float().clamp_min(1)
    cw = (counts.sum() / (n_classes * counts)).to(device)
    best_acc, best = -1.0, None
    y_tr_i, y_va_i = y_tr.long(), y_va.long()
    for _ in range(epochs):
        model.train()
        order = torch.randperm(len(y_tr_i), device=device)
        for s in range(0, len(order), 512):
            idx = order[s : s + 512]
            loss = F.cross_entropy(model(xt[idx]), y_tr_i[idx], weight=cw)
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            acc = float((model(xv).argmax(1) == y_va_i).float().mean().cpu())
        if acc >= best_acc:
            best_acc = acc
            best = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best)
    model.eval()

    def logits(x):
        with torch.no_grad():
            z = ((x - mean) / std).float()
            return model(z).double()

    return logits, best_acc


def _tomato_pack(names, crops, class_to_crop):
    tomato_crop = crops.index("Tomato") if "Tomato" in crops else crops.index("tomato")
    members = np.where(class_to_crop == tomato_crop)[0]
    local = {int(g): i for i, g in enumerate(members)}
    return tomato_crop, members, local


def _scores_full(pred, y, class_to_crop, tomato_crop, members):
    out = rd2._scores(pred, y, class_to_crop)
    m = class_to_crop[y] == tomato_crop
    if m.any():
        out["tomato_acc"] = float(accuracy_score(y[m], pred[m]))
        out["tomato_macro_f1"] = float(f1_score(y[m], pred[m], labels=members, average="macro", zero_division=0))
        ret = m & (class_to_crop[pred] == tomato_crop)
        out["tomato_within_given_ret"] = float(accuracy_score(y[ret], pred[ret])) if ret.any() else 0.0
        out["n_tomato"] = int(m.sum())
    else:
        out["tomato_acc"] = out["tomato_macro_f1"] = out["tomato_within_given_ret"] = 0.0
        out["n_tomato"] = 0
    return out


def _healthy_residual(x, y_or_crop_ids, healthy_vec):
    if healthy_vec is None:
        return torch.cat([x, torch.zeros_like(x)], 1)
    return torch.cat([x, x - healthy_vec], 1)


def run_seed(names, crops, class_to_crop, x_tr, y_tr, x_va, y_va, x_tg, y_tg, salient=None, seed=42):
    n_classes = len(names)
    tomato_crop, members, local_map = _tomato_pack(names, crops, class_to_crop)
    n_tom = len(members)
    device = x_tr.device

    crop_tr = torch.tensor(class_to_crop[y_tr.cpu().numpy()], device=device)
    crop_va = torch.tensor(class_to_crop[y_va.cpu().numpy()], device=device)

    # Base flat + crop head (RD2 hard-gate flat is a strong router)
    flat_w, flat_b = npb.fit_logistic(x_tr, y_tr, n_classes)
    crop_w, crop_b, _ = rd2._fit_crop_head(x_tr, crop_tr, x_va, crop_va, len(crops))
    flat = {"va": x_va @ flat_w + flat_b, "tg": x_tg @ flat_w + flat_b}
    crop_logits = {"va": x_va @ crop_w + crop_b, "tg": x_tg @ crop_w + crop_b}

    def hard_gate(dlogits, clogits):
        return rd2._hard_hier_pred(clogits, dlogits, class_to_crop)

    base_pred = {
        "va": hard_gate(flat["va"], crop_logits["va"]),
        "tg": hard_gate(flat["tg"], crop_logits["tg"]),
    }

    # Tomato subset (GT crop for training specialists)
    tr_m = crop_tr == tomato_crop
    va_m = crop_va == tomato_crop
    y_tr_t = torch.tensor([local_map[int(v)] for v in y_tr[tr_m].cpu().tolist()], device=device)
    y_va_t = torch.tensor([local_map[int(v)] for v in y_va[va_m].cpu().tolist()], device=device)
    x_tr_t, x_va_t, x_tg_all = x_tr[tr_m], x_va[va_m], x_tg

    # Orth + healthy residual features for tomato
    project, rank = rd2._crop_orthogonalize(x_tr, crop_tr, len(crops))
    x_tr_o, x_va_o, x_tg_o = project(x_tr), project(x_va), project(x_tg)
    hid = rd2._healthy_class_id(names, "Tomato" if "Tomato" in crops else "tomato")
    healthy_vec = x_tr[y_tr == hid].mean(0) if hid is not None and (y_tr == hid).any() else None

    healthy_orth = None
    if healthy_vec is not None:
        healthy_orth = project(healthy_vec.unsqueeze(0)).squeeze(0)

    # Each entry: (train_tomato_feats, full_val_feats, full_test_feats)
    feat_sets = {
        "raw": (x_tr_t, x_va, x_tg_all),
        "raw_hr": (
            _healthy_residual(x_tr_t, None, healthy_vec),
            _healthy_residual(x_va, None, healthy_vec),
            _healthy_residual(x_tg_all, None, healthy_vec),
        ),
        "orth": (x_tr_o[tr_m], x_va_o, x_tg_o),
        "orth_hr": (
            _healthy_residual(x_tr_o[tr_m], None, healthy_orth),
            _healthy_residual(x_va_o, None, healthy_orth),
            _healthy_residual(x_tg_o, None, healthy_orth),
        ),
    }
    if salient is not None:
        s_tr, s_va, s_tg = [t.to(device=device, dtype=torch.float64) for t in salient]
        feat_sets["salient"] = (s_tr[tr_m], s_va, s_tg)

    specialists = {}

    def map_local_logits_to_global(local_logits):
        out = local_logits.new_full((local_logits.shape[0], n_classes), -1e9)
        for j, g in enumerate(members):
            out[:, int(g)] = local_logits[:, j]
        return out

    # --- logistic variants ---
    for fname, (tr_f, va_f, tg_f) in feat_sets.items():
        tr_f = tr_f.to(device=device, dtype=torch.float64)
        va_f = va_f.to(device=device, dtype=torch.float64)
        tg_f = tg_f.to(device=device, dtype=torch.float64)

        w, b = fit_logistic_weighted(tr_f, y_tr_t, n_tom)
        specialists[f"tom_lin_{fname}"] = {
            "va": map_local_logits_to_global(va_f @ w + b),
            "tg": map_local_logits_to_global(tg_f @ w + b),
        }
        sw = _inv_freq_weights(y_tr_t, n_tom)
        wb, bb = fit_logistic_weighted(tr_f, y_tr_t, n_tom, sample_weight=sw)
        specialists[f"tom_bal_{fname}"] = {
            "va": map_local_logits_to_global(va_f @ wb + bb),
            "tg": map_local_logits_to_global(tg_f @ wb + bb),
        }
        for k in (1, 2, 4):
            proto_va = _prototype_logits(tr_f, y_tr_t, va_f, n_tom, k=k)
            proto_tg = _prototype_logits(tr_f, y_tr_t, tg_f, n_tom, k=k)
            hyb_va = 0.5 * (va_f @ w + b) + 0.5 * proto_va
            hyb_tg = 0.5 * (tg_f @ w + b) + 0.5 * proto_tg
            specialists[f"tom_hyb_k{k}_{fname}"] = {
                "va": map_local_logits_to_global(hyb_va),
                "tg": map_local_logits_to_global(hyb_tg),
            }

    for fname in ("raw", "orth_hr", "raw_hr"):
        tr_f, va_f, tg_f = feat_sets[fname]
        tr_f = tr_f.to(device=device, dtype=torch.float64)
        va_f = va_f.to(device=device, dtype=torch.float64)
        tg_f = tg_f.to(device=device, dtype=torch.float64)
        # MLP early-stop uses tomato-only val rows
        logits_fn, _ = _fit_mlp(tr_f, y_tr_t, va_f[va_m], y_va_t, n_tom, seed=seed)
        specialists[f"tom_mlp_{fname}"] = {
            "va": map_local_logits_to_global(logits_fn(va_f)),
            "tg": map_local_logits_to_global(logits_fn(tg_f)),
        }

    # Confusion-aware reweight from PV-val tomato confusions of balanced raw head
    bal = specialists["tom_bal_raw"]
    va_tom_logits = bal["va"][va_m][:, members]
    pred_local = va_tom_logits.argmax(1).cpu().numpy()
    cm = confusion_matrix(y_va_t.cpu().numpy(), pred_local, labels=list(range(n_tom)))
    # pair weights: upweight samples of classes that confuse into attractors
    attractor = cm.sum(0).argmax()
    pair_w = torch.ones(tr_m.sum(), dtype=torch.float64, device=device)
    # also build from train self-fit errors via quick model
    w_tmp, b_tmp = fit_logistic_weighted(x_tr_t, y_tr_t, n_tom)
    train_pred = (x_tr_t @ w_tmp + b_tmp).argmax(1)
    hard = train_pred != y_tr_t
    pair_w = pair_w + hard.double()
    # upweight bacterial/mold/mosaic/healthy which collapse into septoria/late blight
    fragile = []
    for name in ("Bacterial", "Mold", "mosaic", "healthy", "Early"):
        for i, g in enumerate(members):
            if name.lower() in names[int(g)].lower():
                fragile.append(i)
    for i, yl in enumerate(y_tr_t.tolist()):
        if yl in fragile:
            pair_w[i] = pair_w[i] + 1.5
    wh, bh = fit_logistic_weighted(x_tr_t, y_tr_t, n_tom, sample_weight=pair_w)
    specialists["tom_confweight_raw"] = {
        "va": map_local_logits_to_global(x_va @ wh + bh),
        "tg": map_local_logits_to_global(x_tg_all @ wh + bh),
    }

    # Pairwise logit correction for top confusion pairs on tomato val of bal_raw
    pairs = []
    for i in range(n_tom):
        for j in range(n_tom):
            if i != j and cm[i, j] > 0:
                pairs.append((int(cm[i, j]), i, j))
    pairs = sorted(pairs, reverse=True)[:6]
    pair_models = []
    for _, i, j in pairs:
        sel = (y_tr_t == i) | (y_tr_t == j)
        if sel.sum() < 8:
            continue
        y_bin = (y_tr_t[sel] == j).long()  # 0->i, 1->j
        # 2-class logistic on raw tomato features
        wb2, bb2 = fit_logistic_weighted(x_tr_t[sel], y_bin, 2)
        pair_models.append((i, j, wb2, bb2))

    def apply_pairwise(base_local_logits, x):
        logits = base_local_logits.clone()
        for i, j, wb2, bb2 in pair_models:
            bin_log = x @ wb2 + bb2
            # replace relative preference between i and j
            prefer_j = bin_log[:, 1] > bin_log[:, 0]
            # only flip when current argmax in {i,j}
            cur = logits.argmax(1)
            mask = (cur == i) | (cur == j)
            # set winner higher
            for n in range(logits.shape[0]):
                if not mask[n]:
                    continue
                if prefer_j[n]:
                    logits[n, j] = torch.maximum(logits[n, j], logits[n, i] + 1.0)
                else:
                    logits[n, i] = torch.maximum(logits[n, i], logits[n, j] + 1.0)
        return logits

    base_va = x_va @ wh + bh
    base_tg = x_tg_all @ wh + bh
    specialists["tom_pairwise_conf"] = {
        "va": map_local_logits_to_global(apply_pairwise(base_va, x_va)),
        "tg": map_local_logits_to_global(apply_pairwise(base_tg, x_tg_all)),
    }

    # Blend RD2-like soft orth HR for tomato only into base — use tom_bal_orth_hr
    # Apply specialists: replace tomato predictions when crop_pred == tomato
    variants = {}
    y_va_np, y_tg_np = y_va.cpu().numpy(), y_tg.cpu().numpy()

    # baselines
    for split, pred, y in (("pv_val", base_pred["va"], y_va_np), ("plantdoc", base_pred["tg"], y_tg_np)):
        variants.setdefault("base_hard_gate_flat", {})[split] = _scores_full(
            pred, y, class_to_crop, tomato_crop, members
        )
    flat_pred = {"va": flat["va"].argmax(1).cpu().numpy(), "tg": flat["tg"].argmax(1).cpu().numpy()}
    for split, pred, y in (("pv_val", flat_pred["va"], y_va_np), ("plantdoc", flat_pred["tg"], y_tg_np)):
        variants.setdefault("flat_linear", {})[split] = _scores_full(pred, y, class_to_crop, tomato_crop, members)

    def apply_specialist(base_split_pred, clogits, tom_logits, alpha=1.0, flat_logits=None):
        """When predicted crop is tomato, rescore with specialist (optional mix with flat)."""
        crop_id = clogits.argmax(1).cpu().numpy()
        pred = base_split_pred.copy()
        tom_mask = crop_id == tomato_crop
        if not tom_mask.any():
            return pred
        if flat_logits is None or alpha >= 1.0 - 1e-9:
            local = tom_logits[tom_mask][:, members]
            pred[tom_mask] = members[local.argmax(1).cpu().numpy()]
            return pred
        mixed = (alpha * tom_logits[tom_mask] + (1.0 - alpha) * flat_logits[tom_mask]).cpu().numpy()
        allowed = np.full(mixed.shape, -1e30, dtype=np.float64)
        allowed[:, members] = mixed[:, members]
        pred[tom_mask] = allowed.argmax(1)
        return pred

    mix_names = {
        "tom_bal_raw",
        "tom_bal_orth_hr",
        "tom_confweight_raw",
        "tom_hyb_k2_raw",
        "tom_mlp_orth_hr",
        "tom_pairwise_conf",
    }
    for name, pack in specialists.items():
        va_pred = apply_specialist(base_pred["va"], crop_logits["va"], pack["va"], alpha=1.0, flat_logits=flat["va"])
        tg_pred = apply_specialist(base_pred["tg"], crop_logits["tg"], pack["tg"], alpha=1.0, flat_logits=flat["tg"])
        variants[name] = {
            "pv_val": _scores_full(va_pred, y_va_np, class_to_crop, tomato_crop, members),
            "plantdoc": _scores_full(tg_pred, y_tg_np, class_to_crop, tomato_crop, members),
        }
        if name in mix_names:
            for a in (0.5, 0.75):
                va_pred = apply_specialist(
                    base_pred["va"], crop_logits["va"], pack["va"], alpha=a, flat_logits=flat["va"]
                )
                tg_pred = apply_specialist(
                    base_pred["tg"], crop_logits["tg"], pack["tg"], alpha=a, flat_logits=flat["tg"]
                )
                variants[f"{name}_mix{a}"] = {
                    "pv_val": _scores_full(va_pred, y_va_np, class_to_crop, tomato_crop, members),
                    "plantdoc": _scores_full(tg_pred, y_tg_np, class_to_crop, tomato_crop, members),
                }

    # Source-only selection: PV val is near-ceiling, so overall acc alone cannot
    # rank tomato heads. Among methods within 1e-4 of best val overall acc,
    # maximize tomato val acc, then tomato-within-given-retention.
    best_overall = max(res["pv_val"]["acc"] for res in variants.values())
    best_name, best_key = None, (-1.0, -1.0, -1.0)
    for name, res in variants.items():
        if res["pv_val"]["acc"] < best_overall - 1e-4:
            continue
        key = (
            res["pv_val"].get("tomato_acc", 0.0),
            res["pv_val"].get("tomato_within_given_ret", 0.0),
            res["pv_val"]["macro_f1"],
        )
        if key > best_key:
            best_key, best_name = key, name

    meta = {
        "crop_subspace_rank": rank,
        "tomato_classes": [names[i] for i in members],
        "top_val_confusion_pairs": [
            (names[int(members[i])], names[int(members[j])], int(c)) for c, i, j in pairs
        ],
        "selected_by_pv_val": best_name,
        "selected_pv_val": variants[best_name]["pv_val"],
        "selected_plantdoc": variants[best_name]["plantdoc"],
    }
    return variants, meta


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", choices=["nguyen", "ours"], default="nguyen")
    parser.add_argument("--backbone", default="vitl14")
    parser.add_argument("--size", type=int, default=518)
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--salient-cache", default="", help="optional .pt with train_x/val_x/target_x salient feats")
    parser.add_argument("--ours-features", default=str(CODE / "results/features/dinov2_vitl14_224.pt"))
    parser.add_argument("--ours-class-map", default=str(CODE / "data/class_maps/plantvillage_plantdoc.json"))
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.protocol == "nguyen":
        seeds = args.seeds or [42, 7, 1337]
        out = Path(args.out or CODE / f"results/nguyen_protocol/tomato_within_crop_{args.backbone}_{args.size}.json")
    else:
        seeds = args.seeds or [42]
        out = Path(args.out or CODE / "results/tomato_within_crop_ours_vitl14_224.json")

    salient_global = None
    if args.salient_cache:
        obj = torch.load(args.salient_cache, map_location="cpu")
        salient_global = (
            obj["train_x"].to(dtype=torch.float64),
            obj["val_x"].to(dtype=torch.float64),
            obj["target_x"].to(dtype=torch.float64),
        )

    seed_rows = {}
    for seed in seeds:
        print(f"\n=== tomato specialist protocol={args.protocol} seed={seed} ===", flush=True)
        if args.protocol == "nguyen":
            names, crops, class_to_crop, x_tr, y_tr, x_va, y_va, x_tg, y_tg = rd2._load_nguyen(
                args.backbone, args.size, seed, device
            )
            salient = None  # nguyen salient needs path-aligned cache; CLS-only for now
        else:
            names, crops, class_to_crop, x_tr, y_tr, x_va, y_va, x_tg, y_tg = rd2._load_ours(
                Path(args.ours_features), Path(args.ours_class_map), device
            )
            salient = salient_global
            if salient is None and Path(CODE / "results/features/dinov2_vitl14_224_salient.pt").exists():
                obj = torch.load(CODE / "results/features/dinov2_vitl14_224_salient.pt", map_location="cpu")
                salient = (obj["train_x"].double(), obj["val_x"].double(), obj["target_x"].double())

        variants, meta = run_seed(
            names, crops, class_to_crop, x_tr, y_tr, x_va, y_va, x_tg, y_tg, salient=salient, seed=seed
        )
        seed_rows[str(seed)] = {"variants": variants, "meta": meta}
        pd = meta["selected_plantdoc"]
        print(
            f"selected={meta['selected_by_pv_val']} | overall={pd['acc']:.4f} f1={pd['macro_f1']:.4f} "
            f"tomato_acc={pd['tomato_acc']:.4f} tom_within={pd['tomato_within_given_ret']:.4f}",
            flush=True,
        )
        # print top few by plantdoc tomato_acc among those with val overall >= base
        base_va = variants["base_hard_gate_flat"]["pv_val"]["acc"]
        ranked = sorted(
            variants.items(),
            key=lambda kv: (kv[1]["plantdoc"]["acc"], kv[1]["plantdoc"]["tomato_acc"]),
            reverse=True,
        )[:8]
        for name, res in ranked:
            r = res["plantdoc"]
            print(
                f"  {name:32s} acc={r['acc']:.4f} tom={r['tomato_acc']:.4f} "
                f"wc={r['tomato_within_given_ret']:.4f} val_acc={res['pv_val']['acc']:.4f}",
                flush=True,
            )

    methods = list(next(iter(seed_rows.values()))["variants"].keys())
    summary = {
        "protocol": args.protocol,
        "backbone": args.backbone if args.protocol == "nguyen" else "vitl14",
        "image_size": args.size if args.protocol == "nguyen" else 224,
        "seeds": seeds,
        "per_seed": seed_rows,
        "means": {},
        "source_selected": {
            "methods_per_seed": [seed_rows[str(s)]["meta"]["selected_by_pv_val"] for s in seeds],
            "mean_plantdoc_acc": float(
                np.mean([seed_rows[str(s)]["meta"]["selected_plantdoc"]["acc"] for s in seeds])
            ),
            "std_plantdoc_acc": float(
                np.std([seed_rows[str(s)]["meta"]["selected_plantdoc"]["acc"] for s in seeds], ddof=1)
            )
            if len(seeds) > 1
            else 0.0,
            "mean_tomato_acc": float(
                np.mean([seed_rows[str(s)]["meta"]["selected_plantdoc"]["tomato_acc"] for s in seeds])
            ),
            "mean_macro_f1": float(
                np.mean([seed_rows[str(s)]["meta"]["selected_plantdoc"]["macro_f1"] for s in seeds])
            ),
        },
    }
    for m in methods:
        accs = [seed_rows[str(s)]["variants"][m]["plantdoc"]["acc"] for s in seeds]
        toms = [seed_rows[str(s)]["variants"][m]["plantdoc"]["tomato_acc"] for s in seeds]
        summary["means"][m] = {
            "mean_acc": float(np.mean(accs)),
            "std_acc": float(np.std(accs, ddof=1)) if len(accs) > 1 else 0.0,
            "mean_tomato_acc": float(np.mean(toms)),
            "mean_macro_f1": float(
                np.mean([seed_rows[str(s)]["variants"][m]["plantdoc"]["macro_f1"] for s in seeds])
            ),
        }

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2))
    print(f"\nWrote {out}", flush=True)
    print("Top methods by mean plantdoc acc:", flush=True)
    for m, st in sorted(summary["means"].items(), key=lambda kv: -kv[1]["mean_acc"])[:12]:
        print(
            f"  {m:32s} acc={st['mean_acc']:.4f}±{st['std_acc']:.4f} "
            f"tom={st['mean_tomato_acc']:.4f} f1={st['mean_macro_f1']:.4f}",
            flush=True,
        )
    ss = summary["source_selected"]
    print(
        f"source-selected mean acc={ss['mean_plantdoc_acc']:.4f}±{ss['std_plantdoc_acc']:.4f} "
        f"tomato={ss['mean_tomato_acc']:.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
