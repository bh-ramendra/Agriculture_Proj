"""Tomato specialist using cls_mean_salient features (Nguyen protocol @224).

Routing crop/flat heads stay on CLS vitl14@518 (best retention). Tomato disease
logits come from salient features when the crop head predicts Tomato.
Source-only selection on PlantVillage val.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nguyen_protocol_backbones as npb  # noqa: E402
import tomato_within_crop as twc  # noqa: E402
import within_crop_rd2 as rd2  # noqa: E402

CODE = Path(__file__).resolve().parents[1]
SALIENT = npb.CACHE / "vitl14_224_salient.pt"
OUT = CODE / "results/nguyen_protocol/tomato_salient_followup_518route.json"


def _salient_bank():
    obj = torch.load(SALIENT, map_location="cpu")
    return dict(zip(obj["paths"], obj["features"].numpy()))


def _apply(base_pred, clogits, tom_log, flat_log, alpha, tomato_crop, members):
    pred = base_pred.copy()
    mask = clogits.argmax(1).cpu().numpy() == tomato_crop
    if not mask.any():
        return pred
    if alpha >= 1.0 - 1e-9:
        pred[mask] = members[tom_log[mask][:, members].argmax(1).cpu().numpy()]
        return pred
    mixed = (alpha * tom_log[mask] + (1.0 - alpha) * flat_log[mask]).cpu().numpy()
    allowed = np.full(mixed.shape, -1e30)
    allowed[:, members] = mixed[:, members]
    pred[mask] = allowed.argmax(1)
    return pred


def main():
    if not SALIENT.exists():
        raise SystemExit(f"missing {SALIENT}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    names = [c["name"] for c in npb.load_class_map(npb.CLASS_MAP)["classes"]]
    crops, class_to_crop = rd2._crop_names_from_class_names(names)
    tomato_crop, members, local_map = twc._tomato_pack(names, crops, class_to_crop)
    pv, plantdoc = npb._records()
    cls_bank = npb._bank("vitl14", 518)
    sal_bank = _salient_bank()
    seeds = [42, 7, 1337]
    seed_rows = {}

    def stack(bank, rows):
        x = torch.tensor(np.stack([bank[r["path"]] for r in rows]), device=device, dtype=torch.float64)
        y = torch.tensor([r["label"] for r in rows], device=device)
        return x, y

    def map_global(local_logits):
        out = local_logits.new_full((local_logits.shape[0], len(names)), -1e9)
        for j, g in enumerate(members):
            out[:, int(g)] = local_logits[:, j]
        return out

    for seed in seeds:
        print(f"\n=== salient tomato follow-up seed={seed} ===", flush=True)
        train, val, _ = npb._split(seed, pv)
        x_tr, y_tr = stack(cls_bank, train)
        x_va, y_va = stack(cls_bank, val)
        x_tg, y_tg = stack(cls_bank, plantdoc)
        s_tr, _ = stack(sal_bank, train)
        s_va, _ = stack(sal_bank, val)
        s_tg, _ = stack(sal_bank, plantdoc)

        crop_tr = torch.tensor(class_to_crop[y_tr.cpu().numpy()], device=device)
        crop_va = torch.tensor(class_to_crop[y_va.cpu().numpy()], device=device)
        flat_w, flat_b = npb.fit_logistic(x_tr, y_tr, len(names))
        crop_w, crop_b, _ = rd2._fit_crop_head(x_tr, crop_tr, x_va, crop_va, len(crops))
        flat = {"va": x_va @ flat_w + flat_b, "tg": x_tg @ flat_w + flat_b}
        crop_logits = {"va": x_va @ crop_w + crop_b, "tg": x_tg @ crop_w + crop_b}
        base = {
            "va": rd2._hard_hier_pred(crop_logits["va"], flat["va"], class_to_crop),
            "tg": rd2._hard_hier_pred(crop_logits["tg"], flat["tg"], class_to_crop),
        }

        tr_m = crop_tr == tomato_crop
        y_tr_t = torch.tensor([local_map[int(v)] for v in y_tr[tr_m].cpu().tolist()], device=device)
        n_tom = len(members)
        y_va_np, y_tg_np = y_va.cpu().numpy(), y_tg.cpu().numpy()
        variants = {
            "base_hard_gate_flat": {
                "pv_val": twc._scores_full(base["va"], y_va_np, class_to_crop, tomato_crop, members),
                "plantdoc": twc._scores_full(base["tg"], y_tg_np, class_to_crop, tomato_crop, members),
            }
        }

        for tag, use_bal in (("sal_lin", False), ("sal_bal", True)):
            sw = twc._inv_freq_weights(y_tr_t, n_tom) if use_bal else None
            w, b = twc.fit_logistic_weighted(s_tr[tr_m], y_tr_t, n_tom, sample_weight=sw)
            pack = {"va": map_global(s_va @ w + b), "tg": map_global(s_tg @ w + b)}
            for a in (1.0, 0.75, 0.5):
                name = f"{tag}_a{a}"
                va_pred = _apply(base["va"], crop_logits["va"], pack["va"], flat["va"], a, tomato_crop, members)
                tg_pred = _apply(base["tg"], crop_logits["tg"], pack["tg"], flat["tg"], a, tomato_crop, members)
                variants[name] = {
                    "pv_val": twc._scores_full(va_pred, y_va_np, class_to_crop, tomato_crop, members),
                    "plantdoc": twc._scores_full(tg_pred, y_tg_np, class_to_crop, tomato_crop, members),
                }

        w, b = twc.fit_logistic_weighted(s_tr[tr_m], y_tr_t, n_tom)
        for k in (1, 2, 4):
            proto_va = twc._prototype_logits(s_tr[tr_m], y_tr_t, s_va, n_tom, k=k)
            proto_tg = twc._prototype_logits(s_tr[tr_m], y_tr_t, s_tg, n_tom, k=k)
            pack = {
                "va": map_global(0.5 * (s_va @ w + b) + 0.5 * proto_va),
                "tg": map_global(0.5 * (s_tg @ w + b) + 0.5 * proto_tg),
            }
            va_pred = _apply(base["va"], crop_logits["va"], pack["va"], flat["va"], 1.0, tomato_crop, members)
            tg_pred = _apply(base["tg"], crop_logits["tg"], pack["tg"], flat["tg"], 1.0, tomato_crop, members)
            variants[f"sal_hyb_k{k}"] = {
                "pv_val": twc._scores_full(va_pred, y_va_np, class_to_crop, tomato_crop, members),
                "plantdoc": twc._scores_full(tg_pred, y_tg_np, class_to_crop, tomato_crop, members),
            }

        best_name, best_key = None, (-1.0, -1.0)
        for name, res in variants.items():
            key = (res["pv_val"]["acc"], res["pv_val"]["tomato_acc"])
            if key > best_key:
                best_key, best_name = key, name
        meta = {
            "selected_by_pv_val": best_name,
            "selected_pv_val": variants[best_name]["pv_val"],
            "selected_plantdoc": variants[best_name]["plantdoc"],
        }
        seed_rows[str(seed)] = {"variants": variants, "meta": meta}
        pd = meta["selected_plantdoc"]
        print(
            f"selected={best_name} acc={pd['acc']:.4f} tomato={pd['tomato_acc']:.4f} "
            f"within={pd['tomato_within_given_ret']:.4f}",
            flush=True,
        )
        for name, res in sorted(variants.items(), key=lambda kv: -kv[1]["plantdoc"]["acc"])[:8]:
            r = res["plantdoc"]
            print(
                f"  {name:24s} acc={r['acc']:.4f} tom={r['tomato_acc']:.4f} val={res['pv_val']['acc']:.4f}",
                flush=True,
            )

    summary = {
        "route": "vitl14_518_cls",
        "tomato_features": "vitl14_224_cls_mean_salient",
        "seeds": seeds,
        "per_seed": seed_rows,
        "source_selected": {
            "methods_per_seed": [seed_rows[str(s)]["meta"]["selected_by_pv_val"] for s in seeds],
            "mean_plantdoc_acc": float(
                np.mean([seed_rows[str(s)]["meta"]["selected_plantdoc"]["acc"] for s in seeds])
            ),
            "std_plantdoc_acc": float(
                np.std([seed_rows[str(s)]["meta"]["selected_plantdoc"]["acc"] for s in seeds], ddof=1)
            ),
            "mean_tomato_acc": float(
                np.mean([seed_rows[str(s)]["meta"]["selected_plantdoc"]["tomato_acc"] for s in seeds])
            ),
        },
        "means": {},
    }
    methods = list(next(iter(seed_rows.values()))["variants"].keys())
    for m in methods:
        accs = [seed_rows[str(s)]["variants"][m]["plantdoc"]["acc"] for s in seeds]
        toms = [seed_rows[str(s)]["variants"][m]["plantdoc"]["tomato_acc"] for s in seeds]
        summary["means"][m] = {
            "mean_acc": float(np.mean(accs)),
            "std_acc": float(np.std(accs, ddof=1)),
            "mean_tomato_acc": float(np.mean(toms)),
        }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(summary, indent=2))
    print(f"Wrote {OUT}", flush=True)
    print("source-selected", summary["source_selected"], flush=True)
    for m, st in sorted(summary["means"].items(), key=lambda kv: -kv[1]["mean_acc"])[:10]:
        print(
            f"  {m:24s} acc={st['mean_acc']:.4f}±{st['std_acc']:.4f} tom={st['mean_tomato_acc']:.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
