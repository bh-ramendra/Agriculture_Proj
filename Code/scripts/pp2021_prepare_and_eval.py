"""Plant Pathology 2021 (PP2021) eval matching Nguyen SAT 2026 protocol.

Paper recipe (from extract):
  - Multi-label FGVC8 apple set → keep only unambiguous single-label cases
    in {healthy, scab, rust} → 11,310 images mapped into 3 of the 27 classes.
  - Metrics:
      full-27: argmax over all 27 classes (cross-crop confusion penalized)
      restricted-3: argmax only over the 3 apple classes
      retention ρ: fraction of predictions that stay in the apple taxon
  - Probe trained on PlantVillage only (same seeds 42/7/1337); PP2021 never
    selects anything.

This script:
  1) downloads timm/plant-pathology-2021 parquet shards from HuggingFace
  2) filters single-label healthy/scab/rust, writes an index JSON
  3) extracts frozen DINOv2 ViT-L/14 features @ --size (default 518)
  4) runs force-predict + SRDR-v2 rank-based selective curves
"""

from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download, list_repo_files
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nguyen_protocol_backbones as npb  # noqa: E402
import srdr_calibrated as srdr  # noqa: E402
import srdr_selective as v1  # noqa: E402
import within_crop_rd2 as rd2  # noqa: E402

CODE = Path(__file__).resolve().parents[1]
ROOT = CODE.parent
DATA = ROOT / "Resource/datasets/pp2021"
CACHE = CODE / "results/features/nguyen_protocol"
OUT_DIR = CODE / "results/nguyen_protocol"

# Nguyen 27-class apple subset
PP_TO_NAME = {
    "healthy": "Apple_healthy",
    "scab": "Apple_scab",
    "rust": "Apple_rust",
}
KEEP_LABELS = set(PP_TO_NAME)


def class_maps():
    names = [c["name"] for c in npb.load_class_map(npb.CLASS_MAP)["classes"]]
    name_to_id = {n: i for i, n in enumerate(names)}
    crops, class_to_crop = rd2._crop_names_from_class_names(names)
    apple_crop = crops.index("Apple")
    apple_ids = np.array([name_to_id[PP_TO_NAME[k]] for k in ("healthy", "scab", "rust")])
    return names, name_to_id, crops, class_to_crop, apple_crop, apple_ids


def download_and_index(force: bool = False) -> Path:
    index_path = DATA / "pp2021_apple3_index.json"
    img_dir = DATA / "images_apple3"
    if index_path.exists() and not force:
        print(f"index exists: {index_path}", flush=True)
        return index_path

    DATA.mkdir(parents=True, exist_ok=True)
    img_dir.mkdir(parents=True, exist_ok=True)
    names, name_to_id, *_ = class_maps()

    files = [
        f
        for f in list_repo_files("timm/plant-pathology-2021", repo_type="dataset")
        if f.startswith("data/") and f.endswith(".parquet")
    ]
    records = []
    print(f"scanning {len(files)} parquet shards…", flush=True)
    for rel in tqdm(files, desc="shards"):
        local = hf_hub_download(
            "timm/plant-pathology-2021", rel, repo_type="dataset"
        )
        table = pq.read_table(local)
        label_names = table.column("label_names")
        image_ids = table.column("image_id")
        images = table.column("image")
        for i in range(table.num_rows):
            labs = label_names[i].as_py()
            if len(labs) != 1 or labs[0] not in KEEP_LABELS:
                continue
            lab = labs[0]
            image_id = image_ids[i].as_py()
            out_path = img_dir / f"{image_id}_{lab}.jpg"
            if not out_path.exists():
                img_struct = images[i].as_py()
                raw = img_struct["bytes"]
                Image.open(io.BytesIO(raw)).convert("RGB").save(out_path, quality=95)
            records.append(
                {
                    "path": str(out_path),
                    "image_id": image_id,
                    "pp_label": lab,
                    "label": int(name_to_id[PP_TO_NAME[lab]]),
                    "class_name": PP_TO_NAME[lab],
                }
            )

    index = {
        "dataset": "Plant Pathology 2021 (FGVC8)",
        "filter": "single-label in {healthy, scab, rust} → Nguyen Apple_* classes",
        "n_images": len(records),
        "paper_reported_n": 11310,
        "class_counts": {
            n: int(sum(1 for r in records if r["class_name"] == n))
            for n in ("Apple_healthy", "Apple_scab", "Apple_rust")
        },
        "records": records,
    }
    index_path.write_text(json.dumps(index, indent=2))
    print(
        f"wrote {index_path} n={len(records)} counts={index['class_counts']}",
        flush=True,
    )
    return index_path


def extract_features(index_path: Path, size: int, batch_size: int, workers: int) -> Path:
    out = CACHE / f"pp2021_apple3_vitl14_{size}.pt"
    if out.exists():
        print(f"features exist: {out}", flush=True)
        return out

    index = json.loads(index_path.read_text())
    records = index["records"]
    # reuse ImageDataset API: needs path, label, split
    rows = [{"path": r["path"], "label": r["label"], "split": "pp2021"} for r in records]

    device = torch.device("cuda")
    model = npb._load_encoder("vitl14").to(device)
    loader = torch.utils.data.DataLoader(
        npb.ImageDataset(rows, npb.paper_preprocess(size)),
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=True,
    )
    feats = []
    with torch.no_grad():
        for images, _, _ in tqdm(loader, desc=f"extract pp2021@{size}"):
            feats.append(model(images.to(device, non_blocking=True)).float().cpu())
    features = torch.cat(feats)
    labels = torch.tensor([r["label"] for r in records])
    torch.save(
        {
            "features": features,
            "labels": labels,
            "paths": [r["path"] for r in records],
            "backbone": "vitl14",
            "image_size": size,
            "n": len(records),
        },
        out,
    )
    print(f"cached {features.shape} -> {out}", flush=True)
    return out


def apple_metrics(pred: np.ndarray, y: np.ndarray, apple_ids: np.ndarray, class_to_crop: np.ndarray, apple_crop: int):
    full_acc = float(accuracy_score(y, pred))
    full_f1 = float(f1_score(y, pred, average="macro", zero_division=0))
    retained = np.isin(pred, apple_ids)  # or class_to_crop[pred]==apple_crop
    retained2 = class_to_crop[pred] == apple_crop
    # use crop-based retention (matches paper taxon)
    rho = float(retained2.mean())
    # restricted-3: argmax among apple classes only — need logits; here approximate with
    # remapping: if we only have preds, restricted must be computed from logits upstream
    return {
        "full27_acc": full_acc,
        "full27_macro_f1": full_f1,
        "apple_retention": rho,
        "n": int(len(y)),
    }


def restricted_pred_from_logits(logits: np.ndarray, apple_ids: np.ndarray) -> np.ndarray:
    local = logits[:, apple_ids]
    return apple_ids[local.argmax(1)]


def eval_pp2021(feat_path: Path, size: int, seeds: list[int]):
    names, name_to_id, crops, class_to_crop, apple_crop, apple_ids = class_maps()
    obj = torch.load(feat_path, map_location="cpu")
    x_pp = obj["features"]
    y_pp = obj["labels"].numpy()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x_pp_t = x_pp.to(device=device, dtype=torch.float64)

    pv, _ = npb._records()
    bank = npb._bank("vitl14", size)

    seed_rows = {}
    for seed in seeds:
        print(f"\n=== PP2021 eval seed={seed} size={size} ===", flush=True)
        train, val, _ = npb._split(seed, pv)

        def stack(rows):
            x = torch.tensor(np.stack([bank[r["path"]] for r in rows]), device=device, dtype=torch.float64)
            y = torch.tensor([r["label"] for r in rows], device=device)
            return x, y

        x_tr, y_tr = stack(train)
        x_va, y_va = stack(val)

        # Build RD2-style predictors on PV, score PP2021
        built = srdr.build_predictors(x_tr, y_tr, x_va, y_va, x_pp_t, names, crops, class_to_crop)
        crop_pp = built["crop_logits"]["tg"]
        y_va_np = y_va.cpu().numpy()

        report = {"blend_alpha": built["blend_alpha"], "predictors": {}}
        for pname in ("flat_linear", "hard_gate_flat", "rd2_blend_soft_hr"):
            pdata = built[pname]
            logits = pdata["tg_logits"]
            pred_full = pdata["tg_pred"]
            pred_restr = restricted_pred_from_logits(logits, apple_ids)

            retained = class_to_crop[pred_full] == apple_crop
            rho = float(retained.mean())
            # within-apple disease acc among retained (paper A_restr|ret)
            if retained.any():
                # among retained, compare restricted argmax? paper: 1[yhat in Capple] * 1[argmax_apple = y]
                within = float((pred_restr[retained] == y_pp[retained]).mean())
            else:
                within = 0.0
            force = {
                "full27_acc": float(accuracy_score(y_pp, pred_full)),
                "full27_macro_f1": float(f1_score(y_pp, pred_full, average="macro", zero_division=0)),
                "restricted3_acc": float(accuracy_score(y_pp, pred_restr)),
                "apple_retention": rho,
                "within_apple_acc_given_retention": within,
                "retention_x_within": float(rho * within),
                "n": int(len(y_pp)),
            }

            # temperature + selective rank curves on PP2021 (full-27 preds)
            T = srdr.fit_temperature(pdata["va_logits"], y_va_np)
            conf_va = srdr.score_features(pdata["va_logits"] / T, built["crop_logits"]["va"] / T, class_to_crop)
            conf_pp = srdr.score_features(logits / T, crop_pp / T, class_to_crop)
            # select confidence on PV val @0.7
            best_name, best_key = None, -1.0
            for sname, cva in conf_va.items():
                sel = v1.selective_at_coverage(pdata["va_pred"], y_va_np, cva, 0.7, class_to_crop)
                if sel["selective_acc"] > best_key:
                    best_key, best_name = sel["selective_acc"], sname
            # also prereg temp_joint
            curves = {}
            for cname in (best_name, "joint"):
                key = cname if cname in conf_pp else best_name
                # map: conf_pp uses same names as score_features
                cvec = conf_pp[cname] if cname in conf_pp else conf_pp[best_name]
                curves[cname] = {}
                for cov in srdr.COVERAGES:
                    row = v1.selective_at_coverage(pred_full, y_pp, cvec, cov, class_to_crop)
                    # restricted selective among kept
                    k = max(1, int(round(cov * len(y_pp))))
                    order = np.argsort(-cvec)
                    kept = np.zeros(len(y_pp), dtype=bool)
                    kept[order[:k]] = True
                    row["restricted3_acc_kept"] = float(accuracy_score(y_pp[kept], pred_restr[kept]))
                    row["apple_retention_kept"] = float((class_to_crop[pred_full[kept]] == apple_crop).mean())
                    curves[cname][str(cov)] = row

            report["predictors"][pname] = {
                "temperature": T,
                "selected_confidence": best_name,
                "force": force,
                "selective": curves,
            }
            print(
                f"  {pname}: full27={force['full27_acc']:.4f} restr3={force['restricted3_acc']:.4f} "
                f"ρ={force['apple_retention']:.4f} within|ρ={force['within_apple_acc_given_retention']:.4f} | "
                f"sel@0.7={curves[best_name]['0.7']['selective_acc']:.4f}",
                flush=True,
            )

        seed_rows[str(seed)] = report

    # aggregate
    summary = {
        "dataset": "PP2021 apple3 (Nguyen protocol)",
        "n_images": int(len(y_pp)),
        "paper_dinov2_full27": 0.582,
        "paper_dinov2_restricted3": 0.619,
        "feature_cache": str(feat_path),
        "image_size": size,
        "seeds": seeds,
        "per_seed": seed_rows,
        "means": {},
    }
    for pname in seed_rows[str(seeds[0])]["predictors"]:
        fulls = [seed_rows[str(s)]["predictors"][pname]["force"]["full27_acc"] for s in seeds]
        restr = [seed_rows[str(s)]["predictors"][pname]["force"]["restricted3_acc"] for s in seeds]
        rhos = [seed_rows[str(s)]["predictors"][pname]["force"]["apple_retention"] for s in seeds]
        entry = {
            "force_full27_acc_mean": float(np.mean(fulls)),
            "force_full27_acc_std": float(np.std(fulls, ddof=1)) if len(seeds) > 1 else 0.0,
            "force_restricted3_acc_mean": float(np.mean(restr)),
            "force_restricted3_acc_std": float(np.std(restr, ddof=1)) if len(seeds) > 1 else 0.0,
            "force_retention_mean": float(np.mean(rhos)),
            "selective": {},
        }
        for cov in srdr.COVERAGES:
            sels = []
            for s in seeds:
                cname = seed_rows[str(s)]["predictors"][pname]["selected_confidence"]
                sels.append(
                    seed_rows[str(s)]["predictors"][pname]["selective"][cname][str(cov)]["selective_acc"]
                )
            entry["selective"][str(cov)] = {
                "mean_selective_acc": float(np.mean(sels)),
                "std_selective_acc": float(np.std(sels, ddof=1)) if len(seeds) > 1 else 0.0,
            }
        summary["means"][pname] = entry

    out = OUT_DIR / f"pp2021_srdr_vitl14_{size}.json"
    out.write_text(json.dumps(summary, indent=2))
    print(f"\nWrote {out}", flush=True)
    print("\n=== PP2021 SUMMARY vs paper DINOv2 frozen 58.2% full-27 / 61.9% restr-3 ===", flush=True)
    for pname, st in summary["means"].items():
        print(
            f"{pname}: full27={st['force_full27_acc_mean']:.4f}±{st['force_full27_acc_std']:.4f} "
            f"restr3={st['force_restricted3_acc_mean']:.4f}±{st['force_restricted3_acc_std']:.4f} "
            f"ρ={st['force_retention_mean']:.4f} "
            f"sel@0.7={st['selective']['0.7']['mean_selective_acc']:.4f}",
            flush=True,
        )
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--extract", action="store_true")
    parser.add_argument("--eval", action="store_true")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--size", type=int, default=518)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 7, 1337])
    parser.add_argument("--force-reindex", action="store_true")
    args = parser.parse_args()
    if args.all:
        args.download = args.extract = args.eval = True
    if not (args.download or args.extract or args.eval):
        raise SystemExit("Pass --all or --download/--extract/--eval")

    index_path = DATA / "pp2021_apple3_index.json"
    if args.download or args.all:
        index_path = download_and_index(force=args.force_reindex)
    if args.extract or args.all:
        if not index_path.exists():
            index_path = download_and_index()
        extract_features(index_path, args.size, args.batch_size, args.workers)
    if args.eval or args.all:
        feat = CACHE / f"pp2021_apple3_vitl14_{args.size}.pt"
        if not feat.exists():
            raise SystemExit(f"missing features {feat}; run --extract first")
        # PP2021 features @518 need PV bank at same size
        if not (CACHE / f"vitl14_{args.size}.pt").exists() and args.size != 224:
            # 518 bank exists as vitl14_518.pt
            pass
        eval_pp2021(feat, args.size, args.seeds)


if __name__ == "__main__":
    main()
