"""Extract frozen DINOv2-B/14 CLS features and save to disk."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import ImageDataset, load_class_map, paper_preprocess, read_csv
from src.dinov2_vitb14 import load_dinov2_vitb14


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--split_csv", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="")
    parser.add_argument("--batch-size", type=int, default=0)
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    records = read_csv(Path(args.split_csv))
    ds = ImageDataset(records, paper_preprocess(int(cfg["image_size"])))
    bs = args.batch_size or int(cfg.get("feature_batch_size", 8))
    loader = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=int(cfg.get("num_workers", 4)), pin_memory=True)

    model = load_dinov2_vitb14(cfg["dinov2_weights"]).to(device)
    feats, labels, paths = [], [], []
    with torch.no_grad():
        for x, y, p in tqdm(loader, desc=f"extract->{Path(args.out).name}"):
            x = x.to(device, non_blocking=True)
            # Prefer GPU with free memory; fall back to CPU micro-batches if OOM
            try:
                f = model(x).cpu()
            except RuntimeError as e:
                if "out of memory" not in str(e).lower():
                    raise
                torch.cuda.empty_cache()
                f_list = []
                for i in range(x.size(0)):
                    f_list.append(model(x[i : i + 1]).cpu())
                f = torch.cat(f_list, dim=0)
            feats.append(f)
            labels.append(y)
            paths.extend(list(p))

    payload = {
        "features": torch.cat(feats, dim=0),
        "labels": torch.cat(labels, dim=0),
        "paths": paths,
        "image_size": int(cfg["image_size"]),
        "backbone": "dinov2_vitb14",
        "feature_dim": 768,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, out)
    meta = {"n": len(paths), "dim": 768, "out": str(out)}
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
