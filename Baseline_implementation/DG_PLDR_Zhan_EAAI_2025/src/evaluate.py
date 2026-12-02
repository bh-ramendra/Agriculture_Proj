"""Evaluate a checkpoint on source-val and/or target splits."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import load_class_map, make_loaders
from src.metrics import save_metrics
from src.model import ResNet50DGPLDR
from src.train import ensure_splits, evaluate, load_cfg, set_seed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", choices=["source_val", "target", "both"], default="both")
    parser.add_argument("--device", default="")
    args = parser.parse_args()

    cfg = load_cfg(args.config)
    set_seed(int(cfg["seed"]))
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    class_map = load_class_map(cfg["class_map"])
    class_names = [c["name"] for c in class_map["classes"]]
    train_rec, val_rec, tgt_rec = ensure_splits(cfg)
    _, val_loader, tgt_loader = make_loaders(cfg, train_rec, val_rec, tgt_rec)

    model = ResNet50DGPLDR(
        num_classes=len(class_names),
        pretrained=False,
        use_ssd=bool(cfg.get("use_ssd", False)),
        freeze_backbone=bool(cfg.get("freeze_backbone", False)),
    ).to(device)
    state = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(state["model"])

    out_dir = Path(cfg["output_dir"]) / cfg["experiment"] / f"seed_{cfg['seed']}" / "evaluation_rerun"
    if args.split in ("source_val", "both"):
        m = evaluate(model, val_loader, device, class_names)
        save_metrics(m, out_dir / "source_val", "metrics")
        print("SOURCE_VAL", {k: m[k] for k in ("accuracy", "f1_macro")})
    if args.split in ("target", "both"):
        m = evaluate(model, tgt_loader, device, class_names)
        save_metrics(m, out_dir / "target", "metrics")
        print("TARGET", {k: m[k] for k in ("accuracy", "precision_macro", "recall_macro", "f1_macro")})


if __name__ == "__main__":
    main()
