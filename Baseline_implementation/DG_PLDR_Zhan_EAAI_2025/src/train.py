"""Train source-only baseline or full DG-PLDR (SSD + LPMB + LPMS)."""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.optim import SGD
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data import (
    index_domain,
    load_class_map,
    make_loaders,
    read_split_csv,
    stratified_split,
    write_split_csv,
)
from src.losses import classification_loss, logit_prototype_contrastive_loss
from src.metrics import compute_metrics, save_metrics
from src.model import ResNet50DGPLDR
from src.prototypes import LogitPrototypeMemory


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_cfg(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


@torch.no_grad()
def evaluate(model, loader, device, class_names):
    model.eval()
    ys, preds = [], []
    for batch in loader:
        x, y, _ = batch
        x = x.to(device)
        out = model(x)
        pred = out["logits"].argmax(dim=1).cpu()
        ys.extend(y.tolist())
        preds.extend(pred.tolist())
    return compute_metrics(ys, preds, class_names)


def ensure_splits(cfg: dict) -> tuple[list, list, list]:
    split_dir = Path(cfg["split_dir"])
    train_csv = split_dir / "source_train.csv"
    val_csv = split_dir / "source_val.csv"
    target_csv = split_dir / "target_test.csv"
    class_map = load_class_map(cfg["class_map"])

    if train_csv.exists() and val_csv.exists() and target_csv.exists():
        return read_split_csv(train_csv), read_split_csv(val_csv), read_split_csv(target_csv)

    src_root = Path(cfg["plantvillage_color"])
    tgt_root = Path(cfg["plantdoc_root"])
    source = index_domain(src_root, class_map, "source")
    # Paper Table 1: 6:4 train:test within domain
    train_ratio = float(cfg.get("source_train_ratio", 0.6))
    train, val = stratified_split(source, train_ratio=train_ratio, seed=int(cfg["seed"]))
    # Target: PlantDoc train+test as unseen field evaluation pool for public fallback
    target = index_domain(tgt_root, class_map, "target", subdirs=["train", "test"])
    write_split_csv(train, train_csv)
    write_split_csv(val, val_csv)
    write_split_csv(target, target_csv)
    meta = {
        "n_source_total": len(source),
        "n_train": len(train),
        "n_val": len(val),
        "n_target": len(target),
        "train_ratio": train_ratio,
        "seed": cfg["seed"],
        "blocker_note": "Official DG-Plant Plant_Src/Plant_Trg packages are email-gated; public PlantVillage/PlantDoc reconstruction used.",
    }
    split_dir.mkdir(parents=True, exist_ok=True)
    (split_dir / "split_meta.json").write_text(json.dumps(meta, indent=2))
    return train, val, target


def train_one_epoch(model, loader, optimizer, device, cfg, memory: LogitPrototypeMemory | None):
    model.train()
    totals = {"loss": 0.0, "cls": 0.0, "lpcl": 0.0, "n": 0}
    for batch in loader:
        if cfg.get("use_ssd", False):
            x, x_aug, y, _ = batch
            x, x_aug, y = x.to(device), x_aug.to(device), y.to(device)
            out = model(x, x_aug)
            logits = out["logits"]
            # Also supervise augmented view (keeps SSD path in the graph)
            loss_cls = 0.5 * (classification_loss(logits, y) + classification_loss(out["logits_aug"], y))
        else:
            x, y, _ = batch
            x, y = x.to(device), y.to(device)
            out = model(x)
            logits = out["logits"]
            loss_cls = classification_loss(logits, y)

        loss_lpcl = logits.new_zeros(())
        if cfg.get("use_lpms", False) and memory is not None:
            memory.update(logits, y)
            loss_lpcl = logit_prototype_contrastive_loss(
                logits, y, memory.active_prototypes(), float(cfg["lp_temperature"])
            )

        loss = loss_cls + float(cfg.get("lambda_lpcl", 0.0)) * loss_lpcl
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        bs = y.size(0)
        totals["loss"] += float(loss.item()) * bs
        totals["cls"] += float(loss_cls.item()) * bs
        totals["lpcl"] += float(loss_lpcl.item()) * bs
        totals["n"] += bs
    n = max(totals["n"], 1)
    return {k: totals[k] / n for k in ("loss", "cls", "lpcl")}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--resume", default="")
    parser.add_argument("--device", default="")
    parser.add_argument("--limit", type=int, default=0, help="class-balanced limit for smoke tests")
    args = parser.parse_args()

    cfg = load_cfg(args.config)
    set_seed(int(cfg["seed"]))
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    class_map = load_class_map(cfg["class_map"])
    class_names = [c["name"] for c in class_map["classes"]]
    train_rec, val_rec, tgt_rec = ensure_splits(cfg)

    if args.limit > 0:
        # class-balanced smoke subset
        def limit_records(recs, n):
            by = {}
            for r in recs:
                by.setdefault(r["label"], []).append(r)
            out = []
            per = max(1, n // max(len(by), 1))
            for lab in sorted(by):
                out.extend(by[lab][:per])
            return out

        train_rec = limit_records(train_rec, args.limit)
        val_rec = limit_records(val_rec, min(args.limit, len(val_rec)))
        tgt_rec = limit_records(tgt_rec, min(args.limit, len(tgt_rec)))

    train_loader, val_loader, tgt_loader = make_loaders(cfg, train_rec, val_rec, tgt_rec)
    model = ResNet50DGPLDR(
        num_classes=len(class_names),
        pretrained=bool(cfg.get("pretrained", True)),
        use_ssd=bool(cfg.get("use_ssd", False)),
        freeze_backbone=bool(cfg.get("freeze_backbone", False)),
    ).to(device)

    memory = None
    if cfg.get("use_lpms", False):
        memory = LogitPrototypeMemory(len(class_names), momentum=float(cfg.get("lp_momentum", 0.99))).to(device)

    optimizer = SGD(
        [p for p in model.parameters() if p.requires_grad],
        lr=float(cfg["lr"]),
        momentum=float(cfg.get("momentum", 0.9)),
        weight_decay=float(cfg.get("weight_decay", 4e-5)),
    )
    epochs = int(cfg["epochs"])
    warm = int(cfg.get("warmup_epochs", 5))
    scheduler = SequentialLR(
        optimizer,
        schedulers=[
            LinearLR(optimizer, start_factor=1e-4, total_iters=max(warm, 1)),
            CosineAnnealingLR(optimizer, T_max=max(epochs - warm, 1), eta_min=1e-6),
        ],
        milestones=[warm],
    )

    out_dir = Path(cfg["output_dir"]) / cfg["experiment"] / f"seed_{cfg['seed']}"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config_resolved.yaml").write_text(yaml.dump(cfg, default_flow_style=False))
    ckpt_dir = Path(cfg["checkpoint_dir"]) / cfg["experiment"] / f"seed_{cfg['seed']}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    start_epoch = 0
    best_f1 = -1.0
    history = []
    if args.resume:
        state = torch.load(args.resume, map_location=device)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        start_epoch = int(state.get("epoch", 0)) + 1
        best_f1 = float(state.get("best_f1", -1.0))
        if memory is not None and "memory" in state:
            memory.load_state_dict(state["memory"])

    for epoch in range(start_epoch, epochs):
        t0 = time.time()
        train_stats = train_one_epoch(model, train_loader, optimizer, device, cfg, memory)
        scheduler.step()
        val_metrics = evaluate(model, val_loader, device, class_names)
        tgt_metrics = evaluate(model, tgt_loader, device, class_names)
        row = {
            "epoch": epoch,
            "train": train_stats,
            "source_val_f1": val_metrics["f1_macro"],
            "source_val_acc": val_metrics["accuracy"],
            "target_f1": tgt_metrics["f1_macro"],
            "target_acc": tgt_metrics["accuracy"],
            "lr": optimizer.param_groups[0]["lr"],
            "seconds": time.time() - t0,
        }
        history.append(row)
        print(json.dumps(row), flush=True)

        # Model selection: source validation only (no target leakage)
        is_best = val_metrics["f1_macro"] > best_f1
        if is_best:
            best_f1 = val_metrics["f1_macro"]

        state = {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "best_f1": best_f1,
            "cfg": cfg,
        }
        if memory is not None:
            state["memory"] = memory.state_dict()
        torch.save(state, ckpt_dir / "last_checkpoint.pth")
        if is_best:
            torch.save(state, ckpt_dir / "best_model.pth")
            save_metrics(val_metrics, out_dir / "eval_source_val_best", "metrics")
            save_metrics(tgt_metrics, out_dir / "eval_target_at_best_source", "metrics")

        (out_dir / "history.json").write_text(json.dumps(history, indent=2))
        (ckpt_dir / "training_state.json").write_text(
            json.dumps({"epoch": epoch, "best_f1": best_f1}, indent=2)
        )

    # Final eval with best checkpoint
    best_path = ckpt_dir / "best_model.pth"
    if best_path.exists():
        state = torch.load(best_path, map_location=device)
        model.load_state_dict(state["model"])
    final_tgt = evaluate(model, tgt_loader, device, class_names)
    save_metrics(final_tgt, out_dir / "final_target", "metrics")
    print("FINAL_TARGET", json.dumps({k: final_tgt[k] for k in ("accuracy", "precision_macro", "recall_macro", "f1_macro")}))


if __name__ == "__main__":
    main()
