"""Extract cls_mean_salient DINOv2 features under the Nguyen paper preprocess."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nguyen_protocol_backbones as npb  # noqa: E402

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
from src.dinov2_encoder import load_dinov2, pool_tokens  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--topk", type=int, default=8)
    parser.add_argument(
        "--out",
        default=str(npb.CACHE / "vitl14_224_salient.pt"),
    )
    args = parser.parse_args()

    pv, pd = npb._records()
    records = pv + pd
    device = torch.device("cuda")
    model = load_dinov2(CODE.parent / "Resource/models/dinov2_vitl14_pretrain.pth").to(device)
    loader = DataLoader(
        npb.ImageDataset(records, npb.paper_preprocess(args.size)),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True,
    )
    feats = []
    with torch.no_grad():
        for images, _, _ in tqdm(loader, desc=f"salient@{args.size}"):
            tokens = model(images.to(device, non_blocking=True), return_patches=True)
            feats.append(pool_tokens(tokens, "cls_mean_salient", args.topk).float().cpu())
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "features": torch.cat(feats),
            "labels": torch.tensor([r["label"] for r in records]),
            "paths": [r["path"] for r in records],
            "is_plantdoc": torch.tensor([r["split"] == "plantdoc_test" for r in records]),
            "pool_mode": "cls_mean_salient",
            "image_size": args.size,
            "topk": args.topk,
        },
        out,
    )
    print(f"cached {len(records)} -> {out}")


if __name__ == "__main__":
    main()
