"""Dataset indexing, 6:4 source split (paper Table 1), and PlantDoc target set."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


IMG_EXTS = {".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG", ".bmp", ".BMP"}


def load_class_map(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text())


def _list_images(folder: Path) -> list[Path]:
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.iterdir() if p.suffix in IMG_EXTS and p.is_file())


def index_domain(
    root: Path,
    class_map: dict[str, Any],
    domain: str,
    subdirs: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Index images for source (PlantVillage color) or target (PlantDoc)."""
    records: list[dict[str, Any]] = []
    key = "source_folders" if domain == "source" else "target_folders"
    search_roots = []
    if domain == "source":
        search_roots = [root]
    else:
        # PlantDoc: use train+test as one unseen field pool unless restricted
        if subdirs:
            search_roots = [root / s for s in subdirs]
        else:
            search_roots = [root / "train", root / "test"]
            search_roots = [r for r in search_roots if r.is_dir()] or [root]

    for cls in class_map["classes"]:
        folders = cls[key]
        for search_root in search_roots:
            for folder_name in folders:
                folder = search_root / folder_name
                for img in _list_images(folder):
                    records.append(
                        {
                            "path": str(img.resolve()),
                            "label": int(cls["id"]),
                            "class_name": cls["name"],
                            "domain": domain,
                        }
                    )
    return records


def stratified_split(
    records: list[dict[str, Any]],
    train_ratio: float,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Paper Table 1: training:testing = 6:4 within a domain."""
    by_label: dict[int, list[dict[str, Any]]] = {}
    for r in records:
        by_label.setdefault(r["label"], []).append(r)
    train, held = [], []
    rng = random.Random(seed)
    for label in sorted(by_label):
        items = list(by_label[label])
        rng.shuffle(items)
        n_train = max(1, int(round(len(items) * train_ratio)))
        if n_train >= len(items) and len(items) > 1:
            n_train = len(items) - 1
        train.extend(items[:n_train])
        held.extend(items[n_train:])
    return train, held


def write_split_csv(records: list[dict[str, Any]], path: Path) -> None:
    """Tab-separated: some PlantVillage folder names contain commas."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        f.write("path\tlabel\tclass_name\tdomain\n")
        for r in records:
            f.write(f"{r['path']}\t{r['label']}\t{r['class_name']}\t{r['domain']}\n")


def read_split_csv(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open() as f:
        header = f.readline()
        delim = "\t" if "\t" in header else ","
        for line in f:
            parts = line.rstrip("\n").split(delim)
            if len(parts) >= 4 and delim == "\t":
                path_s, label, class_name, domain = parts[0], parts[1], parts[2], parts[3]
            else:
                path_s, label, class_name, domain = line.rstrip("\n").rsplit(",", 3)
            rows.append(
                {
                    "path": path_s,
                    "label": int(label),
                    "class_name": class_name,
                    "domain": domain,
                }
            )
    return rows


class LeafDataset(Dataset):
    def __init__(self, records: list[dict[str, Any]], transform, return_aug: bool = False, aug_transform=None):
        self.records = records
        self.transform = transform
        self.return_aug = return_aug
        self.aug_transform = aug_transform

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int):
        rec = self.records[idx]
        img = Image.open(rec["path"]).convert("RGB")
        x = self.transform(img)
        y = rec["label"]
        if self.return_aug:
            assert self.aug_transform is not None
            x_aug = self.aug_transform(img)
            return x, x_aug, y, rec["path"]
        return x, y, rec["path"]


def build_transforms(image_size: int, train: bool, strong_aug: bool = False):
    # Official DG-PLDR plant config: Resize, ColorJitter p=0.8, RandomFlip
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    if train or strong_aug:
        return transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ColorJitter(0.1, 0.1, 0.1, 0.1),
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ]
        )
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )


def make_loaders(cfg: dict[str, Any], train_records, val_records, target_records):
    image_size = int(cfg["image_size"])
    train_tf = build_transforms(image_size, train=True)
    # Augmented view A(x) for SSD: same family as paper (color jitter etc.)
    aug_tf = build_transforms(image_size, train=True)
    eval_tf = build_transforms(image_size, train=False)

    use_ssd = cfg.get("use_ssd", False)
    train_ds = LeafDataset(train_records, train_tf, return_aug=use_ssd, aug_transform=aug_tf if use_ssd else None)
    val_ds = LeafDataset(val_records, eval_tf, return_aug=False)
    tgt_ds = LeafDataset(target_records, eval_tf, return_aug=False)

    train_loader = DataLoader(
        train_ds,
        batch_size=int(cfg["batch_size"]),
        shuffle=True,
        num_workers=int(cfg.get("num_workers", 4)),
        pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=int(cfg.get("eval_batch_size", 64)),
        shuffle=False,
        num_workers=int(cfg.get("num_workers", 4)),
        pin_memory=True,
    )
    target_loader = DataLoader(
        tgt_ds,
        batch_size=int(cfg.get("eval_batch_size", 64)),
        shuffle=False,
        num_workers=int(cfg.get("num_workers", 4)),
        pin_memory=True,
    )
    return train_loader, val_loader, target_loader
