"""PlantVillage 80/10/10 + PlantDoc test protocol (Nguyen et al., Section 3.1)."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


IMG_EXTS = {".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG", ".bmp", ".BMP"}


def load_class_map(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text())


def _list_images(folder: Path) -> list[Path]:
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.iterdir() if p.suffix in IMG_EXTS and p.is_file())


def index_plantvillage(root: Path, class_map: dict[str, Any]) -> list[dict[str, Any]]:
    records = []
    for cls in class_map["classes"]:
        for folder_name in cls["source_folders"]:
            for img in _list_images(root / folder_name):
                records.append({"path": str(img.resolve()), "label": int(cls["id"]), "class_name": cls["name"], "split": "pv"})
    return records


def index_plantdoc_test(root: Path, class_map: dict[str, Any]) -> list[dict[str, Any]]:
    """Paper: PlantDoc test split unchanged as primary cross-dataset evaluation."""
    records = []
    test_root = root / "test"
    for cls in class_map["classes"]:
        for folder_name in cls["target_folders"]:
            for img in _list_images(test_root / folder_name):
                records.append({"path": str(img.resolve()), "label": int(cls["id"]), "class_name": cls["name"], "split": "plantdoc_test"})
    return records


def stratified_801010(records: list[dict[str, Any]], seed: int):
    by = {}
    for r in records:
        by.setdefault(r["label"], []).append(r)
    train, val, test = [], [], []
    rng = random.Random(seed)
    for lab in sorted(by):
        items = list(by[lab])
        rng.shuffle(items)
        n = len(items)
        n_train = int(round(n * 0.8))
        n_val = int(round(n * 0.1))
        # remainder to test; ensure non-empty when possible
        if n >= 3:
            n_train = max(1, n_train)
            n_val = max(1, min(n_val, n - n_train - 1))
            n_test = n - n_train - n_val
            if n_test < 1:
                n_val = max(1, n_val - 1)
                n_test = n - n_train - n_val
        else:
            n_train = max(1, n - 1)
            n_val = n - n_train
            n_test = 0
        train.extend(items[:n_train])
        val.extend(items[n_train : n_train + n_val])
        test.extend(items[n_train + n_val :])
    return train, val, test


def write_csv(records, path: Path) -> None:
    """Tab-separated: PlantVillage paths contain commas (e.g. Pepper,_bell___healthy)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        f.write("path\tlabel\tclass_name\tsplit\n")
        for r in records:
            f.write(f"{r['path']}\t{r['label']}\t{r['class_name']}\t{r['split']}\n")


def read_csv(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open() as f:
        header = f.readline()
        delim = "\t" if "\t" in header else ","
        for line in f:
            parts = line.rstrip("\n").split(delim)
            if len(parts) < 4:
                # legacy comma files with commas inside path: split from the right
                path_s, label, class_name, split = line.rstrip("\n").rsplit(",", 3)
            else:
                path_s, label, class_name, split = parts[0], parts[1], parts[2], parts[3]
            rows.append({"path": path_s, "label": int(label), "class_name": class_name, "split": split})
    return rows


def paper_preprocess(image_size: int):
    """Resize shorter side to 1.15 * target, then center-crop to target (paper Sec 3.1)."""
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    short = int(round(image_size * 1.15))
    return transforms.Compose(
        [
            transforms.Resize(short),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )


class ImageDataset(Dataset):
    def __init__(self, records, transform):
        self.records = records
        self.transform = transform

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        rec = self.records[idx]
        img = Image.open(rec["path"]).convert("RGB")
        return self.transform(img), rec["label"], rec["path"]
