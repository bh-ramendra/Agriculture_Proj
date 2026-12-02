# Dataset inventory

## Shared environment constraints

| Resource | Observation |
|---|---|
| `/DATA` disk | ~7.6T, **~1.3G free (100%)** — cannot re-download large archives |
| Artifact store | `/tmp/ramendra_agriculture_baseline/` (~16G free on `/`) |
| Existing clones | `Agriculture_project/Resource/github/{PlantVillage-Dataset,PlantDoc-Dataset,AppleLeaf9,DG-PLDR}` |

## Paper 1 — DG-PLDR

| Dataset | Access | Local status |
|---|---|---|
| Official DG-Plant / Apple / Citrus / Rice / Tomato / Wheat packs | Email `seabearlmx@gmail.com` (org email) | **MISSING — BLOCKER for exact tables** |
| PlantVillage color | Public GitHub | Symlinked |
| PlantDoc | Public GitHub | Symlinked |
| AppleLeaf9 | Public GitHub | Symlinked (for future DG-Apple reconstruction) |

Public fallback label space: 27-class list from official `resnet_50_dg_plant.py`.

## Paper 2 — Frozen foundation features

| Dataset | Role | Local status |
|---|---|---|
| PlantVillage | Source 80/10/10 | Symlinked |
| PlantDoc test | Primary field eval | Symlinked |
| Plant Pathology 2021 | Optional second field set | **Not downloaded** (disk; optional) |
| DINOv2 ViT-B/14 weights | Frozen backbone | Via `scripts/download_weights.sh` → `/tmp/.../models/` |

## Verification

Run each project's `scripts/verify_datasets.sh` and inspect `dataset/metadata/verify_report.json`.
