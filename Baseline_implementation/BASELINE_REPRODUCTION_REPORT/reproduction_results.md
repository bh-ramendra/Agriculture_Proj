# Reproduction results (living document)

Fill after experiments complete. Do not invent numbers.

## Environment snapshot

- conda env: `plantdg` (PyTorch 1.10.2+cu111, torchvision 0.11.3)
- GPUs: 4× Tesla V100 32GB (shared; often near capacity)
- Artifact root: `/tmp/ramendra_agriculture_baseline/`

## Paper 1 — DG-PLDR

### Official DG-Plant published (ResNet-50 Full, from paper tables — for reference)

Exact cells will be transcribed into comparison tables after reading Table 2/11/12 from the PDF extract during evaluation. Official benchmark runs are **blocked** without email data.

### Public fallback PlantVillage→PlantDoc (this repo)

| Experiment | Acc | P | R | F1 | Notes |
|---|---:|---:|---:|---:|---|
| baseline_resnet50_full | TBD | TBD | TBD | TBD | |
| dgpldr_ssd_only | TBD | TBD | TBD | TBD | |
| dgpldr_lpms_only | TBD | TBD | TBD | TBD | |
| dgpldr_full | TBD | TBD | TBD | TBD | |

Classification: **faithful reimplementation on public data** (not exact official-benchmark reproduction).

## Paper 2 — Frozen DINOv2-B linear probe

| Experiment | Paper | Reproduced | Abs diff | Notes |
|---|---:|---:|---:|---|
| DINOv2-B @ 224 PlantDoc | 48.3% / 0.455 | **48.73% / 0.480** | +0.43 pp / +0.025 | seed 42; **preserved** |
| DINOv2-B @ 518 PlantDoc | 51.1% / 0.495 | running | — | nohup GPU2 |
| Crop-gated probe | — | **not in paper** | — | retention/restricted eval done instead |

### Dataset verification (done)

- PlantDoc test matched classes: **236** (paper: 236)
- PlantVillage matched: 36,866; 80/10/10 → 29,494 / 3,686 / 3,686

### 224 restricted / retention (paper Sec 4.5)

- Restricted-within-crop acc: 0.589
- Retention ρ: 0.843
- Apple restricted-3: 0.621
