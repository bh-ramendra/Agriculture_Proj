# Non-destructive execution audit — 2026-11-23 evening

## Frozen DINOv2 (Nguyen et al.)

| Item | Status | Location |
|---|---|---|
| Features 224 (train/val/test/plantdoc) | **Complete** | `dataset/processed/features/res224_seed42/*.pt` |
| Linear probe 224 | **Complete** | `results/frozen_dinov2b_linear_224/seed_42/` |
| PlantDoc acc / macro-F1 | **0.4873 / 0.4796** | vs paper 0.483 / 0.455 |
| Predictions + reports | **Present** | `plantdoc_predictions.csv`, `*_classification_report.txt` |
| Features / probe 518 | **Missing** (skipped with `SKIP_518=1`) | — |
| Crop-gated probe | **Not in paper** (0 hits for crop-gat/gating/gated) | See note below |
| Paper restricted-3 + retention metrics | **Missing** (evaluation-only; can run on saved preds) | — |

### Crop-gate decision (scientific)

Nguyen et al. does **not** describe a crop-gated classifier. Crop-related content is **evaluation**: full-27 accuracy, restricted-3 accuracy, and taxonomic retention ρ. Inventing a crop-gated head would violate exact-reproduction rules. This run implements paper metrics instead of a non-existent architecture.

## DG-PLDR (Zhan et al.)

| Item | Status |
|---|---|
| Public PV→PlantDoc splits | Present (`dataset/splits/`) |
| Smoke only | `results/smoke_dgpldr/seed_0/` — **not** a paper reproduction |
| baseline / SSD / LPMS / full 200-ep | **Not started** |
| Official email-gated benchmarks | Still unavailable |

## Resources

- GPU free (audit time): GPU0 ~16 GB, GPU2 ~18 GB usable; GPU1/3 busy
- `/DATA` free ~37 GB; `/tmp` artifacts still primary for heavy files

## Execution plan (missing only)

1. Snapshot/annotate Frozen 224 (no rerun).
2. Add retention/restricted-3 eval on saved 224 predictions.
3. nohup Frozen 518 extract + probe on free GPU.
4. Sequentially nohup DG-PLDR: baseline → ssd_only → lpms_only → full.
5. Update comparison tables; never claim smoke as reproduction.
