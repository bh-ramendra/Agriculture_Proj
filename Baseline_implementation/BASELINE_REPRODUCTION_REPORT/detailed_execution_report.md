# Detailed baseline execution report

**Updated:** 2026-11-23 19:30 IST  
**Root:** `/DATA/ramendra_2511ai39/Agriculture_project/Baseline_implementation/`

---

## 1. Non-destructive audit summary

| Asset | Status |
|---|---|
| Frozen 224 features (all splits) | Preserved — **do not rerun** |
| Frozen 224 linear probe | **Complete** |
| Frozen 224 predictions / reports | Preserved (rewrote TSV-safe preds) |
| Frozen 518 | **Running** (`logs/run_518.pid`) |
| Crop-gated probe | **Not in Nguyen paper** — not invented |
| Paper retention / restricted-3 eval @224 | **Complete** |
| DG-PLDR smoke | Historical only — not counted as reproduction |
| DG-PLDR baseline 200-ep | **Running** on GPU0 |
| DG-PLDR SSD / LPMS / full | Queued after baseline in same nohup |

---

## 2. Priority 1 — Preserved Frozen 224 results

**Directory:** `Frozen_Foundation_Features_Nguyen_SAT_2026/results/frozen_dinov2b_linear_224/seed_42/`

| File | Role |
|---|---|
| `summary.json` | Headline metrics |
| `metrics.json` | Full split metrics + confusion matrices |
| `logistic_regression.joblib` | Probe checkpoint |
| `plantdoc_predictions.tsv` | Recoverable predictions |
| `*_classification_report.txt` | Per-split reports |
| `restricted_from_features.json` | Paper restricted / retention eval |
| `retention_restricted_metrics.json` | Per-crop retention |
| `experiment_config.yaml` | Frozen config snapshot |
| `PRESERVED.txt` | Marker — do not overwrite |

**Features:** `dataset/processed/features/res224_seed42/{pv_train,pv_val,pv_test,plantdoc_test}.pt`

### Comparison vs Nguyen et al. (seed 42, PlantDoc test n=236)

| Metric | Paper (DINOv2-B @224) | Reproduced | Abs diff |
|---|---:|---:|---:|
| Accuracy | 48.3% | **48.73%** | +0.43 pp |
| Macro-F1 | 45.5% | **47.96%** | +2.46 pp |

**Classification:** Faithful protocol match on public PlantVillage→PlantDoc; single seed (paper often reports 3-seed mean). **Not claimed as multi-seed exact reproduction.**

### Paper crop-related metrics (eval only; not a gated head)

| Metric | Value |
|---|---:|
| Full-27 acc | 0.487 |
| Restricted (true-crop masked logits) | 0.589 |
| Global retention ρ | 0.843 |
| Apple restricted-3 | 0.621 |
| Apple retention | 0.759 |

**Crop-gated probe:** Full-text search of Nguyen et al. finds **0** occurrences of crop-gate/gating/gated. The paper’s crop analysis is **taxonomic retention + restricted-k evaluation**. Implementing a trainable crop-gated head would be an invention; it was correctly omitted.

---

## 3. Priority 2 — Frozen remaining work

| Task | Status | How to monitor |
|---|---|---|
| 518 extract + linear probe | **nohup running** GPU2 | `tail -f .../logs/nohup_518.log` |
| PID | see `logs/run_518.pid` | `ps -p $(cat logs/run_518.pid)` |

Paper headline @518: **51.1% / 49.5 macro-F1**. Will fill after job exit code 0.

---

## 4. Priority 3 — DG-PLDR

**Protocol note:** Official DG-Plant packs remain email-gated. Running **public PlantVillage→PlantDoc 27-class fallback** with paper hyperparameters (SGD 0.045, 200 epochs, λ=0.1, m=0.99, τ=0.8). This is a **faithful reimplementation on public data**, not exact official-benchmark table reproduction.

| Experiment | Config | Status |
|---|---|---|
| ResNet-50 CE baseline | `baseline_resnet50.yaml` | **Training** (GPU0) |
| SSD-only | `dgpldr_ssd_only.yaml` | Queued |
| LPMS-only | `dgpldr_lpms_only.yaml` | Queued |
| Full SSD+LPMS | `dgpldr_full.yaml` | Queued |

Monitor: `tail -f DG_PLDR_Zhan_EAAI_2025/logs/nohup_sequential.log`  
PID: `logs/run_sequential.pid`

Smoke (`smoke_dgpldr`) is **excluded** from paper comparison tables.

---

## 5. GPU allocation (at launch)

| GPU | Job | Free mem at start |
|---|---|---|
| 0 | DG-PLDR sequential | ~16 GB |
| 2 | Frozen 518 extract | ~18 GB |

Jobs use separate GPUs; not oversubscribed against each other.

---

## 6. Honesty labels

| Claim | Label |
|---|---|
| Frozen 224 linear probe numbers above | Measured, preserved |
| Frozen 518 | In progress — no result yet |
| Crop-gated as in Nguyen paper | **N/A — not described** |
| DG-PLDR vs EAAI tables | Unreproduced until official packs + full runs finish |
| Smoke DG-PLDR | Not a reproduction |

---

## 7. Commands for the researcher

```bash
# Frozen 518
tail -f Baseline_implementation/Frozen_Foundation_Features_Nguyen_SAT_2026/logs/nohup_518.log
# DG-PLDR
tail -f Baseline_implementation/DG_PLDR_Zhan_EAAI_2025/logs/nohup_sequential.log
nvidia-smi
```

After both exit 0, update `reproduction_results.md` with 518 summary and DG target metrics from each `results/*/seed_42/final_target/metrics.json`.
