# Nguyen et al. (2026) — Paper Comparison

**Paper:** “From laboratory to field: Frozen foundation-model features toward robust plant disease recognition.”  
**Venue:** Smart Agricultural Technology (SAT), 2026.  
**Source of paper numbers:** `/DATA/ramendra_2511ai39/Agriculture_project/Baseline_implementation/_paper_extracts/frozen_full.txt` (foundation backbone table: DINOv2-B 518/224 rows; also states PlantDoc test = 236 images, 27 classes).

---

## 1. Paper methodology (verified from extract)

| Aspect | Paper |
|---|---|
| Task | Lab→field plant disease recognition |
| Backbone | Frozen DINOv2 ViT-B/14 (and others) |
| Features | CLS token |
| Classifier | Linear probe (logistic regression) |
| Resolutions reported for DINOv2-B | **224** and **518** |
| Source | PlantVillage |
| Target | PlantDoc (overlapping / filtered classes) |
| Primary metrics | Accuracy, Macro-F1 |
| Extra analyses | Retention / restricted crop-species subsets (not a crop-gated training method) |

Paper DINOv2-B (from Table 2 extract):

| Resolution | Accuracy | Macro-F1 |
|---|---:|---:|
| 224 | **48.3%** | **45.5%** |
| 518 | **51.1%** | **49.5%** |

---

## 2. Our verified reproduction results

Independent recompute from features + `logistic_regression.joblib` (seed 42):

| Config | Acc | Macro-F1 | N | Classes in eval |
|---|---:|---:|---:|---|
| DINOv2-B 224 | **48.7288%** | **47.9646%** | 236 | 27-class DG-Plant map; PlantDoc filtered |
| DINOv2-B 518 | **49.1525%** | **46.6490%** | 236 | same |

PlantVillage source validation (from saved `summary.json` / metrics):

| Config | PV val Acc | PV val Macro-F1 |
|---|---:|---:|
| 224 | ~99.19% | ~98.70% |
| 518 | (saved in summary; near-ceiling, same protocol) | |

Evidence roots:

- `/tmp/ramendra_agriculture_baseline/Frozen_Foundation_Features_Nguyen_SAT_2026/results/frozen_dinov2b_linear_224/seed_42/`
- `/tmp/ramendra_agriculture_baseline/Frozen_Foundation_Features_Nguyen_SAT_2026/results/frozen_dinov2b_linear_518/seed_42/`
- Features: `.../features/res{224,518}_seed42/plantdoc_test.pt`

---

## 3. Numerical comparison (verified only)

| Model/configuration | Our accuracy | Paper accuracy | Difference (pp) | Our Macro-F1 | Paper Macro-F1 | Difference (pp) | Evaluation N |
|---|---:|---:|---:|---:|---:|---:|---:|
| DINOv2-B 224 | 48.73% | 48.30% | **+0.43** | 47.96% | 45.50% | **+2.46** | 236 |
| DINOv2-B 518 | 49.15% | 51.10% | **−1.95** | 46.65% | 49.50% | **−2.85** | 236 |

Differences are percentage points. No claim of statistical significance (single seed; no CI).

---

## 4. Protocol compatibility

| Factor | Paper | Ours | Match? |
|---|---|---|---|
| Frozen DINOv2-B CLS + LR | Yes | Yes | **Yes** |
| Resolutions 224 / 518 | Yes | Yes | **Yes** |
| PlantDoc target eval | Yes (236 / 27) | Yes (236 / 27) | **Yes** on N and class count |
| Eval sample count | **236** (paper text) | **236** (features+TSV) | **Yes** |
| Multi-seed mean ± std | e.g. 51.1 ± 0.7% @518 | Seed **42 only** | **Partial** |
| Macro-F1 definition | Standard macro | sklearn macro | **Likely yes** |
| Crop-gated training | **Not in paper** | Not trained | **N/A / correctly omitted** |
| Retention / restricted-3 | Paper analysis | Scripts/eval present in repo | **Partial** (use only if metrics files verified for that subset) |

**Conclusion on comparability:** Method and eval N (**236 / 27**) match the paper text. Remaining uncertainty is mainly **multi-seed aggregation** (paper reports ±) and exact image-list identity vs our split files — not the headline sample count.

---

## 5. Missing experiments / artifacts

1. Multi-seed aggregation matching paper reporting.
2. Confirmation of exact PlantDoc image list / class retention vs paper supplementary.
3. Durable archival of `/tmp` features+probes onto `/DATA` (disk currently ~6 GB free).
4. Other backbones in paper Table 2 (only DINOv2-B audited here).

---

## 6. Scientific reading

- **224:** Within ~0.4 pp accuracy of paper; Macro-F1 **higher** than paper (+2.5 pp). Consistent with successful method reproduction under a close protocol.
- **518:** Below paper (~2 pp acc / ~3 pp F1). Possible causes: different preprocessing/resize, class filter, LR solver settings, or seed variance — **not** proven without controlled ablation.
- Small target **N=236** → high variance; do not over-interpret small gaps.
- Near-ceiling PV validation (~99%) with mid-40s PlantDoc accuracy is expected under strong lab→field shift (supports DG motivation; not evidence of target overfitting in the probe).
