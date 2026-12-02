# Execution Status Audit

**Audit date:** 2026-11-27  
**Mode:** READ-ONLY (no training / feature extraction started)  
**Primary root:** `/DATA/ramendra_2511ai39/Agriculture_project/Baseline_implementation`  
**Heavy artifacts:** `/tmp/ramendra_agriculture_baseline/{Frozen_Foundation_Features_Nguyen_SAT_2026,DG_PLDR_Zhan_EAAI_2025}/`  
Project `results/`, `checkpoints/`, and `logs/` are **symlinks** into that `/tmp` tree (not under a nested `Baseline_implementation/` folder).

---

## Process / resource snapshot (audit time)

| Check | Finding |
|---|---|
| Baseline_implementation Python trainers | **None running** (historical EXIT=0 only) |
| Unrelated tmux | `nguyen_vitl`, `plantdg_*`, `echotraffic` — **not** Baseline_implementation jobs |
| GPU (nvidia-smi) | GPU0 16.5/32 GB used; GPU1 13.9; GPU2 18.0; GPU3 27.9 GB / 100% util (unrelated) |
| `/DATA` disk | **6.4 GB free** (critical) |
| `/tmp` disk | ~14 GB free |

---

## Relationship to `/DATA/neetu_2422cs24/Research/Agriculture_project/`

| Item | Assessment |
|---|---|
| Content | Sibling research checkout (`Agriculture_Proj-main`) with its own `Code/`, frozen DINOv2 **ViT-L** pipeline |
| Overlap with this audit | **None for metrics.** Different code root, different backbone (ViT-L vs ViT-B), different result trees |
| Action | **Do not combine** neetu metrics with Baseline_implementation results |

---

## Verified execution-status table

| Experiment | Feature extraction | Training/probe | Checkpoint | Evaluation | Metrics available | Status |
|---|---|---|---|---|---|---|
| Nguyen DINOv2-B **224** linear probe | Complete (4 splits; n=29494/3686/3686/236) | Complete (sklearn LR joblib) | Probe joblib present | PlantDoc + PV val/test reports | Yes; recomputed from features+joblib | **COMPLETED** |
| Nguyen DINOv2-B **518** linear probe | Complete (4 splits; same n; EXIT=0 logs) | Complete (`probe_EXIT=0`) | Probe joblib present | PlantDoc + restricted eval | Yes; recomputed from features+joblib | **COMPLETED** |
| Nguyen crop-gated probe | N/A | N/A | N/A | N/A | N/A | **NOT STARTED** (method **not in paper**) |
| DG-PLDR ResNet-50 baseline | N/A (end-to-end) | 200/200 epochs; EXIT=0 | best+last `.pth` | final_target + source_val | Yes | **COMPLETED** (public-fallback protocol) |
| DG-PLDR SSD-only | N/A | 200/200; EXIT=0 | best+last | final_target | Yes | **COMPLETED** (public-fallback) |
| DG-PLDR LPMS-only | N/A | 200/200; EXIT=0 | best+last | final_target | Yes | **COMPLETED** (public-fallback) |
| DG-PLDR full SSD+LPMS | N/A | 200/200; EXIT=0 | best+last | final_target | Yes | **COMPLETED** (public-fallback) |
| DG-PLDR smoke | N/A | 1 epoch limited | yes | yes | yes | **COMPLETED** as smoke only — **not a paper result** |
| Official DG-Plant / email packs | — | — | — | — | — | **NOT STARTED** (data blocker) |

Statuses follow the required vocabulary. “COMPLETED” for DG-PLDR means stages finished under the **public PlantVillage→PlantDoc reconstruction**, not that official DG-Plant table reproduction is complete.

---

## Evidence paths (Nguyen)

### 224

| Artifact | Path |
|---|---|
| Features | `/tmp/ramendra_agriculture_baseline/Frozen_Foundation_Features_Nguyen_SAT_2026/features/res224_seed42/{pv_train,pv_val,pv_test,plantdoc_test}.pt` (n=29494/3686/3686/236) |
| Probe | `.../results/frozen_dinov2b_linear_224/seed_42/logistic_regression.joblib` |
| Summary | `.../summary.json` |
| Predictions | `.../plantdoc_predictions.tsv` (236 rows: path,label,pred) |
| Full metrics | `.../metrics.json` |
| Preserve marker | `.../PRESERVED.txt` |
| Log | `.../logs/linear_probe_224.log`, `full_reproduction.log` |

**Independent recompute (2026-11-27):** features+joblib **and** TSV → PlantDoc acc **0.4872881356**, macro-F1 **0.4796461170**, N=**236**, 27 classes — matches `summary.json` / `metrics.json` exactly. Paper extract also states PlantDoc test = **236 images, 27 classes**.

### 518

| Artifact | Path |
|---|---|
| Features | `/tmp/.../Frozen_.../features/res518_seed42/*.pt` (all four splits; same n) |
| Probe | `.../results/frozen_dinov2b_linear_518/seed_42/logistic_regression.joblib` |
| Summary | `.../summary.json` |
| Stage exits | `.../logs/run_518.log`: extract_*_EXIT=0, probe_EXIT=0, DONE `2026-11-24T03:33:51+05:30` |

**Independent recompute:** PlantDoc acc **0.4915254237**, macro-F1 **0.4664897351**, N=**236**, matches summary + TSV.

---

## Evidence paths (DG-PLDR)

Root: `/tmp/ramendra_agriculture_baseline/DG_PLDR_Zhan_EAAI_2025/`  
Sequential log: `logs/sequential_experiments.log`

```
TRAIN_baseline_resnet50_full_EXIT=0  2026-11-24T10:36:16+05:30
TRAIN_dgpldr_ssd_only_EXIT=0         2026-11-25T06:57:26+05:30
TRAIN_dgpldr_lpms_only_EXIT=0        2026-11-25T19:34:20+05:30
TRAIN_dgpldr_ssd_lpms_full_EXIT=0    2026-11-26T14:39:54+05:30
DONE 2026-11-26T14:39:54+05:30
```

Each full run (`results/{run}/seed_42/`): `history.json` length **200**, `final_target/metrics.json`, and `checkpoints/{run}/seed_42/{best_model,last_checkpoint}.pth` (~189 MB).

| Run | Target acc | Target macro-F1 |
|---|---:|---:|
| baseline_resnet50_full | 0.17197 | 0.13290 |
| dgpldr_ssd_only | 0.17547 | 0.14481 |
| dgpldr_lpms_only | 0.12189 | 0.09156 |
| dgpldr_ssd_lpms_full | 0.14984 | 0.11883 |

Target N = **2576** (`dataset/splits/split_meta.json`; blocker_note: official DG-Plant email-gated; public reconstruction used).

---

## Incomplete / uncertain items

1. **Official Zhan benchmarks** still absent → numerical match to Table 9 DG-Plant is **not** protocol-comparable.
2. **Nguyen multi-seed means** (±) not reproduced (seed 42 only).
3. **Crop-gated training head** not implemented (correctly: absent from Nguyen paper).
4. Artifacts live under **`/tmp`** — risk of loss on reboot; durable copy not verified on `/DATA`.
5. DG-PLDR predictions CSV per-image not separately exported (metrics JSON + history only).
6. No active Baseline_implementation process at audit time (historical runs finished).
