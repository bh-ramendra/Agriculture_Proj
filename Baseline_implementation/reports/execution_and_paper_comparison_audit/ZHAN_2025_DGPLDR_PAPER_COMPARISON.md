# Zhan et al. (2025) — DG-PLDR Paper Comparison

**Paper:** “Domain generalization plant leaf disease recognition: Toward from laboratory to field.”  
**Venue:** Engineering Applications of Artificial Intelligence (EAAI), 2025.  
**Method:** DG-PLDR (SSD + LPMS; related components SSD / LPMB / LPMS; SDPM discussed as prior/baseline style).  
**Paper numbers source:** `/DATA/ramendra_2511ai39/Agriculture_project/Baseline_implementation/_paper_extracts/dgpldr_full.txt` (DG-Plant RN50 base/Ours Full rows).

---

## 1. Paper methodology (from extract)

| Aspect | Paper |
|---|---|
| Goal | Domain generalization for plant leaf disease (lab→field) |
| Backbone (reported baselines) | ResNet-50 among others |
| Components | **SSD**, **LPMS** (and LPMB variants); full **DG-PLDR** = SSD + LPMS |
| Official benchmarks | **DG-Plant** and related packs (email / request gated in practice) |
| Metrics | Accuracy, Macro-F1 (target domain) |
| DG-Plant RN50 **base** Full (paper table) | Acc **31.5%**, F1 **17.2%** |
| DG-Plant RN50 **Ours** (DG-PLDR) Full | Acc **42.3%**, F1 **35.1%** |

**Important:** Official DG-Plant splits/lists used in the paper are **not** available in this workspace. Public PlantVillage + PlantDoc reconstruction was used instead.

---

## 2. Component-wise reproduction status (this repo)

Configs inspected:

- `configs/baseline_resnet50.yaml`
- `configs/dgpldr_ssd_only.yaml`
- `configs/dgpldr_lpms_only.yaml`
- `configs/dgpldr_full.yaml` (ssd_lpms_full)
- `configs/smoke.yaml`

| Method | Training started | Finished (200 ep) | Best ckpt | Final/last ckpt | Target eval | Metrics | Status |
|---|---|---|---|---|---|---|---|
| ResNet-50 baseline | Yes | Yes | Yes | Yes | Yes | Yes | **COMPLETED** (public fallback) |
| SSD-only | Yes | Yes | Yes | Yes | Yes | Yes | **COMPLETED** (public fallback) |
| LPMS-only | Yes | Yes | Yes | Yes | Yes | Yes | **COMPLETED** (public fallback) |
| Full SSD+LPMS | Yes | Yes | Yes | Yes | Yes | Yes | **COMPLETED** (public fallback) |
| Smoke | Yes | 1-ep smoke | Yes | Yes | Yes | Yes | Smoke only |
| SDPM exact paper | Partial / simplified path in code | — | — | — | — | — | **UNVERIFIED as paper-faithful** |

Evidence root:

`/tmp/ramendra_agriculture_baseline/DG_PLDR_Zhan_EAAI_2025/results/{run}/seed_42/`  
Checkpoints: `/tmp/ramendra_agriculture_baseline/DG_PLDR_Zhan_EAAI_2025/checkpoints/{run}/seed_42/`

Target N = **2576** (PlantDoc train+test pool under reconstructed 27-class map).  
Source-val Macro-F1 ≈ **0.994–0.996** for all full runs (severe train/val vs target gap).

---

## 3. Verified numerical comparison

| Method | Our accuracy | Paper accuracy | Our Macro-F1 | Paper Macro-F1 | Protocol comparable? | Reproduction status |
|---|---:|---:|---:|---:|---|---|
| ResNet-50 baseline | **17.20%** | **31.5%** (DG-Plant base Full) | **13.29%** | **17.2%** | **NO** — public fallback ≠ official DG-Plant | Run complete; **not** paper-table reproduction |
| SSD-only | **17.55%** | NOT AVAILABLE | **14.48%** | NOT AVAILABLE | NO | Ablation complete; no matched official SSD-only table row used here |
| LPMS-only | **12.19%** | NOT AVAILABLE | **9.16%** | NOT AVAILABLE | NO | Ablation complete; protocol-limited |
| Full SSD+LPMS / DG-PLDR | **14.98%** | **42.3%** (RN50 Ours Full) | **11.88%** | **35.1%** | **NO** | Absolute gap not interpretable under protocol mismatch |
| SDPM (exact) | NOT AVAILABLE | Paper prior | NOT AVAILABLE | — | NO | Do **not** label repo SDPM as exact paper SDPM without architecture/loss audit sign-off |

Paper absolute numbers must **not** be subtracted from our numbers as if they share a split. Gap of ~14 pp vs 31.5% is **protocol mismatch**, not proven underperformance of ResNet-50 alone.

---

## 4. Implementation fidelity assessment

| Claim | Assessment |
|---|---|
| End-to-end ResNet-50 DG training loop exists | **Yes** |
| SSD / LPMS toggles wired in configs | **Yes** (ablation runs completed) |
| Matches paper’s official DG-Plant evaluation | **No** (data blocker) |
| Exact SSD/LPMS mathematical identity with paper | **Approximated / unverified** until loss equations, schedules, and augmentations are line-checked against paper + official code (if any) |
| “Faithful paper reproduction” | **Not yet claimable** |
| “Working public-data ablation of SSD/LPMS-style modules” | **Claimable** with caveats |

Within our protocol, SSD-only slightly beats baseline (+0.35 pp acc); LPMS-only and full DG-PLDR underperform baseline. That pattern **cannot** be used to refute the paper without matched data and verified module fidelity.

---

## 5. Protocol mismatch checklist

| Factor | Paper (official) | Ours | Impact |
|---|---|---|---|
| Dataset pack | DG-Plant (gated) | Public PV + PlantDoc rebuild | **High** |
| Target N | Official test | 2576 reconstructed | High |
| Class mapping | Paper DG-Plant 27 | Local 27-name map | Medium–high |
| Preprocess / aug | Paper settings | Config YAML | Medium |
| Epochs / LR | Paper | 200 ep (configs) | Medium |
| Metric defs | Acc / Macro-F1 | Same names | Low if labels aligned |

---

## 6. What is missing for a faithful claim

1. Official DG-Plant (and related) packs from authors.
2. Exact split lists and class definitions.
3. Line-level loss/architecture parity review (SSD, LPMS, SDPM).
4. Matched hyper-parameters and multi-seed runs.
5. Export of per-image target predictions for independent metric audit (beyond metrics.json).
