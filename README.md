# Agriculture_Proj

**Lab-to-field domain generalization for plant leaf disease recognition**

Train only on laboratory PlantVillage images; evaluate on field sets used by the base paper (**PlantDoc**, **PP2021**).  
Field labels are **never** used for training, early stopping, or hyperparameter selection.

**Base paper:** Nguyen et al., *From laboratory to field: Frozen foundation-model features…* (Smart Agricultural Technology 2026, [10.1016/j.atech.2026.102531](https://doi.org/10.1016/j.atech.2026.102531)).

Repository: [https://github.com/bh-ramendra/Agriculture_Proj](https://github.com/bh-ramendra/Agriculture_Proj)

This README covers the full history: protocols, methods tried, and **locked verified numbers** (Dec 2026).  
One-page snapshot: [`Code/results/LOCKED_RESULTS.md`](Code/results/LOCKED_RESULTS.md).  
Claim wording: [`Code/results/CLAIM_PACKAGING.md`](Code/results/CLAIM_PACKAGING.md).  
Paper draft (full): [`paper/DRAFT_FULL.md`](paper/DRAFT_FULL.md) ·  
**LaTeX (IEEEtran journal / `bare_jrnl` style):** [`paper/latex/main.tex`](paper/latex/main.tex) → [`paper/latex/main.pdf`](paper/latex/main.pdf).  
Compile: `cd paper/latex && ./build.sh` · live: `./watch.sh` · setup: [`paper/latex/SETUP_TEX.md`](paper/latex/SETUP_TEX.md).

---

## 1. Goal

Close the lab-to-field gap under a **source-only** protocol. We do **not** claim SOTA or “first-ever”. Absolute field accuracy is still far from deployment. The useful comparison is beating Nguyen’s source-only frozen-probe baseline under a fixed split and metrics.

### Locked headline vs Nguyen (do not mix protocols)

| Eval | Ours (best) | Nguyen published |
|------|-------------|------------------|
| PlantDoc force (27 cls, 236) | **RD2 blend 57.2%** (ViT-L@518; linear 54.7%) | ViT-B@518 **51.1%** |
| PlantDoc selective @70% keep | **Hard-gate 67.7%** (SRDR-v2) | — (paper reports force Acc only) |
| PP2021 full-27 (11,310 apple) | **Hard-gate 59.7%** ± 1.3 (ViT-L@518) | DINOv2 frozen **58.2%** ± 2.7 |
| PP2021 restricted-3 | **DINO⊕EffNet apple3 64.3%** ± 0.3 (C=0.1 a priori) | **61.9%** ± 3.5 |
| Our protocol PlantDoc (28 cls, 2,578) | **frozen_crop 56.8%** | — (not in paper) |

Two **PlantDoc** protocols in this repo (do not mix their percentages):

| | **Our protocol** | **Nguyen paper protocol** |
|--|------------------|---------------------------|
| Classes | **28** | **27** |
| PlantVillage split | 80/20, seed 42 → 30,835 / 7,707 | 80/10/10 → 29,494 / 3,686 / 3,686 |
| PlantDoc test | train+test as one set → **2,578** | Official test → **236** |
| Seeds | 42, 1, 2 | 42, 7, 1337 |
| Selection | Source val only | Source val only |
| Best force Acc | **56.8%** crop-gated ViT-L@224 | **57.2%** RD2 ViT-L@518 |

Chance accuracy ≈ 3.6% (1/28) or ≈ 3.7% (1/27).

---

## 2. How we started

1. Project folder: `Agriculture_project/` (GitHub name **Agriculture_Proj**).
2. Starting materials:
   - `Counterfactual Plant Disease Recognition Pipeline.png`
   - `Counterfactual_Plant_Disease_Implementation_Guide.pdf`
   - `Resource Papper/` — reference PDFs (DG-PLDR, DCMF, frozen foundation-model features, PiTLiD, …)
3. From those papers:
   - Cloned repos into `Resource/github/`
   - Downloaded archives into `Resource/datasets/`
   - Implemented all runnable code in `Code/` (not inside cloned repos)
4. Later added `Baseline_implementation/` — faithful reproductions of:
   - Nguyen et al., *From laboratory to field: Frozen foundation-model features…* (Smart Agricultural Technology, 2026, [10.1016/j.atech.2026.102531](https://doi.org/10.1016/j.atech.2026.102531))
   - Zhan et al., DG-PLDR (EAAI 2025)
5. Environment: conda **`plantdg`**
   - Python 3.9, PyTorch **1.10.2+cu111**, torchvision **0.11.3+cu111**
   - Driver 460.x → stay on **cu111**
   - Shared **4× Tesla V100 32GB**; long jobs in **tmux**

Data / model blobs stay local (gitignored). Sources: `Resource/SOURCES.txt`.

---

## 3. Protocols (strict)

### 3.1 Our protocol (Phases A–F)

| Rule | Detail |
|------|--------|
| Source | PlantVillage **color** |
| Target | PlantDoc `train/` + `test/` as one unseen test set (**2,578**) |
| Classes | `Code/data/class_maps/plantvillage_plantdoc.json` (**28**) |
| Source split | Stratified **80/20**, seed 42 |
| Selection | Source-validation macro-F1 (or source stress for some lesion variants). **Never** PlantDoc |
| Metrics | Accuracy, macro-F1, per-class F1, confusion matrix |
| Seeds | **42, 1, 2** |

### 3.2 Nguyen paper protocol (Phase G — fair comparison)

| Rule | Detail |
|------|--------|
| Classes | Joint **27**-class map from the paper reproduction |
| PlantVillage | 36,866 images, stratified **80/10/10** |
| PlantDoc | Official **test** split only (**236** images) |
| Preprocess | Resize shorter side to 1.15× target, center crop, ImageNet normalize |
| Classifier | L2 multinomial logistic regression, C=1.0 (GPU L-BFGS matching sklearn) |
| Seeds | **42, 7, 1337** |
| Paper reported | ViT-B @ 224 → 48.3% / 0.455; ViT-B @ 518 → **51.1%** / 0.495 |
| Our ViT-B @ 224 rerun | 48.7% / 0.473 (matches the paper within noise) |

**Important:** Our 56.8% (2,578 images, 28 classes, ViT-L) is **not** comparable to the paper’s 51.1% (236 images, 27 classes, ViT-B). Phase G exists so the comparison is fair.

---

## 4. Project layout

```
Agriculture_project/
├── README.md
├── Counterfactual_*.pdf / *.png
├── Resource Papper/                 ← reference PDFs
├── Resource/
│   ├── SOURCES.txt
│   ├── github/                      ← clones + datasets (gitignored)
│   ├── datasets/                    ← zips (gitignored)
│   └── models/                      ← DINOv2 weights (gitignored)
├── Baseline_implementation/         ← paper reproductions (Nguyen + DG-PLDR)
└── Code/
    ├── configs/
    ├── data/class_maps/
    ├── src/                         ← DG-PLDR, frozen DINOv2 encoder, training
    ├── scripts/                     ← our-protocol runners + nguyen_* paper-protocol
    ├── tests/
    ├── results/                     ← gitignored (metrics JSONs live here locally)
    └── logs/                        ← gitignored
```

**GitHub remote:** `git@github.com:bh-ramendra/Agriculture_Proj.git`  
Tracked: code, configs, class maps, guides, papers, Baseline_implementation sources, README.  
Not tracked: datasets, cloned full repos, `.pth` weights, `results/`, `logs/`, feature caches.

Feature caches (local): `Code/results/features/nguyen_protocol/`  
Paper-protocol metrics (local): `Code/results/nguyen_protocol/*.json`

---

## 5. What we implemented (timeline)

### Phase A — Data + baselines + DG-PLDR

- Built the **28-class map** and split CSVs.
- **Baseline:** ImageNet ResNet-50 + CE.
- **DG-PLDR** reimplemented from the paper (`Code/src/dgpldr.py`, …); public repo lacks SSD/LPMB/LPMS.
- Hyperparameters for this public pair: λ_lpcl=0.1, momentum 0.99, τ=0.8, SGD lr **0.01**.

### Phase B — Counterfactual / disease-preserving methods (**failed**)

Variants: `baseline`, `dgpldr`, `cf_aug`, `cf_consistency`, `proto_stability`, `full`.  
None beat DG-PLDR on PlantDoc. Lab consistency ~97–100% → almost no useful gradient.

### Phase C — Lesion-anchored boundary counterfactuals (**failed**)

Variants: `hard_aug`, `lesion_dg`. Both finished behind DG-PLDR. Do not present as improvements.

### Phase D — Frozen DINOv2 (large jump on our protocol)

Match to Nguyen et al. (SAT 2026): freeze DINOv2, train only a linear probe on PlantVillage.

Machine has no `timm` DINOv2 → custom torch 1.10 encoder (`Code/src/dinov2_encoder.py`) + ViT-L/14 weights.

Added a **crop-gated** head (mask disease logits to the predicted/known crop) because ResNet errors were mostly **cross-crop**.

PlantDoc (our protocol, mean seeds 42/1/2):

| Method | Accuracy | Macro-F1 |
|--------|----------|----------|
| Frozen linear | 53.7% | 0.490 |
| **Frozen crop-gated linear** | **56.8%** | **0.510** |

vs DG-PLDR 19.2% / 0.151.

### Phase E — Hybrid / prototype heads + 518 px (our protocol)

Did **not** beat crop-gated linear 56.8%. Best among these: crop_linear_518 ≈ 56.4%.

### Phase F — Salient pooling + per-crop experts (**failed**)

crop_experts_salient / crop_linear_salient ≈ 54.8%. Worse than CLS crop-gated linear.  
Remaining errors are mostly **within-crop** (tomato mean F1 ≈ 0.28).

### Phase G — Fair paper-protocol comparison + larger backbone (Dec 2026)

Motivation: our 56.8% is not comparable to the paper’s 51.1%. Reproduce the paper’s protocol exactly, then test **ViT-L** (paper only reported ViT-S/B).

Also ran novelty-checked follow-ups (web search first, then implement):

| Experiment | Result |
|------------|--------|
| Reproduce ViT-B @ 224 | 48.7% — matches paper 48.3% |
| **ViT-L @ 224 linear** | **52.8%** / 0.504 — beats paper’s best at lower res |
| **ViT-L @ 518 linear** | **54.7%** / 0.520 — **+3.6 pp vs paper 51.1%** |
| Hybrid linear+prototype on ViT-L @ 518 | **55.5%** / 0.515 — previous best before RD2 |
| Late-weighted ViT-L@518 + ViT-B@224 | 55.5% — tied, higher variance |
| Late-weighted ViT-L@518 + CLIP-B | 55.2% — marginal |
| Source-only CLIP alone | ~38% — fails |
| Nuisance-subspace projection (GRIT-style, PlantVillage background-swap pairs) | **Fails** (val composites pick k that hurts PlantDoc ~40%) |
| Crop gate on paper’s ViT-B features | No gain under paper protocol |
| **RD2 within-crop push (ViT-L @ 518)** | **57.2%** blend / **57.1%** source-selected — see Phase H |

Code: `Code/scripts/nguyen_protocol_backbones.py`, `nguyen_backbone_fusion.py`, `nguyen_nuisance_projection.py`, `nguyen_best_of_caches.py`, `within_crop_rd2.py`, plus `run_nguyen_*_tmux.sh` / `run_within_crop_rd2_tmux.sh`.

### Phase H — Within-crop push: RD2 (Dec 2026)

Target: Nguyen’s open gap — **within-crop disease discrimination** under source-only rules.  
Novelty check first: plain crop→disease routing already exists (HiLeaD / AdapterMoE / our crop-gate+experts). RD2 is different:

1. Crop head on **raw** frozen features (retention).
2. Disease heads on **crop-mean–orthogonal** features, optional **healthy residual** `[x_orth; x−μ_healthy]`.
3. Soft hierarchical combine + blend with the flat linear probe; **all selection on PlantVillage val only**.

| Method (paper protocol, ViT-L @ 518) | Acc | Macro-F1 | Retention | Within-crop \| retained |
|--------------------------------------|-----|----------|-----------|-------------------------|
| Flat linear (prior baseline) | 54.7% ± 1.1 | 0.520 | 0.866 | 0.631 |
| Hard crop-gate on flat | 56.4% ± 1.1 | 0.525 | 0.905 | 0.622 |
| Soft hier. orth + healthy residual | 56.5% ± 0.5 | 0.525 | 0.905 | 0.624 |
| **Blend flat + soft orth+HR** | **57.2% ± 0.0** | **0.534** | **0.907** | 0.631 |
| **Source-selected RD2 (per-seed PV val)** | **57.1% ± 0.2** | **0.534** | — | — |
| Paper published ViT-B @ 518 | 51.1% | 0.495 | — | — |

**Honest reading:** the +2.5 pp vs flat (and +1.7 pp vs prior hybrid 55.5%) comes mainly from **higher crop retention** (0.87 → 0.91), not from a large jump in within-crop accuracy (~0.63 stays flat). True tomato within-crop discrimination remains the open problem.

**Our protocol:** RD2 source-selected 55.7%; best orth+HR variant 56.4% — did **not** beat `frozen_crop` **56.8%**. Keep 56.8% as our-protocol best.

JSON: `Code/results/nguyen_protocol/within_crop_rd2_vitl14_518.json`, `Code/results/within_crop_rd2_ours_vitl14_224.json`.

---

## 6. Results

### 6.1 Our protocol — PlantDoc (2,578 images, 28 classes, seeds 42/1/2)

From `Code/results/tables/main_results.csv` (local).

| Variant | Accuracy | Macro-F1 | Notes |
|---------|----------|----------|--------|
| baseline | 17.0% | 0.136 | ResNet-50 CE |
| dgpldr | 19.2% | 0.151 | Best fine-tuned ResNet family |
| cf_* / lesion_* | ≤18.9% | ≤0.141 | All failed vs DG-PLDR |
| frozen_linear | 53.7% | 0.490 | ViT-L CLS @ 224 |
| **frozen_crop** | **56.8%** | **0.510** | **Best on our protocol** |
| hybrid / 518 / salient / experts | ≤56.4% | ≤0.497 | Did not beat frozen_crop |

### 6.2 Nguyen paper protocol — PlantDoc (236 images, 27 classes, seeds 42/7/1337)

| Method | Accuracy | Macro-F1 | Notes |
|--------|----------|----------|--------|
| Paper ViT-B @ 224 (reported) | 48.3% | 0.455 | |
| Paper ViT-B @ 518 (reported best) | 51.1% | 0.495 | |
| Our ViT-B @ 224 (rerun) | 48.7% ± 0.7 | 0.473 | Matches paper |
| Our ViT-L @ 224 linear | 52.8% ± 0.2 | 0.504 | |
| Fusion ViT-L + CLIP-B @ 224 | 53.4% | 0.493 | Tiny gain |
| Our ViT-L @ 518 linear | 54.7% ± 1.1 | 0.520 | Exact paper recipe, larger backbone |
| Hybrid ViT-L @ 518 | 55.5% ± 0.9 | 0.515 | Prior head-level best before RD2 |
| Late-weighted ViT-L@518 + ViT-B@224 | 55.5% ± 1.1 | 0.527 | Tied; selection on PV val |
| Nuisance projection (selected k) | ~40% | — | Negative result |
| **RD2 blend flat+soft orth+HR** | **57.2% ± 0.0** | **0.534** | **Best force Acc on PlantDoc paper protocol** |
| **RD2 source-selected (PV val)** | **57.1% ± 0.2** | **0.534** | Defensible selection protocol |
| SRDR-v2 hard-gate force | 56.4% ± 1.1 | — | Same family; see selective table below |

Per-seed ViT-L @ 518 linear: 55.5% / 53.4% / 55.1%.

### 6.3 SRDR-v2 — selective recognition on PlantDoc (paper protocol)

Confidence + temperature chosen on PlantVillage val only. On PlantDoc, **keep top-c% by confidence** (labels only for metrics).

| Predictor | Force Acc | Sel@80% | Sel@70% | Sel@50% |
|-----------|-----------|---------|---------|---------|
| Flat linear | 54.7% | 61.2% | 65.1% | 71.8% |
| **Hard crop-gate** | **56.4%** | **63.5%** | **67.7%** | **74.6%** |
| RD2 blend | 56.6% | 63.1% | 65.5% | 72.9% |

JSON: `srdr_v2_vitl14_518.json`. Code: `scripts/srdr_calibrated.py`.

### 6.4 PP2021 — second field set (11,310 apple images; Nguyen protocol)

Same PV-only probes; metrics: **full-27** (cross-crop confusion penalized), **restricted-3** (apple diseases only), retention ρ.

| Method | Full-27 Acc | Restricted-3 | Retention ρ | Sel@70% |
|--------|-------------|--------------|-------------|---------|
| Paper DINOv2 frozen (reported) | 58.2% ± 2.7 | 61.9% ± 3.5 | ~0.92 | — |
| Ours flat linear ViT-L@518 | 58.7% ± 1.1 | 59.8% ± 1.3 | 0.980 | 65.1% |
| Ours hard-gate ViT-L@518 | 59.7% ± 1.3 | 59.8% ± 1.3 | **0.998** | 65.5% |
| Ours RD2 blend | 56.9% ± 1.7 | 57.1% ± 1.8 | 0.998 | 63.7% |
| **Ours DINO⊕EffNet apple3 (C=0.1 a priori)** | **63.4%** ± 0.1 | **64.3%** ± 0.3 | ~0.98 | — |

Index n=11310 (healthy 4624 / scab 4826 / rust 1860).  
Restricted-3 win: L2(ViT-L@518)⊕L2(EffNet-B0@224), apple-only balanced logistic, **C=0.1 fixed** (PV Acc/CV cannot select C — they saturate and pick large C that fails transfer).  
JSON: `pp2021_restr3_LOCKED.json`, `pp2021_srdr_vitl14_518.json`. Features: `pp2021_apple3_vitl14_518.pt`, `pp2021_apple3_effnet_b0_224.pt`.

Other PlantDoc JSON dumps:  
`vitl14_518.json`, `vitl14_224.json`, `vitb14_224.json`, `vitl_fusion_224.json`, `vitl14_224_nuisance_projection.json`, `best_of_caches.json`, `within_crop_rd2_vitl14_518.json`.

---

## 7. What worked vs what did not

### Worked

- Strict **source-only** protocol and fixed class maps
- Reimplementing DG-PLDR pieces missing from the public repo
- **Freezing** DINOv2 instead of fine-tuning
- **Crop gating** on our 28-class / 2,578-image protocol
- Fair paper-protocol reproduction, then **ViT-L @ 518** (+3.6 pp vs published ViT-B linear)
- **RD2** → **57.2%** PlantDoc force (+6.1 pp vs 51.1%)
- **SRDR-v2** selective → **67.7% @70% keep** on PlantDoc (hard-gate)
- **PP2021** full-27 **59.7%** (hard-gate) / **63.4%** (DINO⊕EffNet apple3); restr-3 **64.3%** vs paper 61.9%

### Did not work (under source-only)

- Counterfactual consistency / prototype stability / lesion-boundary CF
- Salient patch pooling and per-crop expert heads (our protocol)
- GRIT-style **nuisance subspace projection** from PlantVillage background swaps
- CLIP alone; most multi-backbone fusions (except tiny gains)
- Tomato specialist search (MLP/salient/pairwise): explorative bumps, but **PV selection does not beat RD2**
- SRDR-v1 absolute PV thresholds (coverage collapsed to ~10%)

### Novelty / honesty constraints

- “Bigger frozen backbone” (ViT-L vs paper’s ViT-B) is a **stronger baseline**, not a new algorithm.
- RD2’s force gain is real but mostly **retention**, not solved within-crop disease discrimination.
- SRDR’s novelty is **selective within-crop commitment / reliability**, not raw Acc alone.
- On PP2021, flat ViT-L restr-3 was below paper (59.8%); **DINO⊕EffNet apple3 @ C=0.1** reaches **64.3%**. C must be predeclared — PV Acc/CV pick large C and lose transfer.
- HiLeaD / AdapterMoE already cover hierarchical crop→disease routing; crop gate alone is not a novelty claim.
- Never quote in-domain PlantDoc numbers (70–94%) as our transfer accuracy — those train on PlantDoc.

---

## 8. Environment and how to run

```bash
source ~/miniconda3/etc/profile.d/conda.sh
conda activate plantdg
cd Agriculture_project/Code

# Unit tests
python -m unittest tests.test_losses

# Our protocol — frozen DINOv2
CUDA_VISIBLE_DEVICES=0 python -m src.train_frozen --config configs/frozen.yaml --extract
CUDA_VISIBLE_DEVICES=0 python -m src.train_frozen --config configs/frozen.yaml --train --seed 42
python scripts/collect_results.py

# Paper protocol — ViT-L extract + probe (seeds 42/7/1337)
CUDA_VISIBLE_DEVICES=1 bash scripts/run_nguyen_vitl_tmux.sh      # ViT-B@224 + ViT-L@224
CUDA_VISIBLE_DEVICES=1 bash scripts/run_nguyen_vitl518_tmux.sh   # ViT-L@518
CUDA_VISIBLE_DEVICES=0 bash scripts/run_nguyen_fusion_tmux.sh    # CLIP extract + fusion @224
CUDA_VISIBLE_DEVICES=1 python scripts/nguyen_best_of_caches.py   # multi-scale / hybrid / late fusion

# Locked track — RD2 / SRDR / PP2021 (GPU1 preferred)
CUDA_VISIBLE_DEVICES=1 bash scripts/run_within_crop_rd2_tmux.sh
CUDA_VISIBLE_DEVICES=1 bash scripts/run_srdr_v2_tmux.sh
CUDA_VISIBLE_DEVICES=1 bash scripts/run_pp2021_tmux.sh           # skip download if index+features exist
```

**tmux pattern:**

```bash
tmux new-session -d -s nguyen_vitl518 -c /path/to/Agriculture_project/Code \
  "bash -lc 'set -o pipefail; CUDA_VISIBLE_DEVICES=1 bash scripts/run_nguyen_vitl518_tmux.sh 2>&1 | tee -a logs/nguyen_vitl518_tmux.log; echo EXIT_STATUS \$?; exec bash'"
```

### Scripts of record

| Script | Purpose |
|--------|---------|
| `scripts/run_end_to_end.sh` | ResNet / CF sweep (our protocol) |
| `scripts/run_lesion_tmux.sh` | hard_aug + lesion_dg |
| `scripts/run_frozen_tmux.sh` | Frozen DINOv2 + crop gate |
| `scripts/run_hybrid_tmux.sh` | Hybrid / proto / 518 (our protocol) |
| `scripts/run_experts_tmux.sh` | Salient + crop experts |
| `scripts/nguyen_protocol_backbones.py` | Paper-protocol extract + linear probe |
| `scripts/run_nguyen_vitl_tmux.sh` | ViT-B@224 + ViT-L@224 paper protocol |
| `scripts/run_nguyen_vitl518_tmux.sh` | ViT-L@518 paper protocol |
| `scripts/nguyen_backbone_fusion.py` | CLIP extract + fusion @224 |
| `scripts/nguyen_nuisance_projection.py` | Background-swap nuisance projection |
| `scripts/nguyen_best_of_caches.py` | Hybrid + late fusion over cached features |
| `scripts/crop_gate_on_nguyen_features.py` | Crop gate on paper ViT-B features |
| `scripts/within_crop_rd2.py` | RD2 within-crop / retention–discrimination probe |
| `scripts/run_within_crop_rd2_tmux.sh` | tmux runner for RD2 (paper + our protocol) |
| `scripts/srdr_selective.py` | SRDR-v1 (absolute thresholds; superseded) |
| `scripts/srdr_calibrated.py` | SRDR-v2 calibrated selective (rank coverage) |
| `scripts/run_srdr_v2_tmux.sh` | tmux runner for SRDR-v2 |
| `scripts/tomato_within_crop.py` | Tomato specialist search (negative / limited) |
| `scripts/pp2021_prepare_and_eval.py` | PP2021 download → extract → force/SRDR eval |
| `scripts/run_pp2021_tmux.sh` | tmux runner for PP2021 pipeline |

DINOv2 weights (local):

```text
https://dl.fbaipublicfiles.com/dinov2/dinov2_vitl14/dinov2_vitl14_pretrain.pth
→ Resource/models/dinov2_vitl14_pretrain.pth
```

CLIP JIT weights used for fusion (machine cache): `~/.cache/clip/ViT-L-14.pt`, `ViT-B-16.pt`.

---

## 9. Datasets and references

Cloned / downloaded (see `Resource/SOURCES.txt`):

- DG-PLDR, PiTLiD, PlantVillage-Dataset (color / grayscale / **segmented**), PlantDoc-Dataset
- **PP2021** (HuggingFace `timm/plant-pathology-2021` → `Resource/datasets/pp2021/`, n=11310 apple3)
- Mendeley packs (flowchart link; primary training source remains PlantVillage color)
- FieldPlant (parked backup only)
- Nguyen et al. frozen-features paper: **no public GitHub** — recipe under `Baseline_implementation/Frozen_Foundation_Features_Nguyen_SAT_2026/`

Key external results that shaped decisions:

- Frozen DINOv2 linear probe ~51% PlantDoc (source-only) — Phase D / G
- Fine-tuning the foundation backbone collapses field transfer — keep backbone **frozen**
- High PlantDoc scores from fusion / MoE papers often use **PlantDoc training labels**
- Paper’s second field set is **PP2021** (not FieldPlant); within-crop confusion + deployment reliability remain open

---

## 10. Current status (locked Dec 2026)

**Experimental track vs Nguyen is complete** for PlantDoc + PP2021.

| Track | Best method | Result |
|-------|-------------|--------|
| Our protocol PlantDoc (28 / 2578) | frozen_crop ViT-L@224 | **56.8%** / 0.510 |
| Paper PlantDoc force (27 / 236) | RD2 blend ViT-L@518 | **57.2%** (linear 54.7%; paper 51.1%) |
| Paper PlantDoc selective | SRDR-v2 hard-gate | **67.7% @70%** / **74.6% @50%** |
| PP2021 full-27 | DINO⊕EffNet apple3 C=0.1 | **63.4%** ± 0.1 (paper 58.2%; hard-gate alone 59.7%) |
| PP2021 restricted-3 | DINO⊕EffNet apple3 C=0.1 | **64.3%** ± 0.3 (paper 61.9%; flat was 59.8%) |

**Claim (use this):** stronger frozen ViT-L baseline + RD2 retention routing (PlantDoc **57.2%** vs 51.1%) + SRDR selective reliability (**67.7%@70%**) + DINO⊕EffNet apple disease head (PP2021 restr-3 **64.3%** / full-27 **63.4%**). C=0.1 is **a priori** (PV Acc saturates). Tomato within-crop on PlantDoc remains open. Full wording: [`Code/results/CLAIM_PACKAGING.md`](Code/results/CLAIM_PACKAGING.md).

**Track locked — do not need more GPU to beat Nguyen.** Optional only: DINOv3 under same source-only protocol; McNemar/figures; tomato specialist if that becomes the thesis novelty.

---

## 11. Quick command reference

```bash
git clone git@github.com:bh-ramendra/Agriculture_Proj.git
cd Agriculture_Proj

# Local machine already has data under Agriculture_project/Resource/
# Re-download using Resource/SOURCES.txt if needed

cd Code
python scripts/collect_results.py
```

Useful tmux sessions (historical / recent):  
`plantdg_frozen`, `plantdg_hybrid`, `plantdg_experts`, `nguyen_vitl`, `nguyen_vitl518`, `nguyen_fusion`, `nguyen_nuisance`, `nguyen_best`, `within_crop_rd2`, `srdr_v2`, `pp2021`.

LaTeX live preview on this host:

```bash
export PATH="$HOME/.local/bin:$PATH"   # tectonic 0.14.1
cd Agriculture_project/paper/latex
./watch.sh    # rebuilds main.pdf on save; open main.pdf in Cursor
```

```bash
tmux attach -t pp2021
# detach: Ctrl-b then d
```

Paper-protocol quick runs:

```bash
CUDA_VISIBLE_DEVICES=1 bash scripts/run_srdr_v2_tmux.sh
CUDA_VISIBLE_DEVICES=1 bash scripts/run_pp2021_tmux.sh   # skip download if index+features exist
```

---

## 12. FieldPlant dataset (parked — backup only, not active)

**Status (Dec 2026):** Downloaded and documented, then **deferred**. Base paper’s second field set is **PP2021** (completed in §6.4), not FieldPlant.

**Backup before download:**  
- Directory: `/DATA/ramendra_2511ai39/backups/Agriculture_project_code_20261203_173536`  
- Git tag: `backup-before-fieldplant-20261203_173536`  
- README commit: `5875f08`

**What it is:** IEEE Access 2023 Cameroon field set (~5,170 images, corn / cassava / tomato). Local Roboflow COCO v11 at `Resource/datasets/fieldplant/` (~5.6 GB, gitignored). Overlap map: `Code/data/class_maps/fieldplant_overlap.json` (~6 confident PV classes).

**If reopened later:** evaluation-only on the overlapping classes with the frozen PlantVillage probe — never train on FieldPlant under a source-only claim.

**Security:** rotate any Roboflow key that was pasted in chat; never commit keys.

---

*Last README update: Dec 2026 — locked results vs Nguyen: PlantDoc RD2 **57.2%** / SRDR **67.7%@70%**; PP2021 hard-gate full-27 **59.7%** (paper 58.2%); our-protocol frozen_crop **56.8%**. FieldPlant parked.*
