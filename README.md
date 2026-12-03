# Agriculture_Proj

**Lab-to-field domain generalization for plant leaf disease recognition**

Train only on laboratory PlantVillage images; evaluate on field PlantDoc images.  
PlantDoc is **never** used for training, early stopping, or hyperparameter selection.

Repository: [https://github.com/bh-ramendra/Agriculture_Proj](https://github.com/bh-ramendra/Agriculture_Proj)

This README covers the full history: how the project started, both evaluation protocols, every method tried, and the verified numbers.

---

## 1. Goal

Close the lab-to-field gap under a **source-only** protocol. We do **not** claim SOTA or “first-ever”. Absolute field accuracy is still far from deployment. The useful comparison is beating a strong source-only baseline under a fixed split and metrics.

Two evaluation protocols are used in this repo (do not mix their numbers):

| | **Our protocol** | **Nguyen et al. paper protocol** (SAT 2026) |
|--|------------------|---------------------------------------------|
| Classes | **28** | **27** |
| PlantVillage split | 80/20, seed 42 → 30,835 / 7,707 | 80/10/10 → 29,494 / 3,686 / 3,686 |
| PlantDoc test | train+test folders as one set → **2,578** images | Official test split → **236** images |
| Final seeds | 42, 1, 2 | 42, 7, 1337 |
| Selection | Source val only | Source val only |
| Best result here | Crop-gated ViT-L @ 224 → **56.8%** | Hybrid ViT-L @ 518 → **55.5%** (linear **54.7%**) |
| Published paper number | — | ViT-B @ 518 → **51.1%** / 0.495 |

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
| Hybrid linear+prototype on ViT-L @ 518 | **55.5%** / 0.515 — best number |
| Late-weighted ViT-L@518 + ViT-B@224 | 55.5% — tied, higher variance |
| Late-weighted ViT-L@518 + CLIP-B | 55.2% — marginal |
| Source-only CLIP alone | ~38% — fails |
| Nuisance-subspace projection (GRIT-style, PlantVillage background-swap pairs) | **Fails** (val composites pick k that hurts PlantDoc ~40%) |
| Crop gate on paper’s ViT-B features | No gain under paper protocol |

Code: `Code/scripts/nguyen_protocol_backbones.py`, `nguyen_backbone_fusion.py`, `nguyen_nuisance_projection.py`, `nguyen_best_of_caches.py`, plus `run_nguyen_*_tmux.sh`.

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
| **Our ViT-L @ 518 linear** | **54.7% ± 1.1** | **0.520** | Exact paper recipe, larger backbone |
| **Hybrid ViT-L @ 518** | **55.5% ± 0.9** | **0.515** | Best absolute on paper protocol |
| Late-weighted ViT-L@518 + ViT-B@224 | 55.5% ± 1.1 | 0.527 | Tied; selection on PV val |
| Nuisance projection (selected k) | ~40% | — | Negative result |

Per-seed ViT-L @ 518 linear: 55.5% / 53.4% / 55.1%.

JSON dumps (local):  
`Code/results/nguyen_protocol/vitl14_518.json`, `vitl14_224.json`, `vitb14_224.json`, `vitl_fusion_224.json`, `vitl14_224_nuisance_projection.json`, `best_of_caches.json`.

---

## 7. What worked vs what did not

### Worked

- Strict **source-only** protocol and fixed class maps
- Reimplementing DG-PLDR pieces missing from the public repo
- **Freezing** DINOv2 instead of fine-tuning
- **Crop gating** on our 28-class / 2,578-image protocol
- Fair paper-protocol reproduction, then **ViT-L @ 518** (+3.6 pp vs published ViT-B)
- Hybrid linear+prototype head as a small extra gain on ViT-L @ 518

### Did not work (under source-only)

- Counterfactual consistency / prototype stability / lesion-boundary CF
- Salient patch pooling and per-crop expert heads (our protocol)
- GRIT-style **nuisance subspace projection** from PlantVillage background swaps
- CLIP alone; most multi-backbone fusions (except tiny gains)
- Crop gate on the paper’s 236-image test (no gain)

### Novelty / honesty constraints

- “Bigger frozen backbone” (ViT-L vs paper’s ViT-B) is a **stronger baseline**, not a new algorithm.
- Multi-backbone fusion and hybrid heads are already studied when **field labels** are available (e.g. Frontiers 2026 fusion paper). Our source-only versions help only marginally.
- HiLeaD / AdapterMoE already cover hierarchical crop→disease routing; crop gate alone is not a novelty claim.
- Open problem named by the paper and AdapterMoE: **within-crop disease discrimination** under covariate shift. We have not solved it.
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
- Mendeley packs (flowchart link; primary training source remains PlantVillage color)
- Nguyen et al. frozen-features paper: **no public GitHub** — recipe followed from the paper; reproduction under `Baseline_implementation/Frozen_Foundation_Features_Nguyen_SAT_2026/`

Key external results that shaped decisions:

- Frozen DINOv2 linear probe ~51% PlantDoc (source-only) — Phase D / G
- Fine-tuning the foundation backbone collapses field transfer — keep backbone **frozen**
- High PlantDoc scores from fusion / MoE papers often use **PlantDoc training labels**
- Paper future work lists DINOv3 / SigLIP 2 and OOD rejection; within-crop confusion remains the main gap

---

## 10. Current status and next principles

**Status (Dec 2026):**

| Protocol | Best method | PlantDoc |
|----------|-------------|----------|
| Ours (28 cls, 2,578 imgs) | Frozen ViT-L @ 224 + crop gate | **56.8%** / 0.510 |
| Paper (27 cls, 236 imgs) | Hybrid ViT-L @ 518 (linear 54.7%) | **55.5%** / 0.515 |
| Paper published | ViT-B @ 518 linear | 51.1% / 0.495 |

ResNet / DG-PLDR / CF / lesion / nuisance-projection / most fusion lines are finished historical comparisons.

**If improving further:**

1. Keep **source-only** selection (no PlantDoc for train / early stop / HPO).
2. Prefer **frozen** foundation features over full fine-tuning.
3. Target **within-crop disease confusion** (especially tomato), not crop ID.
4. On our protocol, beat **`frozen_crop` 56.8%**. On the paper protocol, beat **hybrid ViT-L@518 55.5%** (and report linear 54.7% as the protocol-matched baseline).
5. Web novelty-check **before** implementing a new method.
6. Do not mix the two protocols’ percentages in a single claim.
7. Long jobs → **tmux**; check free GPU memory on this shared machine first.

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
`plantdg_frozen`, `plantdg_hybrid`, `plantdg_experts`, `nguyen_vitl`, `nguyen_vitl518`, `nguyen_fusion`, `nguyen_nuisance`, `nguyen_best`.

```bash
tmux attach -t nguyen_vitl518
# detach: Ctrl-b then d
```

---

*Last README update: Dec 2026 — documented both protocols; paper-protocol ViT-L@518 linear 54.7% / hybrid 55.5% (beats published 51.1%); our-protocol best remains frozen_crop 56.8%; nuisance projection and most fusions recorded as negative or marginal results.*
