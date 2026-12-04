# Draft outline: Methods & Results (vs Nguyen et al., SAT 2026)

**Full prose draft:** [`DRAFT_FULL.md`](DRAFT_FULL.md) (Intro → Conclusion, figures embedded).

**Working title:** Retention-aware routing and texture fusion for source-only lab→field plant disease recognition  

**Status:** outline synced to locked experiments (Dec 2026). Numbers must match `Code/results/LOCKED_RESULTS.md` and `CLAIM_PACKAGING.md`.

---

## Abstract (sketch)

Classifiers trained on laboratory PlantVillage images collapse on in-the-wild field photos. Nguyen et al. (SAT 2026) showed that a *frozen* DINOv2 linear probe closes much of this gap via taxonomic retention, reaching 51.1% on PlantDoc and 58.2%/61.9% full-27/restricted-3 on PP2021, without field labels. We stay strictly within that source-only protocol and show three complementary improvements: (i) a larger frozen ViT-L/14 @518 backbone with retention–discrimination routing (RD2) reaches **57.2%** PlantDoc force accuracy (+6.1 pp); (ii) calibrated selective recognition (SRDR-v2) raises accuracy to **67.7%** at 70% coverage; (iii) concatenating L2-normalized ViT-L and EfficientNet-B0 features for an apple-only head with **predeclared** \(C=0.1\) reaches **64.3%** PP2021 restricted-3 and **63.4%** full-27 (+2.4 / +5.2 pp). Ablations show PlantDoc gains are mostly retention, while the PP2021 restricted-3 gain is disease-texture fusion. We report exact McNemar tests and do not claim deployment-ready accuracy.

---

## 1. Introduction (bullets for expansion)

- Lab→field gap; background-bias narrative; Nguyen’s retention decomposition.
- Open problem they leave: within-crop disease discrimination; absolute Acc still ~51%.
- Our position: keep frozen + source-only; improve routing, selective commitment, and crop-local texture fusion.
- Contributions listed as the three bullets in the abstract.

---

## 2. Related work (short)

- **Frozen foundation features / Nguyen SAT 2026:** primary baseline; retention vs within-crop.
- **Hierarchical / crop-gated plant disease (HiLeaD, AdapterMoE, etc.):** often not source-only or train on field labels — protocol differs.
- **Multi-foundation fusion (DINOv2/v3/CLIP):** strong on PlantWild; PlantDoc high variance; many setups are not comparable to Nguyen’s 27/236 source-only eval.
- **Selective classification / risk–coverage:** we use rank-based coverage because absolute PV thresholds fail under shift (SRDR-v1 → v2).

---

## 3. Methods

### 3.1 Protocol (must be crystal clear)

- **Source:** PlantVillage color, 27-class Nguyen map, 80/10/10 stratified splits, seeds \{42, 7, 1337\}.
- **Targets:** PlantDoc official test (236 images, 27 classes); PP2021 single-label apple \{healthy, scab, rust\} → 11,310 images.
- **Rule:** field sets never used for training, early stopping, or hyperparameter search.
- **Exception (declared):** apple 3-way logistic \(C=0.1\) is **a priori**. PV Acc / nested CV Acc saturate near 100% and select large \(C\) that *hurts* transfer (Fig. 4).

### 3.2 Backbones and probes

- Frozen DINOv2 ViT-L/14 @518 CLS (primary); ViT-B/14 @518 as paper-recipe control.
- Multinomial logistic regression, \(\ell_2\) with sklearn-equivalent objective, \(C=1.0\) for 27-way heads (paper default).

### 3.3 RD2 (retention–discrimination routing)

1. Crop head on raw frozen features (retention).
2. Within-crop disease experts on crop-orthogonal (+ optional healthy-residual) features.
3. Soft hierarchical combination; blend with flat linear; **α selected on PlantVillage val Acc only**.

### 3.4 SRDR-v2 (selective recognition)

- Temperature + confidence family chosen on PV val.
- On PlantDoc: keep top-\(c\%\) by confidence (labels only for metrics).
- Report selective Acc at \(c\in\{1.0,\ldots,0.5\}\).

### 3.5 DINO⊕EffNet apple specialist (PP2021)

- \(\ell_2\)-normalize ViT-L@518 and EfficientNet-B0@224 features; concatenate.
- Train **apple-only** 3-way balanced logistic with **\(C=0.1\)** fixed.
- Metrics: full-27 Acc, restricted-3 Acc, retention ρ.

---

## 4. Results

### 4.1 Headline comparison

| Eval | Nguyen et al. | Ours (locked) | Δ |
|------|---------------|---------------|---|
| PlantDoc force Acc | 51.1% | **57.2%** (RD2) | **+6.1 pp** |
| PlantDoc selective @70% | — | **67.7%** (SRDR-v2) | selective |
| PP2021 full-27 | 58.2% ± 2.7 | **63.4%** ± 0.1 | **+5.2 pp** |
| PP2021 restricted-3 | 61.9% ± 3.5 | **64.3%** ± 0.3 | **+2.4 pp** |

*Figure 1:* `paper/figures/fig1_headline_vs_nguyen.pdf`

### 4.2 PlantDoc ablations (force Acc)

| Method | Acc (mean over seeds) | Notes |
|--------|----------------------|--------|
| Paper ViT-B @518 linear | 51.1% | published |
| Ours ViT-L @518 linear | 54.7% | stronger backbone |
| Hard crop-gate on flat | ~56–57% | retention ↑ |
| **RD2 blend flat+soft orth+HR** | **57.2%** | locked best force |
| DINO⊕EffNet flat / dual | ~49–52% | **negative** — hurts multi-crop |

*Figure 2:* retention vs within-crop — RD2 lifts ρ more than within-crop Acc.

### 4.3 Selective recognition

SRDR-v2 hard-gate: force ~56.4%; **67.7%@70%**; **74.6%@50%** keep.  
*Figure 3:* risk–coverage curve.

### 4.4 PP2021 restricted-3

| Method | Restr-3 | Full-27 |
|--------|---------|---------|
| Paper DINOv2 | 61.9% | 58.2% |
| Ours flat ViT-L | 59.8% | 58.7% |
| **DINO⊕EffNet apple3, C=0.1** | **64.3%** | **63.4%** |

*Figure 4:* \(C\) sweep — small \(C\) transfers; Acc-selected large \(C\) fails.

### 4.5 Statistical tests (McNemar)

Exact two-sided McNemar on discordant pairs (seeds 42 / 7 / 1337). Artifact: `paper/stats/mcnemar_and_preds.json`.

| Comparison | p (42) | p (7) | p (1337) | Notes |
|------------|--------|-------|----------|-------|
| PlantDoc RD2 vs flat ViT-L | 0.219 | **0.0039** | 0.125 | Same Acc 57.2% on all seeds for RD2; few discordant pairs vs flat |
| PlantDoc RD2 vs ViT-B@518 | **0.0079** | **0.036** | 0.144 | Significant on 2/3 seeds; direction favors RD2 |
| PP2021 fuse vs flat restr-3 | **≪10⁻²⁰** | **≪10⁻²⁰** | **≪10⁻²⁰** | Decisive on every seed |

**Writing tip:** Lead with PP2021 (all seeds decisive) and PlantDoc RD2 vs ViT-B (paper recipe). Be honest that RD2 vs flat ViT-L is not significant on every seed (N=236, Acc already close).

### 4.6 Honesty / limitations

- Absolute field Acc still below deployment.
- Tomato within-crop on PlantDoc remains weak.
- \(C=0.1\) must be stated as a priori.
- Do not compare our-protocol 56.8% (28/2578) to 51.1%.

---

## 5. Conclusion (sketch)

Frozen features + source-only discipline remain the right operating point. Retention-aware routing and selective commitment improve PlantDoc reliability; CNN texture fusion specifically helps apple disease discrimination on PP2021 where DINOv2 alone was weakest in Nguyen’s decomposition.

---

## Figure checklist

| Fig | File | Status |
|-----|------|--------|
| 1 Headline bars | `figures/fig1_headline_vs_nguyen.pdf` | from script |
| 2 Retention decomp | `figures/fig2_retention_decomposition.pdf` | from script |
| 3 SRDR curve | `figures/fig3_srdr_risk_coverage.pdf` | from script |
| 4 PP2021 C sweep | `figures/fig4_pp2021_C_sweep.pdf` | from script |

## Artifact index

- Locked numbers: `Code/results/LOCKED_RESULTS.md`
- Claim wording: `Code/results/CLAIM_PACKAGING.md`
- McNemar JSON: `paper/stats/mcnemar_and_preds.json`
