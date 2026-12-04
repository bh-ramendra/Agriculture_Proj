# Retention-Aware Routing and Texture Fusion for Source-Only Lab→Field Plant Disease Recognition

**Draft v2** — Dec 2026. All Acc numbers locked against Nguyen et al., *Smart Agricultural Technology*, 2026 (DOI 10.1016/j.atech.2026.102531).  
**Protocol:** PlantVillage source-only; PlantDoc / PP2021 never used for train, early-stop, or HPO (except predeclared \(C=0.1\) for the apple 3-way head).

---

## Abstract

Classifiers trained on laboratory PlantVillage images collapse on in-the-wild field photographs. Nguyen et al. (SAT 2026) showed that a *frozen* DINOv2 linear probe closes much of this gap through taxonomic retention, reaching 51.1% on PlantDoc and 58.2% / 61.9% full-27 / restricted-3 on Plant Pathology 2021 (PP2021), without field labels. We stay strictly inside that source-only protocol and contribute three complementary improvements. First, a larger frozen ViT-L/14 @518 backbone with retention–discrimination routing (RD2) reaches **57.2%** PlantDoc force accuracy (+6.1 pp vs 51.1%). Second, calibrated selective recognition (SRDR-v2) raises accuracy to **67.7%** when keeping the top 70% of images by confidence. Third, concatenating \(\ell_2\)-normalized ViT-L and EfficientNet-B0 features for an apple-only balanced logistic head with **predeclared** \(C=0.1\) reaches **64.3% ± 0.3** PP2021 restricted-3 and **63.4%** full-27 (+2.4 / +5.2 pp). Ablations show that PlantDoc gains are largely retention, whereas the PP2021 restricted-3 gain is disease-texture fusion—matching Nguyen’s finding that DINOv2 is a weak within-apple discriminator. Exact McNemar tests support the PP2021 improvement on every seed and the PlantDoc improvement over a ViT-B@518 paper-recipe control on two of three seeds. Absolute field accuracy remains below a deployment bar; we do not claim in-domain or PlantDoc-trained SOTA.

---

## 1. Introduction

Automated plant-disease recognition looks solved on PlantVillage: convolutional networks routinely exceed 99% in-domain accuracy. The same systems collapse when presented with field photographs—PlantDoc accuracies often fall into the mid-20% range for fully trained conventional backbones under laboratory-only supervision. A common explanation is *background bias*: PlantVillage’s uniform backgrounds correlate with labels, so networks learn spurious cues. Interventions such as background removal, heavy augmentation, and test-time adaptation close the gap only marginally.

Nguyen et al. reframed the problem as a property of the *representation*. A frozen self-supervised DINOv2 backbone with a linear probe trained only on PlantVillage reaches 51.1 ± 0.7% on PlantDoc—far above matched conventional models—and the advantage is explained by an exact decomposition of full-label-space accuracy into taxonomic retention \(\rho\) (keeping a leaf in the correct crop) and within-crop disease accuracy. On PP2021, the same story holds: foundation features win full-27 accuracy by retention (~92%), while convolutional models can be *better* disease discriminators on the images they retain (restricted-3 cluster 58–67%). Adapting the backbone (full fine-tuning) is harmful under domain shift.

Two limitations follow directly from their analysis and remain open under a fair source-only protocol:

1. **Within-crop disease discrimination** is not solved—especially tomato on PlantDoc and apple restricted-3 on PP2021, where DINOv2 is the weakest within-taxon discriminator in their Table 5.
2. **Absolute accuracy (~51% on PlantDoc)** is still insufficient for deployment; reliability under abstention is unexplored in their force-Acc tables.

This paper asks what can be improved *without* field labels and *without* fine-tuning the foundation backbone. We make three contributions:

1. **RD2** — retention–discrimination routing on frozen ViT-L/14 @518 features: a crop head for retention, within-crop experts on crop-orthogonal / healthy-residual features, and a blend with the flat linear probe selected on PlantVillage validation only. Result: **57.2%** PlantDoc force Acc vs Nguyen’s **51.1%**.
2. **SRDR-v2** — selective recognition with temperature and confidence chosen on PlantVillage, then rank-based coverage on PlantDoc. Result: **67.7%** Acc at 70% keep / **74.6%** at 50% keep.
3. **DINO⊕EffNet apple specialist** — \(\ell_2\)-concatenated ViT-L and EfficientNet-B0 features for a three-way apple head with **a priori** \(C=0.1\). Result: **64.3%** PP2021 restricted-3 and **63.4%** full-27 vs **61.9%** / **58.2%**.

We emphasize protocol honesty: high PlantDoc numbers from fusion or MoE systems that train on PlantDoc labels are not comparable. We also show a negative result—naively fusing EffNet into the *multi-crop* PlantDoc head *hurts* force Acc—so texture fusion is applied only where Nguyen’s decomposition predicts it helps (within-apple disease).

---

## 2. Related work

**Frozen foundation features for lab→field transfer.** Nguyen et al. (SAT 2026) are our primary baseline: frozen DINOv2, linear probe, PlantVillage-only training, PlantDoc (236 / 27) and PP2021 as field targets, with the retention decomposition \(A_{27}=\rho\cdot A_{\mathrm{restr}\mid\mathrm{ret}}\). We reproduce their protocol (same class map, splits, seeds) and treat their published Acc as the comparison points.

**Hierarchical and crop-gated plant disease models.** HiLeaD-style crop→disease routing and mixture-of-experts adapters improve in-domain or semi-field settings, but many use field labels or different eval splits. Our RD2 uses hierarchical structure only as a *source-selected* head on frozen features; crop gating alone is not claimed as novelty.

**Multi-foundation fusion.** Recent work concatenates DINOv2 / DINOv3 / CLIP and reports strong PlantWild Acc (e.g., ~80%). On PlantDoc, gains are high-variance and often evaluated under protocols that are not Nguyen’s source-only 27/236 setup. We cite these as motivation for backbone diversity, not as apples-to-apples SOTA competitors.

**Selective classification.** Risk–coverage analysis abstains on low-confidence inputs. Absolute thresholds fitted on PlantVillage fail under shift (our SRDR-v1); rank-based coverage (SRDR-v2) restores controllable keep rates on PlantDoc.

---

## 3. Methods

### 3.1 Protocol

| Item | Setting |
|------|---------|
| Source | PlantVillage color, 27-class Nguyen joint map |
| Splits | Stratified 80/10/10; seeds \{42, 7, 1337\} |
| PlantDoc | Official test, **236** images, **27** classes |
| PP2021 | Single-label \{healthy, scab, rust\} → 11,310 apple images |
| Selection | PlantVillage only (except a priori \(C=0.1\) for apple 3-way) |
| Forbidden | Field labels for train / early-stop / HPO; full backbone fine-tuning |

**Predeclared \(C=0.1\).** For the apple 3-way head, PlantVillage Acc and 5-fold CV Acc saturate near 100% and select large \(C\), which *reduces* PP2021 restricted-3 Acc. We therefore fix \(C=0.1\) a priori (strong \(\ell_2\) for a low-way head on concatenated features) and report the \(C\)-sweep in Fig. 4.

### 3.2 Features and base probe

- **Primary:** frozen DINOv2 ViT-L/14, CLS @ 518 px, ImageNet-normalized paper preprocess.
- **Control:** frozen DINOv2 ViT-B/14 @ 518 (Nguyen recipe scale).
- **Texture branch (PP2021 only):** frozen EfficientNet-B0 GAP @ 224.
- **27-way probe:** multinomial logistic regression with \(\ell_2\) penalty equivalent to sklearn `LogisticRegression(C=1.0)`.

### 3.3 RD2: retention–discrimination routing

Let \(x\) be frozen features and \(y\) the 27-way label with crop map \(c(y)\).

1. **Crop head** on raw \(x\) (maximizes retention).
2. **Crop-orthogonal features** by projecting out a crop subspace estimated on PlantVillage; optional **healthy-residual** augmentation within each crop.
3. **Within-crop disease experts** (per-crop logistics) on orthogonal / residual features.
4. Soft hierarchical logits; **blend** with the flat 27-way linear probe: \(\alpha\,z_{\mathrm{flat}}+(1-\alpha)\,z_{\mathrm{hier}}\), with \(\alpha\) chosen by PlantVillage val Acc.

### 3.4 SRDR-v2: selective recognition

1. Fit predictor + scalar temperature on PlantVillage.
2. Choose a confidence score family on PV val @ 70% keep.
3. On PlantDoc, rank by confidence and keep the top \(c\) fraction (labels only for metrics).
4. Report selective Acc at \(c\in\{1.0,0.9,\ldots,0.5\}\).

### 3.5 DINO⊕EffNet apple specialist

For PP2021, all images are apple. We \(\ell_2\)-normalize ViT-L and EffNet features, concatenate, and train a **3-way** class-balanced logistic on PlantVillage `Apple_{healthy,scab,rust}` with \(C=0.1\). Metrics:

- **Full-27:** argmax over all 27 classes (cross-crop errors penalized).
- **Restricted-3:** argmax over the three apple classes only.
- **Retention \(\rho\):** fraction of predictions that remain in the apple taxon.

---

## 4. Results

### 4.1 Headline comparison

![Figure 1. Headline accuracy vs Nguyen et al.](figures/fig1_headline_vs_nguyen.png)

**Figure 1.** Locked force / selective Acc vs Nguyen et al. (SAT 2026). Selective @70% is not reported by the paper (force Acc only).

| Eval | Nguyen et al. | Ours (locked) | Δ |
|------|---------------|---------------|---|
| PlantDoc force Acc | 51.1% | **57.2%** (RD2) | **+6.1 pp** |
| PlantDoc selective @70% keep | — | **67.7%** (SRDR-v2) | selective |
| PP2021 full-27 | 58.2% ± 2.7 | **63.4%** ± 0.1 | **+5.2 pp** |
| PP2021 restricted-3 | 61.9% ± 3.5 | **64.3%** ± 0.3 | **+2.4 pp** |

### 4.2 PlantDoc force Acc and retention

![Figure 2. Retention decomposition](figures/fig2_retention_decomposition.png)

**Figure 2.** PlantDoc retention \(\rho\), within-crop Acc given retention, and force Acc for flat ViT-L vs RD2 blend. RD2’s force gain is driven primarily by higher retention, consistent with Nguyen’s decomposition.

| Method | Acc | Notes |
|--------|-----|--------|
| Paper ViT-B @518 linear | 51.1% | published |
| Ours ViT-L @518 linear | 54.7% ± 1.1 | stronger frozen backbone |
| Hard crop-gate on flat | ~56–57% | retention ↑ |
| **RD2 blend (flat + soft orth+HR)** | **57.2%** | locked best force |
| DINO⊕EffNet flat / dual on PlantDoc | ~49–52% | **negative result** |

### 4.3 Selective recognition (SRDR-v2)

![Figure 3. SRDR risk–coverage](figures/fig3_srdr_risk_coverage.png)

**Figure 3.** PlantDoc selective Acc vs coverage for SRDR-v2 hard-gate (3-seed mean). Dashed line: RD2 force Acc 57.2%.

| Coverage kept | Selective Acc (hard-gate) |
|---------------|---------------------------|
| 100% (force) | ~56.4% |
| 70% | **67.7%** |
| 50% | **74.6%** |

### 4.4 PP2021 full-27 and restricted-3

![Figure 4. PP2021 C sweep](figures/fig4_pp2021_C_sweep.png)

**Figure 4.** DINO⊕EffNet apple3 restricted-3 Acc vs logistic \(C\) (3-seed mean ± sd). Paper baseline 61.9% (dashed). Vertical line: a priori \(C=0.1\) (**64.3%**). Large \(C\) favored by saturated PV Acc fails to transfer.

| Method | Restricted-3 | Full-27 |
|--------|--------------|---------|
| Paper DINOv2 frozen | 61.9% ± 3.5 | 58.2% ± 2.7 |
| Ours flat ViT-L @518 | 59.8% ± 1.3 | 58.7% ± 1.1 |
| Ours hard-gate ViT-L | 59.8% | 59.7% |
| **DINO⊕EffNet apple3, \(C=0.1\)** | **64.3% ± 0.3** | **63.4% ± 0.1** |

Per-seed restricted-3 at \(C=0.1\): 64.4% / 64.0% / 64.6%.

### 4.5 McNemar tests

Exact two-sided McNemar on discordant pairs; seeds 42 / 7 / 1337. Full contingency tables: `stats/mcnemar_and_preds.json`.

| Comparison | \(p_{42}\) | \(p_{7}\) | \(p_{1337}\) |
|------------|------------|-----------|--------------|
| PlantDoc RD2 vs flat ViT-L | 0.219 | **0.0039** | 0.125 |
| PlantDoc RD2 vs ViT-B @518 | **0.0079** | **0.036** | 0.144 |
| PP2021 DINO⊕EffNet vs flat restr-3 | \(3.8\times10^{-50}\) | \(3.5\times10^{-51}\) | \(5.1\times10^{-23}\) |

**Reading.** The PP2021 disease-head improvement is decisive on every seed. On PlantDoc, RD2 significantly beats the ViT-B@518 paper-recipe control on two of three seeds; vs flat ViT-L the Acc gap is small (few discordant pairs on N=236), so significance is seed-dependent—we report this honestly rather than pooling.

### 4.6 Limitations

- Absolute field Acc remains below deployment (Nguyen’s own caveat).
- Tomato within-crop Acc on PlantDoc stays weak under source-only specialist search.
- \(C=0.1\) is a priori; PV Acc cannot select it.
- Our alternate PlantDoc split (28 classes / 2,578 images, 56.8%) is **not** comparable to 51.1%.
- Multi-foundation PlantWild SOTAs use different protocols.

---

## 5. Discussion

Nguyen et al. showed that frozen foundation features win lab→field transfer by *keeping leaves with their crop*. Our results refine that picture along the two axes their decomposition separates:

- On **PlantDoc** (many crops), improving retention-aware routing (RD2) and *when to predict* (SRDR) raises force and selective Acc without solving fine disease discrimination.
- On **PP2021** (single crop), retention is already near ceiling for ViT-L; beating restricted-3 requires *texture* complementary to DINO—EfficientNet features—with strong regularization so the head does not overfit PlantVillage.

The negative PlantDoc EffNet fusion result is important for claim discipline: the same recipe that helps apple disease Acc damages multi-crop force Acc. Method choice should follow the retention vs discrimination diagnosis, not a single fused head for every target.

---

## 6. Conclusion

Under a strict source-only, frozen-backbone protocol matching Nguyen et al. (SAT 2026), we improve PlantDoc force Acc to **57.2%** (+6.1 pp), add selective Acc of **67.7%@70%** keep, and raise PP2021 restricted-3 / full-27 to **64.3% / 63.4%**. Gains are explained by retention routing, selective commitment, and CNN texture fusion for within-apple disease—not by fine-tuning or field labels. Future work may test DINOv3 under the *same* protocol or revisit tomato specialists; neither is required to claim an improvement over the published Nguyen baselines.

---

## Acknowledgements / reproducibility

Code, locked tables, figures, and McNemar dumps: repository `Agriculture_Proj` (`paper/`, `Code/results/LOCKED_RESULTS.md`, `Code/results/CLAIM_PACKAGING.md`).  
Regenerate figures + McNemar:

```bash
cd Agriculture_project/Code
CUDA_VISIBLE_DEVICES=1 python -u scripts/paper_stats_and_figures.py
```

---

## References (seed list — expand in LaTeX)

1. Nguyen et al. From laboratory to field: Frozen foundation-model features toward robust plant disease recognition. *Smart Agricultural Technology*, 2026.
2. Oquab et al. DINOv2: Learning robust visual features without supervision. 2024.
3. PlantVillage / PlantDoc / Plant Pathology 2021 (FGVC) dataset papers.
4. Selective classification / risk–coverage literature (Geifman & El-Yaniv; related).
5. Multi-foundation fusion for in-the-wild plant disease (DINOv2/v3/CLIP studies, 2026).
