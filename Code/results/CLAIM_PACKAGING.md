# Claim packaging vs Nguyen et al. (SAT 2026)

**Status:** experimental track **locked** (Dec 2026).  
**Protocol:** PlantVillage source-only; PlantDoc / PP2021 never used for train, early-stop, or hyperparameter search (except the declared a priori C=0.1 for the apple 3-way head).

## One-paragraph claim (use this)

Under Nguyen’s lab→field protocol, a frozen ViT-L/14 @518 probe with retention-aware routing (RD2) reaches **57.2%** force accuracy on PlantDoc (27/236) versus the paper’s **51.1%** ViT-B @518 linear probe. Selective recognition (SRDR-v2) further raises accuracy to **67.7%** when keeping the top 70% by confidence. On PP2021, concatenating L2-normalized ViT-L and EfficientNet-B0 features for an apple-only balanced logistic head with **predeclared C=0.1** reaches **64.3% ± 0.3** restricted-3 and **63.4%** full-27, versus the paper’s **61.9%** / **58.2%**. Gains on PlantDoc force accuracy are largely taxonomic retention; the PP2021 restricted-3 gain is disease-texture fusion, not backbone fine-tuning.

## Table for paper / slides

| Eval | Paper | Ours (locked) | Δ |
|------|-------|---------------|---|
| PlantDoc force Acc | 51.1% | **57.2%** (RD2) | **+6.1 pp** |
| PlantDoc sel. @70% keep | — | **67.7%** (SRDR-v2) | selective |
| PP2021 full-27 | 58.2% | **63.4%** (DINO⊕EffNet) | **+5.2 pp** |
| PP2021 restricted-3 | 61.9% | **64.3%** (DINO⊕EffNet, C=0.1) | **+2.4 pp** |

## Must-say caveats

1. **C=0.1 is a priori** for the apple 3-way head. PV Acc / nested CV Acc saturate near 100% and select large C that *hurts* field transfer — do not claim Acc-based selection found C.
2. **Do not compare** our-protocol PlantDoc 56.8% (28 cls / 2578) to paper 51.1% (27 / 236).
3. **PlantDoc RD2** improves retention more than within-crop disease Acc; tomato within-crop remains weak.
4. Fusion papers reporting ~77%+ PlantDoc typically use **different protocols** (often field labels / different splits) — not comparable to this source-only claim.
5. Absolute field Acc remains below deployment bar (paper’s own conclusion).

## What we will not claim

- SOTA over in-domain / PlantDoc-trained methods  
- Solved within-crop disease recognition in general  
- That fine-tuning the backbone helps (paper + our runs: harmful)

## Optional future work (not required to beat Nguyen)

| Idea | Why optional | Est. upside |
|------|--------------|-------------|
| DINOv3 under same source-only protocol | Literature: backbone diversity helps PlantWild; PlantDoc high variance | +1–3 pp force? |
| Patch / lesion pooling | Lesion-aware papers; our tomato salient failed under PV selection | Uncertain |
| Tomato specialist revisit | Still open; prior PV-selected heads failed | Hard |
| McNemar + figures | Strengthens write-up, not Acc | — |
| MobileViT disease branch | Paper restr-3 up to ~67% | +1–3 pp restr-3 ceiling |

## Negative check (Dec 2026) — stop criterion

DINO⊕EffNet on **PlantDoc** (flat / dual crop-from-DINO disease-from-fuse) **hurts** force Acc (~52% / ~52% vs RD2 **57.2%**). Texture fusion helps PP2021 apple restricted-3 but damages multi-crop retention on PlantDoc. Do not replace RD2 with EffNet fusion on PlantDoc.
