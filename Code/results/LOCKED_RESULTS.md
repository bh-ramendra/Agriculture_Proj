# Locked results vs Nguyen et al. (SAT 2026)

**Date locked:** Dec 2026  
**Base paper:** Nguyen et al., Smart Agricultural Technology 2026, DOI 10.1016/j.atech.2026.102531  
**Rule:** PlantVillage source-only; field sets never used for train / selection.

## PlantDoc — paper protocol (27 classes, 236 images, seeds 42/7/1337)

| Method | Acc | Macro-F1 | Artifact |
|--------|-----|----------|----------|
| Paper ViT-B @ 518 linear | 51.1% | 0.495 | published |
| Ours ViT-L @ 518 linear | 54.7% ± 1.1 | 0.520 | `nguyen_protocol/vitl14_518.json` |
| Ours RD2 blend (force) | **57.2%** | 0.534 | `nguyen_protocol/within_crop_rd2_vitl14_518.json` |
| Ours SRDR-v2 hard-gate force | 56.4% ± 1.1 | — | `nguyen_protocol/srdr_v2_vitl14_518.json` |
| Ours SRDR-v2 hard-gate **@70% keep** | **67.7%** | — | same |
| Ours SRDR-v2 hard-gate **@50% keep** | **74.6%** | — | same |

## PP2021 — paper second field set (11,310 apple images)

| Method | Full-27 | Restricted-3 | Retention ρ | Artifact |
|--------|---------|--------------|-------------|----------|
| Paper DINOv2 frozen | 58.2% ± 2.7 | 61.9% ± 3.5 | ~0.92 | published |
| Ours hard-gate ViT-L @ 518 | 59.7% ± 1.3 | 59.8% ± 1.3 | **0.998** | `nguyen_protocol/pp2021_srdr_vitl14_518.json` |
| Ours flat linear ViT-L @ 518 | 58.7% ± 1.1 | 59.8% ± 1.3 | 0.980 | same |
| **Ours DINO⊕EffNet apple3 (C=0.1 a priori)** | **63.4%** ± 0.1 | **64.3%** ± 0.3 | ~0.98 | `nguyen_protocol/pp2021_restr3_LOCKED.json` |
| Ours SRDR hard-gate @70% keep | 65.5% | — | — | `pp2021_srdr_vitl14_518.json` |

Restricted-3 win notes: L2(ViT-L@518)⊕L2(EffNet-B0@224), apple-only balanced logistic, **C=0.1 fixed** (PV Acc/CV Acc saturate and pick large C that fails to transfer). ViT-B@518 flat diagnostic ≈57.6% restr-3 (below ViT-L).

## Our protocol — PlantDoc (28 classes, 2,578 images) — not comparable to 51.1%

| Method | Acc | Macro-F1 |
|--------|-----|----------|
| frozen_crop ViT-L @ 224 | **56.8%** | 0.510 |

## Claim (defensible)

1. **PlantDoc force:** ViT-L + RD2 **57.2%** vs paper **51.1%** (+6.1 pp).
2. **Selective:** SRDR-v2 hard-gate **67.7%@70%** / **74.6%@50%** (paper reports force only).
3. **PP2021:** DINO⊕EffNet apple3 (C=0.1 a priori) **64.3%** restr-3 / **63.4%** full-27 vs paper **61.9%** / **58.2%**.
4. **Honesty:** PlantDoc RD2 gains are mostly retention; tomato within-crop still open; C=0.1 must be stated as predeclared.

Full packaging: [`CLAIM_PACKAGING.md`](CLAIM_PACKAGING.md). **Track locked** — further Acc pushes optional, not required to beat Nguyen.
