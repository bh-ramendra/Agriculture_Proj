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
| Ours hard-gate ViT-L @ 518 | **59.7%** ± 1.3 | 59.8% ± 1.3 | **0.998** | `nguyen_protocol/pp2021_srdr_vitl14_518.json` |
| Ours flat linear ViT-L @ 518 | 58.7% ± 1.1 | 59.8% ± 1.3 | 0.980 | same |
| Ours SRDR hard-gate @70% keep | 65.5% | — | — | same |

## Our protocol — PlantDoc (28 classes, 2,578 images) — not comparable to 51.1%

| Method | Acc | Macro-F1 |
|--------|-----|----------|
| frozen_crop ViT-L @ 224 | **56.8%** | 0.510 |

## Claim (defensible)

1. **Force Acc:** ViT-L + RD2 / hard-gate beats Nguyen’s published PlantDoc 51.1%; PP2021 full-27 matches/slightly beats 58.2%.
2. **Novelty angle:** SRDR selective within-crop commitment improves Acc when abstaining on low-confidence field images (PlantDoc 67.7% @70% keep).
3. **Honesty:** within-crop disease discrimination (tomato; PP2021 restricted-3) is **not** solved; RD2 gains are largely retention.
