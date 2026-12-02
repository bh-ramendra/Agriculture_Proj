# Implementation comparison vs papers / official code

## DG-PLDR

| Item | Paper / official | This reproduction | Classification |
|---|---|---|---|
| Benchmark images | Email-gated packs | Public PV→PlantDoc 27-class reconstruction | Approximate (data blocker) |
| Backbone | ResNet-50 (and others) | ResNet-50 | Exact intent |
| Optimizer | SGD 0.045 / 200 ep / warmup 5 | Same | Exact |
| Batch size | 128 (official config) | 32 (GPU memory on shared V100s) | Documented deviation |
| SSD/LPMB/LPMS | Paper Sec 4 | Reimplemented (`src/ssd.py`, `prototypes.py`, `losses.py`) | Faithful reimplementation |
| Official GitHub V1 | CE source-train only | Not used as the SDPM source of truth | Documented gap |
| SSD math | Eqs. 6–13 | Softmax row-wise; sigmoid thr; L2 tokens; residual `/HW` | Documented deviations |
| Selection | Not always explicit | Source-val macro-F1 only | Leakage-safe choice |

## Frozen foundation features

| Item | Paper | This reproduction | Classification |
|---|---|---|---|
| Backbone | DINOv2 ViT-**B**/14 | ViT-B/14 encoder + official weights | Exact |
| Feature | CLS 768-d | CLS 768-d | Exact |
| Probe | sklearn LR C=1, lbfgs, 3000 | Same | Exact |
| Preprocess | 1.15× short side + center crop | Same | Exact |
| Splits | PV 80/10/10; PlantDoc test | Same protocol | Exact intent (counts verified at runtime) |
| Crop-gated head | **Not in paper** | **Not implemented** | Correct omission |
| Seeds | Multi-seed means in tables | Default seed 42; extend configs for 1,2 | Partial until multi-seed run |
