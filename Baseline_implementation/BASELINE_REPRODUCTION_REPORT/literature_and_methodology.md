# Literature and methodology extraction

## Paper 1 — DG-PLDR (Zhan et al., EAAI 2025)

**Objective.** Laboratory → field domain generalization for plant leaf disease recognition without target labels.

**Benchmarks.** Six packaged DG benchmarks (DG-Plant, DG-Apple, DG-Citrus, DG-Rice, DG-Tomato, DG-Wheat). Source = laboratory public sets; target = field public sets. Train/test ratio within domains reported as **6:4** (Table 1).

**DG-Plant sources (paper).** Source mainly PlantVillage; target mainly PlantDoc; 27 classes in official config metainfo.

**Method (SDPM).**
- Encoder + classifier
- **SSD** (Eqs. 6–13): style-insensitive relation masking between `x` and augmented `A(x)`
- **LPMB** (Eqs. 14–16): momentum logit prototypes `m=0.99`
- **LPMS / L_lpcl** (Eq. 17): contrastive matching of logits to prototypes, `τ=0.8`
- Total loss (Eq. 18): `L = L_cls + λ L_lpcl` with `λ=0.1` (PDF typesets `L_seg`; CE definition implies classification)

**Optimization (official plant ResNet config + paper Sec 5.1).** SGD lr=0.045, momentum=0.9, wd=4e-5, 200 epochs, 2× RTX 3090, input 224, Full vs Freeze FT strategies. Metrics: Accuracy, Precision, Recall, F1.

**Official repo gap.** V1 mmpretrain configs implement source-train / target-test CE only; SSD/LPMB/LPMS absent.

## Paper 2 — Frozen foundation features (Nguyen et al., SAT 2026)

**Objective.** Show frozen self-supervised features transfer lab→field better than fine-tuned conventional backbones; fine-tuning DINOv2 collapses transfer.

**Data.** PlantVillage → PlantDoc; alphabetically sorted **27-class** intersection; PV **80/10/10**; PlantDoc **test** only (~236 images).

**Headline method.** Frozen **DINOv2 ViT-B/14**; CLS token 768-d; sklearn multinomial logistic regression `C=1.0`, `lbfgs`, `max_iter=3000`. Preprocess: shorter side `1.15×`, center crop 224/518.

**Reported.** DINOv2-B@518: 51.1% / 49.5 F1; @224: 48.3% / 45.5 F1. Full FT collapses ~50.6% → ~29.4%.

**Not in paper.** Crop-gated linear probe (project extension elsewhere) — excluded from this baseline.
