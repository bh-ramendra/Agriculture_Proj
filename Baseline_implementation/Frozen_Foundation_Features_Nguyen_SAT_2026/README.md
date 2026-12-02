# Frozen foundation-model features reproduction (Nguyen et al., SAT 2026)

**Paper:** From laboratory to field: Frozen foundation-model features toward robust plant disease recognition  
**DOI:** 10.1016/j.atech.2026.102531  
**Official code:** none published — reconstructed from the paper.

## Method (paper-exact headline)

1. Freeze **DINOv2 ViT-B/14** (not ViT-L).
2. Feature = **class token** (768-d).
3. Preprocess: resize shorter side to `1.15 × size`, center-crop to 224 or 518.
4. Fit **sklearn** `LogisticRegression(penalty=l2, C=1.0, solver=lbfgs, max_iter=3000)` on PlantVillage **train** features only.
5. Evaluate on PlantDoc **test** split (paper reports 236 images / 27 classes).
6. PlantVillage split **80/10/10** stratified per class, per seed.

### Not in the paper

There is **no crop-gated probe** in Nguyen et al. 2026 (confirmed by full-text search). Crop-gating in the sibling `Agriculture_project/Code/` is a later project extension and is **intentionally omitted** here.

## Reported paper numbers (to compare)

| Setting | Acc | Macro-F1 |
|---|---:|---:|
| DINOv2-B @ 518 | 51.1% | 49.5 |
| DINOv2-B @ 224 | 48.3% | 45.5 |

## Quick start

```bash
cd /DATA/ramendra_2511ai39/Agriculture_project/Baseline_implementation/Frozen_Foundation_Features_Nguyen_SAT_2026
conda activate plantdg
bash scripts/download_datasets.sh
bash scripts/download_weights.sh
bash scripts/verify_datasets.sh

nohup env SKIP_518=0 bash scripts/run_all.sh > logs/full_reproduction.log 2>&1 &
echo $! > logs/run.pid
tail -f logs/full_reproduction.log
```

Heavy artifacts (weights, features, results) are symlinked to `/tmp/ramendra_agriculture_baseline/` because `/DATA` has ~1.3 GB free.
