# DG-PLDR reproduction (Zhan et al., EAAI 2025)

**Paper:** Domain generalization plant leaf disease recognition: Toward from laboratory to field  
**DOI:** 10.1016/j.engappai.2025.111168  
**Official code:** https://github.com/seabearlmx/DG-PLDR (V1)

## Critical blockers / status

1. **Official packaged benchmarks are email-gated** (`seabearlmx@gmail.com`, organization email). Without `Plant_Src` / `Plant_Trg` (and apple/citrus/… packs), published table numbers **cannot** be claimed as exact reproduction.
2. **Public GitHub V1 does not ship SSD / LPMB / LPMS.** Official `*_dg_*.py` configs are standard mmpretrain source-train / target-test classifiers. SDPM modules are reimplemented here from Section 4.
3. **`/DATA` disk ~100% full** — datasets are symlinked; checkpoints/logs live under `/tmp/ramendra_agriculture_baseline/` (volatile across reboot).
4. Shared **4× V100** often near-full; set `CUDA_VISIBLE_DEVICES` to a free GPU.

## What this folder implements

| Component | Status |
|---|---|
| ResNet-50 ImageNet init, Full FT | Implemented |
| CE baseline (source-only DG protocol) | Implemented |
| SSD (Sec 4.2) | Faithful reimplementation (documented deviations in `src/ssd.py`) |
| LPMB + LPMS (Sec 4.3–4.4) | Faithful reimplementation |
| λ=0.1, m=0.99, τ=0.8 | Paper defaults |
| SGD lr=0.045, 200 epochs, warmup 5, cosine | Matched to official plant config |
| Official DG-Plant / DG-Apple / … tables | **Blocked** (email data) |
| Public PlantVillage→PlantDoc 27-class fallback | Runnable |

## Quick start

```bash
cd /DATA/ramendra_2511ai39/Agriculture_project/Baseline_implementation/DG_PLDR_Zhan_EAAI_2025
conda activate plantdg
bash scripts/download_datasets.sh
bash scripts/verify_datasets.sh

# smoke
CUDA_VISIBLE_DEVICES=0 python -m src.train --config configs/smoke.yaml --limit 64

# full (nohup)
nohup bash scripts/run_all.sh > logs/full_reproduction.log 2>&1 &
echo $! > logs/run.pid
tail -f logs/full_reproduction.log
```

Environment: conda **`plantdg`** (PyTorch 1.10.2+cu111).
