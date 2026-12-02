# Final reproduction audit

**Date started:** 2026-11-23  
**Projects:** independent baselines under `Baseline_implementation/`

## Phase checklist

| Phase | Status |
|---|---|
| 1 Environment audit | Done |
| 2 Paper analysis | Done (`literature_and_methodology.md`) |
| 3 Dataset acquisition | Partial — public sets symlinked; DG-PLDR official packs **blocked** |
| 4 Dataset verification | Runnable via `verify_datasets.sh` |
| 5 Implementation | Code scaffolds complete for both papers |
| 6 Sanity checks | **Done** — DG-PLDR smoke train OK; DINOv2-B forward OK; PlantDoc test count **236=paper** |
| 7 Full nohup experiments | **In progress** — Frozen `run_all.sh` PID in `logs/run.pid` (224 only; SKIP_518=1) |
| 8 Evaluation vs paper | Pending Frozen `summary.json` |
| 9 This audit | Living document |

## Hard blockers (do not paper over)

1. **DG-PLDR official benchmarks unavailable** without author email response.
2. **`/DATA` disk full (~1.3G free)** — no large re-downloads into project tree; artifacts on `/tmp`.
3. **Shared GPUs often saturated** (~28–32 GB used on each V100) — full ResNet-200-epoch and 518 feature jobs may need to wait for free memory.
4. **Nguyen crop-gated probe does not exist in the paper** — correctly not implemented.

## Scientific honesty labels

- DG-PLDR SDPM code: **faithful reimplementation** of paper equations with documented numerical deviations.
- DG-PLDR published table match: **unreproduced** until official packs arrive.
- Frozen DINOv2-B linear probe: designed for **exact / faithful** protocol match; await measured metrics.

## Monitor commands

```bash
tail -f .../logs/full_reproduction.log
ps -ef | grep -E 'python|run_all' | grep -v grep
nvidia-smi
```

## Next actions for the researcher

1. Email `seabearlmx@gmail.com` for DG-PLDR benchmark packs.
2. Free `/DATA` space or migrate `/tmp` artifacts to durable storage.
3. When a V100 has ≥8–10 GB free, launch Frozen `run_all.sh` first (feature extract + sklearn; lighter than 200-epoch ResNet), then DG-PLDR.
