# Baseline_implementation

Independent exact/faithful reproductions of the two primary base papers.

| Folder | Paper |
|---|---|
| `DG_PLDR_Zhan_EAAI_2025/` | Zhan et al., EAAI 2025 (DG-PLDR) |
| `Frozen_Foundation_Features_Nguyen_SAT_2026/` | Nguyen et al., SAT 2026 (frozen DINOv2-B) |
| `BASELINE_REPRODUCTION_REPORT/` | Methodology, inventory, audit |

See `STORAGE_NOTE.txt`: heavy artifacts live under `/tmp/ramendra_agriculture_baseline/`.

## Current runtime status (start here)

1. **Frozen DINOv2-B @224** — `nohup` pipeline running (feature extract → sklearn probe).  
   Monitor: `tail -f Frozen_Foundation_Features_Nguyen_SAT_2026/logs/full_reproduction.log`
2. **DG-PLDR full 200-epoch** — **do not start until Frozen finishes** (shared GPUs nearly full). Smoke test already passed. Official email-gated benchmarks still missing.

## Environment

```bash
conda activate plantdg   # torch 1.10.2+cu111
```
