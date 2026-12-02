# Reproducibility and Gap Analysis

**Audit date:** 2026-11-27  
**Scope:** Baseline_implementation Nguyen + DG-PLDR reproductions vs published papers.

---

## 1. What is reproduced faithfully (evidence-backed)

| Item | Evidence |
|---|---|
| Nguyen frozen DINOv2-B CLS + linear probe @224 | Features, joblib, metrics, predictions; independent recompute matches |
| Same @518 | Same; stage EXIT=0 in `run_518.log` |
| PlantDoc filtered eval N=236 for both resolutions | `plantdoc_test.pt` + predictions length |
| DG-PLDR-style training ablations on public data | Four full 200-epoch runs with best/last ckpts + `final_target/metrics.json` |
| Explicit non-use of Nguyen “crop-gate training” | Paper does not define it; correctly not claimed |

---

## 2. What is only approximated

| Item | Why |
|---|---|
| Nguyen exact PlantDoc image **list** identity | Paper N=236/27 matches ours; path-level list identity vs paper SI still unchecked |
| Nguyen multi-seed Table 2 means | Single seed 42 |
| Zhan DG-PLDR vs Table 9 | Public fallback dataset ≠ official DG-Plant |
| SSD / LPMS mathematical identity | Config switches + modules exist; equation-level parity not fully signed off |
| SDPM | Any simplified path must not be called exact paper SDPM |

---

## 3. Missing artifacts and methodological gaps

1. Official DG-Plant / email-gated packs.
2. Durable copy of `/tmp/ramendra_agriculture_baseline` onto project disk (`/DATA` ~6.4 GB free — blocker for safe archive).
3. Per-image DG-PLDR prediction TSVs (metrics JSON only).
4. Multi-seed Nguyen and DG runs.
5. Formal unit tests tying loss terms to paper equations.
6. Statistical tests / CIs for paper deltas (none run; none claimed).

---

## 4. Threats to validity

| Threat | Support in evidence |
|---|---|
| **Small target N (Nguyen N=236)** | High variance; ±2–3 pp gaps easy by chance |
| **Class imbalance / excluded classes** | Filtered PlantDoc; Macro-F1 ≠ Acc gap shows imbalance sensitivity |
| **Source–target shift** | PV val ~99% vs PlantDoc ~48–49% (Nguyen); DG source-val F1 ~0.995 vs target ~0.12–0.18 |
| **Protocol mismatch (Zhan)** | Dominant threat for numerical paper comparison |
| **Overfitting to source** | Strong source metrics + weak target consistent with lab→field DG problem; not proof of bug alone |
| **Artifact volatility** | Results under `/tmp` may disappear on reboot |
| **Cross-repo confusion** | Neetu `Agriculture_Proj-main` ViT-L runs must not be mixed |
| **DONE ≠ complete** | Mitigated here by checking features, joblib, ckpts, history length, and recompute |

---

## 5. Integrity rules applied

- No invented paper metrics.
- Missing cells = `NOT AVAILABLE`, not 0.
- COMPLETED requires stage outputs, not only log `DONE`.
- Approximate implementations labeled as such.
- No training restarted during this audit.
