# Final Research Decision

**Date:** 2026-11-27  
**Auditor mode:** Read-only execution + paper comparison

---

## 1. Overall status

| Track | Execution | Paper claim readiness |
|---|---|---|
| Nguyen DINOv2-B 224 | **COMPLETED** | **CONDITIONAL GO** for “close linear-probe reproduction under our filtered PlantDoc protocol” |
| Nguyen DINOv2-B 518 | **COMPLETED** | **CONDITIONAL GO** for reporting our numbers; **NO-GO** for claiming exact Table-2 match (gap ~2 pp) without list/seed alignment |
| Nguyen crop-gate | **NOT STARTED** | Correct — not a paper method |
| DG-PLDR components (public data) | **COMPLETED** (4 full runs) | **NO-GO** for claiming Zhan Table 9 / official DG-Plant reproduction |
| Official DG-Plant protocol | **NOT STARTED** | Blocked on data |

**Aggregate recommendation for “we reproduced the published papers”:**

### **CONDITIONAL GO** (Nguyen linear probe) / **NO-GO** (Zhan official DG-PLDR)

Do **not** publish a joint claim that both baselines are faithfully reproduced. Split claims by paper.

---

## 2. Defensible scientific claims

1. Frozen DINOv2-B features + logistic regression were extracted and probed at **224** and **518**; PlantDoc metrics are **independently recomputable** from saved features and joblib (N=236).
2. Our 224 PlantDoc result (**48.73% / 47.96%**, N=236) is within ~0.4 pp accuracy of Nguyen’s **48.3% / 45.5%**; paper also specifies PlantDoc test N=236 / 27 classes.
3. Our 518 PlantDoc result (**49.15% / 46.65%**) is below Nguyen’s multi-seed **51.1 ± 0.7% / 49.5%**; single-seed gap unproven as systematic error.
4. Four DG-PLDR-style ResNet-50 ablations finished 200 epochs on the **public** PV→PlantDoc reconstruction with saved best checkpoints and target metrics.
5. Under that public protocol, target accuracy remains low (~12–18%) while source validation F1 is ~0.995 — consistent with strong domain shift.
6. Official Zhan DG-Plant numbers are **not** comparable to our DG metrics until official packs are used.

---

## 3. Claims that cannot yet be made

1. Exact numerical reproduction of Nguyen Table 2 (especially 518; multi-seed).
2. Faithful reproduction of Zhan DG-PLDR Table 9 / DG-Plant.
3. That SSD/LPMS modules are equation-identical to the paper.
4. That full DG-PLDR improves over baseline on official data (our public ablations show otherwise — protocol-limited).
5. Statistical significance of any paper–ours delta.
6. That log `DONE` alone proved completion (we required artifacts; still warn for future runs).

---

## 4. Prioritized next steps

| Priority | Action | Prerequisite |
|---|---|---|
| **P0** | Archive `/tmp/ramendra_agriculture_baseline` off volatile storage | Free `/DATA` space or external durable volume |
| **P1** | Align Nguyen PlantDoc image list / class filter with paper supplementary | Paper SI or author lists |
| **P1** | Multi-seed Nguyen 224/518 (report mean±std) | GPU time; disk for features |
| **P0 (Zhan)** | Obtain official DG-Plant packs | Author email / license |
| **P2** | Equation-level SSD/LPMS/SDPM fidelity review + unit tests | Paper + optional official code |
| **P3** | Re-run DG ablations **only after** official data | P0 Zhan |
| — | Do **not** restart public DG training solely to chase paper Table 9 | Protocol mismatch |

**Next experiment to prioritize (if one must be chosen):**  
**Obtain and validate official DG-Plant data**, then re-run ResNet-50 baseline under paper protocol — before any further DG-PLDR ablations aimed at paper claims. In parallel, **archive Nguyen artifacts** so completed work is not lost.

If author data remains unavailable: document the public-protocol DG ablation as a **proxy study**, not a paper reproduction.

---

## 5. Decision codes (for tracking)

| Code | Meaning for this project |
|---|---|
| **GO** | Not issued for joint “both papers reproduced” |
| **CONDITIONAL GO** | Nguyen DINOv2-B linear probe results may be reported with protocol caveats |
| **NO-GO** | Zhan official reproduction claims; SDPM-as-exact; crop-gate-as-Nguyen |
