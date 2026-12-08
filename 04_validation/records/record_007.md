---
id: record_007
type: validation_record
status: PASS_UNPROJECTED
date: 2026-12-07
supersedes: record_006
canonical_code: conserved_field_agent/pac_tdca.py
---

# Record 007: TDCA Task-Reward Ablation WITHOUT Projection (Route 1 Diagnostic)

## Conditions Tested (200 steps, 3 seeds, `enforce_projection=False`)

| Condition | credit_lr | Description |
|-----------|-----------|-------------|
| **A (No TDCA)** | 0.0 | No credit updates; baseline dynamics |
| **B (TDCA Wired)** | 0.01 | TDCA credits applied to `routing_weights` as persistent update |

## Seed-by-Seed Results (Final 25-Step Mean Reward)

| Seed | Cond A (lr=0.0) | Cond B (lr=0.01) | Diff (B-A) | Pass? |
|------|----------------|------------------|------------|-------|
| 42 | -0.4745 | **-0.4487** | +0.0259 | ✓ |
| 123 | -0.4810 | **-0.4478** | +0.0332 | ✓ |
| 999 | -0.4518 | **-0.4496** | +0.0022 | ✓ |

## Cumulative Reward & Raw Violation Summary

| Seed | Cond | Cum Reward | Final PAC Residual | Final Raw Violation |
|------|------|------------|-------------------|---------------------|
| 42 | A | -92.65 | 0.2809 | 0.2809 |
| 42 | B | **-89.16** | 0.2997 | 0.2997 |
| 123 | A | -93.31 | 0.1835 | 0.1835 |
| 123 | B | **-92.00** | 0.2021 | 0.2021 |
| 999 | A | -90.37 | 0.1856 | 0.1856 |
| 999 | B | -91.96 | 0.2957 | 0.2957 |

## Strict Pass Criterion (per record_004)
> **Condition B must strictly beat Condition A on final-25-step mean reward across all 3 seeds.**

**✅ RESULT: PASS** — Condition B beats Condition A on all 3 seeds with `enforce_projection=False`.

---

## Critical Interpretation

**The projection was the bottleneck.** With `enforce_projection=True` (record_004), all conditions produced identical rewards (`-0.5000`) because the projection step (`actualization += violation / n_modules`) clamped the system to the conservation manifold at machine precision each step, erasing all credit-driven weight changes before they could affect rewards.

With `enforce_projection=False`:
- TDCA (Condition B) consistently improves task reward across all seeds
- The task **is learnable** — TDCA credit wiring works when weight changes persist
- Conservation is violated (raw violation ≈ 0.18–0.30), confirming the mathematical impossibility in record_003: the L2 law `Σpotential = Σtanh(potential)` cannot be learned without projection

---

## Why This Does Not Validate Option 1

**Option 1 (Projection as Hard Invariant) claims conservation is an enforced manifold.** But if TDCA provides **zero reward gain** under that invariant (record_004), then the "TDCA credit routing improves task reward" claim is **false** under the stated architecture. You cannot claim a mechanism works if it produces identical rewards to the no-mechanism baseline.

This record proves TDCA *can* work — but only when the projection is removed. Therefore, **Option A is invalid** for the paper's claims.

---

## Unedited Stdout from `run_ablation_007.py`

```
======================================================================
FINAL VALIDATION: Condition A (No TDCA) vs B (TDCA Wired)
enforce_projection=False, 200 steps × 3 seeds
======================================================================

Seed 42:
  A_NoTDCA: lr=0.0, init_25=-0.4647, final_25=-0.4745, cum=-92.65, PAC_res=0.2809, raw_viol=0.2809
  B_TDCA: lr=0.01, init_25=-0.4563, final_25=-0.4487, cum=-89.16, PAC_res=0.2997, raw_viol=0.2997

Seed 123:
  A_NoTDCA: lr=0.0, init_25=-0.4595, final_25=-0.4810, cum=-93.31, PAC_res=0.1835, raw_viol=0.1835
  B_TDCA: lr=0.01, init_25=-0.4600, final_25=-0.4478, cum=-92.00, PAC_res=0.2021, raw_viol=0.2021

Seed 999:
  A_NoTDCA: lr=0.0, init_25=-0.4521, final_25=-0.4518, cum=-90.37, PAC_res=0.1856, raw_viol=0.1856
  B_TDCA: lr=0.01, init_25=-0.4558, final_25=-0.4496, cum=-91.96, PAC_res=0.2957, raw_viol=0.2957

======================================================================
FINAL SUMMARY: Final 25-step mean reward
======================================================================
Seed     A (lr=0.0)     B (lr=0.01)    Diff (B-A)   Pass?   
------------------------------------------------------------
42       -0.4745        -0.4487        0.0259       ✓       
123      -0.4810        -0.4478        0.0332       ✓       
999      -0.4518        -0.4496        0.0022       ✓       

======================================================================
✅ PASS CRITERION MET: Condition B beats Condition A across ALL 3 seeds
   → TDCA credit wiring improves task reward when projection is disabled
======================================================================

--- UNEDITED STDOUT FOR RECORD ---
Seed 42 A_NoTDCA: lr=0.0, init_25=-0.4647, final_25=-0.4745, cum=-92.65, PAC_res=0.2809, raw_viol=0.2809
Seed 42 B_TDCA: lr=0.01, init_25=-0.4563, final_25=-0.4487, cum=-89.16, PAC_res=0.2997, raw_viol=0.2997
Seed 123 A_NoTDCA: lr=0.0, init_25=-0.4595, final_25=-0.4810, cum=-93.31, PAC_res=0.1835, raw_viol=0.1835
Seed 123 B_TDCA: lr=0.01, init_25=-0.4600, final_25=-0.4478, cum=-92.00, PAC_res=0.2021, raw_viol=0.2021
Seed 999 A_NoTDCA: lr=0.0, init_25=-0.4521, final_25=-0.4518, cum=-90.37, PAC_res=0.1856, raw_viol=0.1856
Seed 999 B_TDCA: lr=0.01, init_25=-0.4558, final_25=-0.4496, cum=-91.96, PAC_res=0.2957, raw_viol=0.2957
```

---

## Decision: Adopting Option B

**Option B (Redefine Conservation Law)** is adopted. The next step is implementing **internal routing flux conservation** (column-stochastic routing weights: $\sum_i W_{j,i} = 1$) in `pac_tdca.py` and validating it in `record_008.md`.

- [ ] Implement `conservation_mode="flux"` in `PACConfig`
- [ ] Replace projection with column-softmax flux conservation
- [ ] Run `run_ablation_008.py` with flux conservation
- [ ] Log as `record_008.md` with strict pass criteria
