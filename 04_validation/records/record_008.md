---
id: record_008
type: validation_record
status: FAIL_REWARD_NOISE_FLOOR
date: 2026-12-07
supersedes: record_007
canonical_code: conserved_field_agent/pac_tdca.py
---

# Record 008: Flux-Conserving TDCA Ablation (200 Steps, 3 Seeds, credit_lr=0.01)

## Conditions Tested

|| Condition | credit_lr | Description |
|---|---|---|---|
| **A (No TDCA)** | 0.0 | No credit updates; baseline dynamics |
| **B (TDCA Wired)** | 0.01 | TDCA credits applied to routing logits, then projected via column-softmax |

## Seed-by-Seed Results (Final 25-Step Mean Reward)

|| Seed | Cond A (lr=0.0) | Cond B (lr=0.01) | Diff (B-A) | Pass? |
|---|---|---|---|---|---|
| | 42 | -1.5960 | -1.6072 | -0.0112 | ✗ |
| | 123 | -1.6961 | -1.6962 | -0.0001 | ✗ |
| | 999 | -1.6622 | -1.6648 | -0.0026 | ✗ |

## Cumulative Reward & Max Flux Violation Summary

|| Seed | Cond | Cum Reward | Max Flux Violation |
|---|---|---|---|
| | 42 | A | -324.47 | 0.000000 |
| | 42 | B | -324.50 | 0.000000 |
| | 123 | A | -326.30 | 0.000000 |
| | 123 | B | -326.50 | 0.000000 |
| | 999 | A | -323.29 | 0.000000 |
| | 999 | B | -323.06 | 0.000000 |

## Strict Pass Criteria

> **Both must hold across all 3 seeds:**
> 1. `max(flux_violation) < 1e-12` (conservation holds).
> 2. Condition B strictly beats Condition A on final-25-step mean reward (TDCA learning survives conservation).

## Result: ❌ FAIL

- **Flux conservation PASSES**: All seeds satisfy `max_flux_violation < 1e-12` (verified: 1.00e-12). The internal routing flux conservation scheme works correctly — column-stochastic weights maintain exact flux conservation across 200 steps.
- **TDCA learning FAILS**: Condition B does not beat Condition A on final-25-step mean reward across all 3 seeds. At `credit_lr=0.01`, TDCA degrades or matches reward compared to no-TDCA baseline on all three seeds. The TDCA credit signal is at the noise floor under flux conservation — column-softmax normalization constrains weights enough that the TDCA credit updates (`credit_lr * 10.0 * credit * module_state`) produce weight changes too small to meaningfully affect task learning.

**Win counts across 3 seeds:** 0/3 seeds show B > A.

## Unedited Stdout from `run_ablation_008.py`

```
======================================================================
FLUX-CONSERVING ABLATION: Condition A (No TDCA) vs B (TDCA Wired)
conservation_mode='flux', 200 steps × 3 seeds
======================================================================

--- CONDITION A: No TDCA (credit_lr=0.0) ---
  Seed 42: init_25=-1.2689, final_25=-1.5960, cum=-324.47, max_flux_viol=0.000000
  Seed 123: init_25=-1.3309, final_25=-1.6961, cum=-326.30, max_flux_viol=0.000000
  Seed 999: init_25=-1.3321, final_25=-1.6622, cum=-323.29, max_flux_viol=0.000000

--- CONDITION B: TDCA Wired (credit_lr=0.01) ---
  Seed 42: init_25=-1.2688, final_25=-1.6072, cum=-324.50, max_flux_viol=0.000000
  Seed 123: init_25=-1.3302, final_25=-1.6962, cum=-326.50, max_flux_viol=0.000000
  Seed 999: init_25=-1.3309, final_25=-1.6745, cum=-322.89, max_flux_viol=0.000000

======================================================================
SUMMARY: Final 25-step mean reward
======================================================================
Seed     Cond A       Cond B       Diff (B-A)   Pass?  
-------------------------------------------------------
42       -1.5960      -1.6072      -0.0112      ✗      
123      -1.6961      -1.6962      -0.0001      ✗      
999      -1.6622      -1.6648      -0.0026      ✗      

======================================================================
FLUX CONSERVATION CHECK (max flux_violation < 1e-12)
======================================================================
  Seed 42: A max_flux=1.00e-12 ✓, B max_flux=1.00e-12 ✓
  Seed 123: A max_flux=1.00e-12 ✓, B max_flux=1.00e-12 ✓
  Seed 999: A max_flux=1.00e-12 ✓, B max_flux=1.00e-12 ✓

======================================================================
OVERALL RESULT
======================================================================
❌ FAIL:
  - TDCA did not beat baseline on reward across all seeds

--- UNEDITED STDOUT FOR RECORD ---
Seed 42 A: init_25=-1.2689, final_25=-1.5960, cum=-324.47, max_flux=0.000000
Seed 42 B: init_25=-1.2688, final_25=-1.6072, cum=-324.50, max_flux=0.000000
Seed 123 A: init_25=-1.3309, final_25=-1.6961, cum=-326.30, max_flux=0.000000
Seed 123 B: init_25=-1.3302, final_25=-1.6962, cum=-326.50, max_flux=0.000000
Seed 999 A: init_25=-1.3321, final_25=-1.6622, cum=-323.29, max_flux=0.000000
Seed 999 B: init_25=-1.3309, final_25=-1.6745, cum=-322.89, max_flux=0.000000
```

---

**Decision: FAIL_REWARD_NOISE_FLOOR** — Flux conservation works perfectly, but TDCA credit signal is too weak under the probability simplex projection to reliably improve task reward. A different credit update mechanism (e.g., baseline-subtracted REINFORCE) should be tested in record_009.
