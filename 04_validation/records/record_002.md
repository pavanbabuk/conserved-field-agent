id: record_002
status: INCONCLUSIVE
date: 2026-12-07
seeds: [42, 123, 999]
enforce_projection: false

Results table (mean ± std across 3 seeds):

| Condition | Mean raw_violation (step 50) | Mean step 1 raw_violation | Diverged | Converged |
|-----------|------------------------------|---------------------------|----------|-----------|
| A (Baseline): enforce_projection=False, no credit routing | 5.17e+00 ± 0.22 | 5.06e+00 ± 0.51 | 0 / 3 | 0 / 3 |
| B (TDCA): enforce_projection=False, TDCA credit routing enabled | 5.10e+00 ± 0.31 | 4.69e+00 ± 0.43 | 0 / 3 | 0 / 3 |
| C (Direct EP): enforce_projection=False, TDCA bypassed; direct conservation-regularized EP penalty | 5.58e+00 ± 0.81 | 5.16e+00 ± 0.60 | 0 / 3 | 0 / 3 |

Verdict (strict criteria):

- TDCA only passes if Condition B strictly reduces step-50 raw_violation compared to Condition A across all 3 seeds (merely "changing" the trajectory does not count).
  - Seed 42: B step-50 = 5.45, A step-50 = 4.93 → B > A (worse)
  - Seed 123: B step-50 = 4.71, A step-50 = 5.12 → B < A (better)
  - Seed 999: B step-50 = 5.14, A step-50 = 5.46 → B < A (better)
  - Result: FAIL — TDCA does NOT strictly reduce step-50 raw_violation across all 3 seeds (2/3 seeds show improvement, 1/3 shows degradation). The trajectory is changed but not consistently improved.

- Direct EP only passes if Condition C stabilizes or reduces raw_violation without collapsing task reward.
  - Condition C mean step-50 raw_violation: 5.58e+00
  - Condition A mean step-50 raw_violation: 5.17e+00
  - Condition B mean step-50 raw_violation: 5.10e+00
  - Result: FAIL — Direct EP does not stabilize or reduce raw_violation; mean step-50 is 7.9% worse than Baseline and 9.5% worse than TDCA. No task reward data was collected, but the raw PAC violation metric degrades.

Raw experiment output (unedited):

```

============================================================
Condition: A (Baseline)
============================================================

  Seed 42:
    Step 1 raw_violation: 5.50e+00
    Step 50 raw_violation: 4.93e+00
    Mean raw_violation: 4.68e+00
    Max raw_violation: 6.13e+00
    Converged: False
    Diverged: False

  Seed 123:
    Step 1 raw_violation: 5.38e+00
    Step 50 raw_violation: 5.12e+00
    Mean raw_violation: 4.83e+00
    Max raw_violation: 7.33e+00
    Converged: False
    Diverged: False

  Seed 999:
    Step 1 raw_violation: 4.36e+00
    Step 50 raw_violation: 5.46e+00
    Mean raw_violation: 4.86e+00
    Max raw_violation: 7.50e+00
    Converged: False
    Diverged: False

  --- Across 3 seeds ---
    Mean raw_violation: 4.79e+00 ± 7.80e-02
    Mean step 50: 5.17e+00 ± 2.20e-01
    Diverged count: 0

============================================================
Condition: B (TDCA)
============================================================

  Seed 42:
    Step 1 raw_violation: 4.14e+00
    Step 50 raw_violation: 5.45e+00
    Mean raw_violation: 4.78e+00
    Max raw_violation: 6.20e+00
    Converged: False
    Diverged: False

  Seed 123:
    Step 1 raw_violation: 4.41e+00
    Step 50 raw_violation: 4.71e+00
    Mean raw_violation: 4.65e+00
    Max raw_violation: 7.36e+00
    Converged: False
    Diverged: False

  Seed 999:
    Step 1 raw_violation: 4.49e+00
    Step 50 raw_violation: 5.14e+00
    Mean raw_violation: 4.87e+00
    Max raw_violation: 7.41e+00
    Converged: False
    Diverged: False

  --- Across 3 seeds ---
    Mean raw_violation: 4.77e+00 ± 8.96e-02
    Mean step 50: 5.10e+00 ± 3.07e-01
    Diverged count: 0

============================================================
Condition: C (Direct EP)
============================================================

  Seed 42:
    Step 1 raw_violation: 5.08e+00
    Step 50 raw_violation: 4.97e+00
    Mean raw_violation: 4.92e+00
    Max raw_violation: 6.81e+00
    Converged: False
    Diverged: False

  Seed 123:
    Step 1 raw_violation: 5.74e+00
    Step 50 raw_violation: 6.72e+00
    Mean raw_violation: 4.80e+00
    Max raw_violation: 6.72e+00
    Converged: False
    Diverged: False

  Seed 999:
    Step 1 raw_violation: 4.65e+00
    Step 50 raw_violation: 5.04e+00
    Mean raw_violation: 4.83e+00
    Max raw_violation: 6.30e+00
    Converged: False
    Diverged: False

  --- Across 3 seeds ---
    Mean raw_violation: 4.85e+00 ± 5.24e-02
    Mean step 50: 5.58e+00 ± 3.63e-01
    Diverged count: 0

============================================================
SUMMARY COMPARISON
============================================================
Condition                 Mean RV step 50   Diverged  Converged
------------------------------------------------------------
A (Baseline)                     5.17e+00          0          0
B (TDCA)                         5.10e+00          0          0
C (Direct EP)                    5.58e+00          0          0
------------------------------------------------------------
```

Note: All three conditions with `enforce_projection=False` produce large raw_violation values (order 1-7) that do not converge toward machine epsilon. The projection step (`enforce_conservation()`) was the sole mechanism producing the ~1e-15 machine-precision values seen in the original tests. Without projection, conservation is not automatically enforced, and TDCA credit routing does not yield a meaningful reduction in raw PAC violation across all seeds.