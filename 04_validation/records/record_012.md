---
id: record_012
type: validation_record
status: HYPERPARAMETER_SWEEP_BEST_LR_0.1_DECAY_0.99
date: 2026-12-07
supersedes: none
canonical_code: conserved_field_agent/pac_tdca.py (defaults UNCHANGED)
script: 04_validation/run_ablation_012.py
---

# Record 012: Oracle-Ceiling Gap Sweep (why REINFORCE captured ~9%)

**Status:** `HYPERPARAMETER_SWEEP_BEST_LR_0.1_DECAY_0.99`
**Date:** 2026-12-07 · **Package:** `conserved-field-agent==0.1.0` (defaults **not** modified)

## 1. Question

`record_011` showed the packaged REINFORCE router gaining **+7.05** against a
**+78.3989** oracle ceiling (`record_010` §1) — only **~9.0%** of available leverage.
Is that a property of the *mechanism*, or just of the default hyperparameters
(`reinforce_lr=-0.01`, `reinforce_reward_decay=0.99`)?

## 2. Method

Controlled grid over the **packaged** `PAC_TDCA_Integration`
(`conservation_mode="flux"`, `routing_mode="reinforce"`), 5 seeds
(`42, 123, 999, 7, 2026`) × 1,000 steps:

- `reinforce_lr` ∈ {-0.01, -0.05, -0.1, -0.2}
- `reinforce_reward_decay` ∈ {0.9, 0.99}

Baseline is `routing_mode="none"` (router off). The task reward is fed back one
step delayed (the packaged router consumes the last step's reward), matching
`record_011`'s verification loop. `% of ceiling` = Δ / 78.3989 × 100.

## 3. Results

Router-off baseline: mean **-1655.1117 ± 22.2727**, `max_flux = 1.00e-12`.

| `reinforce_lr` | `decay` | mean cum_reward | Δ vs off | % of ceiling | wins | max_flux |
|---:|---:|---:|---:|---:|---:|---|
| -0.01 | 0.90 | -1654.5149 | +0.5968 | 0.76% | 5/5 | 1.00e-12 |
| -0.05 | 0.90 | -1652.1100 | +3.0017 | 3.83% | 5/5 | 1.00e-12 |
| -0.10 | 0.90 | -1649.0341 | +6.0776 | 7.75% | 5/5 | 1.00e-12 |
| -0.20 | 0.90 | -1642.5445 | +12.5671 | 16.03% | 5/5 | 1.00e-12 |
| -0.01 | 0.99 | -1648.0612 | +7.0505 | 8.99% | 5/5 | 1.00e-12 |
| -0.05 | 0.99 | -1621.3123 | +33.7994 | 43.11% | 5/5 | 1.00e-12 |
| **-0.10** | **0.99** | **-1620.3140** | **+34.7977** | **44.39%** | **5/5** | 1.00e-12 |
| -0.20 | 0.99 | -1672.8541 | -17.7424 | -22.63% | 1/5 | 1.00e-12 |

The `-0.01 / 0.99` row reproduces `record_011`'s **+7.05** exactly, confirming the
sweep is wired against the same code path.

## 4. Findings

1. **The 9% was a hyperparameter artifact, not a mechanism limit.** Holding decay
   at 0.99 and raising `|lr|` from 0.01 → 0.10 lifts capture from 8.99% → **44.39%**
   (Δ +7.05 → +34.80), still 5/5 wins, flux 1e-12.
2. **The baseline decay matters as much as the LR at small steps.** At
   `lr=-0.01`, decay 0.9 gives only 0.76% vs 8.99% at decay 0.99 — a long-horizon
   baseline is required for the credit signal to become informative.
3. **There is a stability cliff.** `lr=-0.20, decay=0.99` **diverges** the router:
   Δ flips to **-17.74** and wins collapse to **1/5**. `lr=-0.10` is the largest
   stable step tested. Note `lr=-0.20, decay=0.90` stays positive (16.03%) — so
   the instability is the *interaction* of large step × long baseline, not the LR
   alone. Flux stays 1e-12 in every row (conservation is projection-enforced and
   cannot be violated even when the router diverges) — flux discipline is **not**
   a proxy for router health.
4. **Best stable configuration: `reinforce_lr=-0.10`, `reinforce_reward_decay=0.99`** —
   highest Δ among the 7 configs with 5/5 wins, zero divergence, and flux < 1e-12.

## 5. Caveats

- Only 8 grid points were tested; the true optimum between -0.10 and -0.20 is
  unmeasured. Do **not** extrapolate `lr=-0.15` behavior from this record.
- The oracle ceiling (+78.3989) comes from 50 random matrices on Seed 42 only
  (`record_010` §1); capturing "44% of ceiling" is relative to that single-seed
  upper bound, not a per-seed attainable target.
- 1000 steps, module_dim=64, n_modules=4, CPU only. No other task is claimed.

## 6. Action taken

**None to the package.** Per instruction, `conserved_field_agent/pac_tdca.py`
defaults were **not** changed and the version was **not** bumped. The v0.1.0
released default remains `reinforce_lr=-0.01`. Adopting `-0.10` is a `v0.2.0`
decision that requires re-running the packaged verification and full test suite
before any default change.

## 7. Unedited stdout

```
============================================================================================
record_012 SWEEP | packaged PAC_TDCA_Integration | flux + reinforce
seeds=[42, 123, 999, 7, 2026] steps=1000 oracle_gap=78.3989
============================================================================================

[baseline] routing_mode='none'
  seed   42: cum= -1629.47  max_flux=1e-12
  seed  123: cum= -1665.95  max_flux=1e-12
  seed  999: cum= -1641.07  max_flux=1e-12
  seed    7: cum= -1692.90  max_flux=1e-12
  seed 2026: cum= -1646.17  max_flux=1e-12
  mean=-1655.1117 +/- 22.2727  max_flux=1.00e-12  diverged=False

--------------------------------------------------------------------------------------------
     lr  decay     mean cum      std     delta   %ceil   wins   max_flux   ok
--------------------------------------------------------------------------------------------
  -0.01   0.90   -1654.5149  22.2984   +0.5968   0.76%    5/5   1.00e-12    Y
  -0.05   0.90   -1652.1100  22.4689   +3.0017   3.83%    5/5   1.00e-12    Y
  -0.10   0.90   -1649.0341  22.7883   +6.0776   7.75%    5/5   1.00e-12    Y
  -0.20   0.90   -1642.5445  23.4883  +12.5671  16.03%    5/5   1.00e-12    Y
  -0.01   0.99   -1648.0612  22.5063   +7.0505   8.99%    5/5   1.00e-12    Y
  -0.05   0.99   -1621.3123  23.3027  +33.7994  43.11%    5/5   1.00e-12    Y
  -0.10   0.99   -1620.3140  26.3976  +34.7977  44.39%    5/5   1.00e-12    Y
  -0.20   0.99   -1672.8541  31.5781  -17.7424 -22.63%    1/5   1.00e-12    Y
--------------------------------------------------------------------------------------------

Eligible (5/5 wins AND flux<1e-12 AND no divergence): 7
BEST STABLE: reinforce_lr=-0.1, decay=0.99 -> mean=-1620.3140, delta=+34.7977 (44.39% of ceiling), wins=5/5, max_flux=1.00e-12
============================================================================================
```
