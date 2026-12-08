---
id: record_015
type: validation_record
status: MIXED_REGIME_FAIL_CARTPOLE_PASS_UNSCALED_CI
date: 2026-12-08
supersedes: none
canonical_code: conserved_field_agent/pac_tdca.py (defaults UNCHANGED)
scripts:
  - 04_validation/run_benchmark_015_regime.py
  - 04_validation/run_benchmark_015_cartpole.py
  - 04_validation/kaggle_track2_benchmarks.ipynb (full 10-seed rerun)
package_version: 0.2.0 (unchanged)
---

# Record 015: v0.3.0 Track 2 — Non-Stationary and Control Benchmarks

**Status:** `MIXED_REGIME_FAIL_CARTPOLE_PASS_UNSCALED_CI`
**Date:** 2026-12-08 · **Package:** `0.2.0` (deliberately **not** bumped)
**Settings under test:** `reinforce_lr=-0.05`, `reinforce_reward_decay=0.99` (v0.2.0 default)

---

## 1. Benchmark A — non-stationary regime shift: **FAIL**

2,000-step streaming task; target module **and** target vector flip abruptly every
500 steps (4 regimes). 10 seeds, paired `reinforce` vs `none`.

### 1.1 Overall (decay 0.99)

| Metric | Value |
|---|---|
| Δ (reinforce − none) mean ± std | **−141.9035 ± 48.7259** |
| 95% CI | **[−176.7599, −107.0470]** |
| Paired wins | **0/10** |
| `max_flux_violation` | 1.00e-12 |

### 1.2 Per-regime Δ — the router helps ONLY in Regime 1

| Regime | off (mean) | on (mean) | Δ | wins |
|---|---:|---:|---:|---:|
| 1 (steps 0–499) | −820.71 | −802.25 | **+18.46** | **10/10** |
| 2 (500–999) | −923.17 | −967.72 | −44.55 | 0/10 |
| 3 (1000–1499) | −932.19 | −988.10 | −55.91 | 0/10 |
| 4 (1500–1999) | −967.62 | −1027.53 | −59.90 | 0/10 |

**Post-shift (regimes 2–4):** Δ = −53.4555, 95% CI [−61.6889, −45.2220].
`ADAPTS_AFTER_SHIFT = False`.

This is the diagnostic the benchmark was built to produce: REINFORCE **learns the
first regime well** (10/10 wins), then **carries a stale routing preference into
every later regime and actively hurts** (0/10 in all three). The logit update has
no mechanism to detect or react to a distribution shift — it keeps reinforcing
whatever paid off before the flip.

### 1.3 Faster decay (0.90) — reduces damage, does not fix it

Because 0.99 failed, the pre-registered fallback decay=0.90 was run:

| Metric | decay 0.99 | decay 0.90 |
|---|---|---|
| Overall Δ | −141.9035 | **−4.7843** |
| 95% CI | [−176.76, −107.05] | [−8.1618, −1.4069] |
| Paired wins | 0/10 | 0/10 |
| Regime 1 Δ | +18.46 | +1.53 |
| Regime 2 Δ | −44.55 | −1.19 |
| Regime 3 Δ | −55.91 | −2.26 |
| Regime 4 Δ | −59.90 | −2.86 |
| `max_flux` | 1e-12 | 1e-12 |

A shorter baseline cuts the *magnitude* of the post-shift harm ~30×
(−141.9 → −4.78), which confirms **baseline lag is a major contributor**. But the
sign never flips: it is still negative in every post-shift regime and 0/10 on
overall wins. Faster decay is palliative, not a fix. The remaining failure is in
the update rule's inability to re-explore, not only in the baseline horizon.

**Verdict: `FAIL` / `NEGATIVE_RESULT`.** REINFORCE with the shipped default does
not generalize to non-stationary targets. No tuning was done to make this look
better; both decay settings are reported unedited.

---

## 2. Benchmark B — CartPole-v1: **9/10 wins, wide CI**

`gymnasium` 1.1.1 in the dev environment only (**not** a core dependency).
4D observation broadcast into 4 modules (signal in module 0, others ×0.1);
action = threshold on module 0's state mean; env reward fed back via
`agent.step(..., rewards=...)`.

**Full spec run: 10 seeds × 200 episodes, native 500-step cap** (possible only
after the PACTree O(1) fix in §3 — the pre-fix run was intractable).

| Seed | off return | on return | Δ | mean ep steps off/on |
|---|---:|---:|---:|---|
| 42 | 97.84 | 359.44 | +261.60 | 98 / 359 |
| 123 | 24.20 | 28.88 | +4.68 | 24 / 29 |
| 999 | 32.13 | 37.97 | +5.84 | 32 / 38 |
| 7 | 45.51 | 420.18 | +374.67 | 46 / 420 |
| 2026 | 14.93 | 16.96 | +2.03 | 15 / 17 |
| 101 | 26.86 | 51.70 | +24.85 | 27 / 52 |
| 202 | 10.86 | 11.72 | +0.87 | 11 / 12 |
| 303 | 394.33 | 456.43 | +62.09 | 394 / 456 |
| 404 | 22.84 | 21.35 | −1.49 | 23 / 21 |
| 505 | 10.86 | 11.16 | +0.30 | 11 / 11 |

| Metric | Value |
|---|---|
| Mean return off → on | **68.04 → 141.58** |
| Paired Δ mean ± std | **+73.5435 ± 133.0237** |
| 95% CI (t, df=9) | **[−21.6159, +168.7029]** |
| Paired wins | **9/10** |
| `max_flux_violation` | 1.00e-12 |

**Reading:** the router wins on 9 of 10 seeds and doubles mean return, and the
effect is driven by genuine behaviour change (episode length 68 → 142 steps; two
seeds reach 359 and 420 steps). But the 95% CI still **includes 0**: the
distribution is dominated by two large seeds (+261.60, +374.67), so the std
(133.0) is nearly twice the mean (73.5). With n=10 this is **directionally
strong but not statistically significant**. It is reported as such — not as a
clean pass.

Two seeds are also informative in the other direction: seed 7's *baseline* is only
45.5 while the routed agent reaches 420, and seed 404 slightly regresses
(−1.49). The variance is between-seed, not within-seed.

Caveat unchanged: there is no policy head; the action is a **fixed threshold
readout**, so this measures routing leverage on a fixed readout, not policy
learning. Episodes reaching the 500-step cap are truncated.

## 3. PACTree O(T) step scaling — found, fixed, verified

### 3.1 Root cause

`PACTreeNode.get_state()` reconstructed state by replaying every retained delta:

```python
for v in range(1, version + 1):      # O(T) per call
    if (key, v) in self.deltas:
        state += self.deltas[(key, v)]
```

and `put_delta()` never evicted, so `self.deltas` grew without bound. Since
`step()` calls `get_state` + `put_delta` for every module, per-step cost grew
linearly with step count and memory grew without limit.

### 3.2 Before the fix (pre-record measurement)

| step | step cost | retained deltas |
|---:|---:|---:|
| 1 | 0.796 ms | 4 |
| 100 | 0.806 ms | 400 |
| 400 | 1.433 ms | 1,600 |
| 800 | 2.183 ms | 3,200 |
| 1200 | 2.813 ms | 4,800 |

Growth with step count; unbounded retention.

### 3.3 Fix

`PACTreeNode` now keeps an **O(1) running accumulator** (`self._acc[key]`, updated
incrementally in `put_delta`) so `get_state()` returns the exact total in constant
time, and a per-key bounded history (`max_history`, default `capacity`, evicted
via a deque) so retained deltas stay capped while `total_deltas` remains an
unbounded O(1)-memory counter. `save()`/`load()` are unaffected (they serialize
the agent's state arrays, not the delta log) and remain bit-exact.

### 3.4 After the fix (`04_validation/measure_step_scaling.py`, 5,000 steps)

```
==========================================================================
step() scaling | 5000 steps | n_modules=4 dim=32
==========================================================================
  step    step_ms  retained_deltas  total_deltas
--------------------------------------------------------------------------
     1      0.909                4             4
    50      0.685              200           200
   100      0.682              400           400
   200      0.689              800           800
   400      0.709             1600          1600
   800      0.784             3200          3200
  1200      0.999             4096          4800
  2000      0.844             4096          8000
  3000      0.792             4096         12000
  5000      0.784             4096         20000
--------------------------------------------------------------------------
retained deltas after 5000 steps: 4096 (bounded by max_history=1024)
total deltas applied: 20000 (unbounded counter, O(1) memory)

step100=0.682ms  step5000=0.784ms  ratio=1.15x
EXPECTATION: ratio should be ~O(1) (< 3x), not growing with step count.
==========================================================================
```

**step(100) → step(5000) ratio: 1.15×** (was growing ~3.5× by step 1200 and
unbounded thereafter). Retained deltas plateau at 4,096 (= 4 modules × 1024
`max_history`) while 20,000 total deltas have been applied — memory is now O(1).

### 3.5 Regression tests

`tests/test_pactree_scaling.py` (6 tests) locks this in:
`get_state` equals the exact delta sum; history stays bounded; `get_state` cost
does not grow with history; **step latency at 5,000 is < 3× that at 100**;
retained deltas do not grow with step count; flux conservation and bit-exact
`save`/`load` still hold.

Full suite: **29 passed** (23 previous + 6 new).

## 4. Guardrails honoured

- Version remains **0.2.0**; `PACConfig` defaults unmodified.
- No new core dependencies (`gymnasium` is dev-only; not in `pyproject.toml`).
- `swarm_desk` and existing stashes untouched.
- Both benchmarks reported as measured; the negative result was not tuned away.

---

## 5. Unedited stdout

### 5.1 Benchmark A — `run_benchmark_015_regime.py`

```
============================================================================================
Benchmark A: non-stationary regime shift | decay=0.99 | 10 seeds x 2000 steps (4 regimes x 500)
============================================================================================
seed   42: off= -3596.20  on= -3728.39  d= -132.19
seed  123: off= -3575.27  on= -3760.27  d= -185.00
seed  999: off= -3661.29  on= -3864.73  d= -203.43
seed    7: off= -3758.69  on= -3820.71  d=  -62.02
seed 2026: off= -3669.41  on= -3795.04  d= -125.63
seed  101: off= -3666.20  on= -3890.22  d= -224.02
seed  202: off= -3560.16  on= -3679.18  d= -119.02
seed  303: off= -3631.44  on= -3765.94  d= -134.50
seed  404: off= -3678.24  on= -3781.01  d= -102.77
seed  505: off= -3640.04  on= -3770.50  d= -130.46
--------------------------------------------------------------------------------------------
OVERALL delta: mean=-141.9035 std=48.7259 95%CI=[-176.7599, -107.0470] wins=0/10

Per-regime delta (does it ADAPT after a shift?):
 regime      off_sum       on_sum      delta   wins
      1      -820.71      -802.25     +18.46   10/10
      2      -923.17      -967.72     -44.55    0/10
      3      -932.19      -988.10     -55.91    0/10
      4      -967.62     -1027.53     -59.90    0/10

max_flux_violation = 1.00e-12 (must be <= 1e-12)
POST-SHIFT (regimes 2-4) delta: mean=-53.4555 95%CI=[-61.6889, -45.2220]
ADAPTS_AFTER_SHIFT=False  ALL_REGIMES_POSITIVE=False
flux_ok=True
============================================================================================

0.99 failed to adapt post-shift -> testing faster decay 0.90

============================================================================================
Benchmark A: non-stationary regime shift | decay=0.9 | 10 seeds x 2000 steps (4 regimes x 500)
============================================================================================
seed   42: off= -3596.20  on= -3596.33  d=   -0.13
seed  123: off= -3575.27  on= -3585.00  d=   -9.73
seed  999: off= -3661.29  on= -3671.60  d=  -10.30
seed    7: off= -3758.69  on= -3759.20  d=   -0.52
seed 2026: off= -3669.41  on= -3670.82  d=   -1.41
seed  101: off= -3666.20  on= -3677.96  d=  -11.76
seed  202: off= -3560.16  on= -3568.77  d=   -8.61
seed  303: off= -3631.44  on= -3634.67  d=   -3.23
seed  404: off= -3678.24  on= -3680.06  d=   -1.82
seed  505: off= -3640.04  on= -3640.36  d=   -0.33
--------------------------------------------------------------------------------------------
OVERALL delta: mean=-4.7843 std=4.7214 95%CI=[-8.1618, -1.4069] wins=0/10

Per-regime delta (does it ADAPT after a shift?):
 regime      off_sum       on_sum      delta   wins
      1      -820.71      -819.18      +1.53    8/10
      2      -923.17      -924.36      -1.19    2/10
      3      -932.19      -934.44      -2.26    1/10
      4      -967.62      -970.49      -2.86    0/10

max_flux_violation = 1.00e-12 (must be <= 1e-12)
POST-SHIFT (regimes 2-4) delta: mean=-2.1052 95%CI=[-2.7546, -1.4558]
ADAPTS_AFTER_SHIFT=False  ALL_REGIMES_POSITIVE=False
flux_ok=True
============================================================================================

Done.
```

### 5.2 Benchmark B — `run_benchmark_015_cartpole.py` (full: 10 seeds × 200 episodes, 500-step cap)

```
========================================================================================
Benchmark B: CartPole-v1 | 10 seeds x 200 episodes (max 500 steps)
========================================================================================
seed   42: off=   97.84  on=  359.44  d= +261.60  ep_steps off/on=98/359
seed  123: off=   24.20  on=   28.88  d=   +4.68  ep_steps off/on=24/29
seed  999: off=   32.13  on=   37.97  d=   +5.84  ep_steps off/on=32/38
seed    7: off=   45.51  on=  420.18  d= +374.67  ep_steps off/on=46/420
seed 2026: off=   14.93  on=   16.96  d=   +2.03  ep_steps off/on=15/17
seed  101: off=   26.86  on=   51.70  d=  +24.85  ep_steps off/on=27/52
seed  202: off=   10.86  on=   11.72  d=   +0.87  ep_steps off/on=11/12
seed  303: off=  394.33  on=  456.43  d=  +62.09  ep_steps off/on=394/456
seed  404: off=   22.84  on=   21.35  d=   -1.49  ep_steps off/on=23/21
seed  505: off=   10.86  on=   11.16  d=   +0.30  ep_steps off/on=11/11
----------------------------------------------------------------------------------------
mean return off=68.04  on=141.58
paired delta: mean=+73.5435 std=133.0237 95%CI=[-21.6159, +168.7029] wins=9/10
mean episode length off=68.0 on=141.6 (cap=500; episodes hitting the cap are truncated)
max_flux_violation = 1.00e-12 (must be <= 1e-12)
flux_ok=True
VERDICT: improvement indicated
========================================================================================
```

### 5.3 Step scaling after fix — `measure_step_scaling.py`

```
==========================================================================
step() scaling | 5000 steps | n_modules=4 dim=32
==========================================================================
  step    step_ms  retained_deltas  total_deltas
--------------------------------------------------------------------------
     1      0.909                4             4
    50      0.685              200           200
   100      0.682              400           400
   200      0.689              800           800
   400      0.709             1600          1600
   800      0.784             3200          3200
  1200      0.999             4096          4800
  2000      0.844             4096          8000
  3000      0.792             4096         12000
  5000      0.784             4096         20000
--------------------------------------------------------------------------
retained deltas after 5000 steps: 4096 (bounded by max_history=1024)
total deltas applied: 20000 (unbounded counter, O(1) memory)

step100=0.682ms  step5000=0.784ms  ratio=1.15x
EXPECTATION: ratio should be ~O(1) (< 3x), not growing with step count.
==========================================================================
```
