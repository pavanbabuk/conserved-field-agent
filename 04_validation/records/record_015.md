---
id: record_015
type: validation_record
status: MIXED_REGIME_FAIL_CARTPOLE_INCONCLUSIVE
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

**Status:** `MIXED_REGIME_FAIL_CARTPOLE_INCONCLUSIVE`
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

## 2. Benchmark B — CartPole-v1: **INCONCLUSIVE (positive direction, not significant)**

`gymnasium` 1.1.1 installed in the dev environment only (**not** added to core
`dependencies`). 4D observation broadcast into 4 modules (signal in module 0,
other modules attenuated ×0.1); action = threshold on module 0's state mean;
env reward fed back through `agent.step(..., rewards=...)`.

**Reduced run (5 seeds × 60 episodes, 120-step cap)** — a full 10-seed × 200-episode
run exceeded a practical CPU budget locally (see §3); the full sweep is packaged
as `04_validation/kaggle_track2_benchmarks.ipynb`.

| Seed | off return | on return | Δ | mean ep steps off/on |
|---|---:|---:|---:|---|
| 42 | 66.72 | 102.20 | +35.48 | 67 / 102 |
| 123 | 26.23 | 32.55 | +6.32 | 26 / 33 |
| 999 | 30.50 | 38.22 | +7.72 | 30 / 38 |
| 7 | 47.28 | 102.28 | +55.00 | 47 / 102 |
| 2026 | 13.42 | 16.28 | +2.87 | 13 / 16 |

| Metric | Value |
|---|---|
| Paired Δ mean ± std | **+21.4767 ± 22.8336** |
| 95% CI (t, df=4) | **[−6.8750, +49.8283]** |
| Paired wins | **5/5** |
| `max_flux_violation` | 1.00e-12 |

Every seed improves and episode length roughly doubles, but the 95% CI
**includes 0** on 5 seeds. Direction is positive and consistent (5/5) yet not
statistically established. Reported as inconclusive, **not** as a success.

Caveats specific to this benchmark:
- There is no policy head; the action is a **fixed threshold readout**. The
  router can only influence the action through routing weights shaping
  `module_states[0]`, so this measures routing leverage, **not** policy learning.
- Episodes that reach the 120-step cap are truncated, which compresses returns.

---

## 3. Incidental finding — `step()` cost grows without bound (PACTree deltas)

While attempting the full CartPole sweep, per-step cost was found to grow with
the accumulated `PACTreeNode` delta count:

| step | step cost | pactree deltas |
|---:|---:|---:|
| 1 | 0.796 ms | 4 |
| 50 | 0.732 ms | 200 |
| 100 | 0.806 ms | 400 |
| 200 | 0.955 ms | 800 |
| 400 | 1.433 ms | 1,600 |
| 800 | 2.183 ms | 3,200 |
| 1200 | 2.813 ms | 4,800 |

Cost grows superlinearly (~3.5× from step 1 to 1200) because `PACTree` retains
every delta indefinitely and `get_state` replay lengthens each step. This is a
**scalability defect**, not a benchmark artifact, and it is the direct cause of
the long CartPole wall-clock (episodes lengthen as the agent balances, so cost
per episode grows both within and across episodes). Fixing it (bounded delta
window / snapshot compaction) is a candidate v0.3.0 tracking item; it was **not**
changed here, per the "don't modify defaults" guardrail.

---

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

### 5.2 Benchmark B — `run_benchmark_015_cartpole.py` (reduced: 5 seeds × 60 eps, 120-step cap)

```
seed   42: off=  66.72 on= 102.20 d= +35.48 steps 67/102
seed  123: off=  26.23 on=  32.55 d=  +6.32 steps 26/33
seed  999: off=  30.50 on=  38.22 d=  +7.72 steps 30/38
seed    7: off=  47.28 on= 102.28 d= +55.00 steps 47/102
seed 2026: off=  13.42 on=  16.28 d=  +2.87 steps 13/16

paired delta mean=+21.4767 std=22.8336 95%CI=[-6.8750,+49.8283] wins=5/5
max_flux=1.00e-12  elapsed=147s
```
