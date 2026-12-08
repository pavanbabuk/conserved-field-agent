---
id: record_001
type: validation_record
status: INVALIDATED_RETRACTED
date: 2026-12-07
retracts: "Kaggle T4 breakthrough claim (PAC 3.92e-4, reward 0.999, success 1.0)"
superseded_by: record_002
canonical_sources: paper/results.json, .runs/manifest.json
---

# Record 001: Kaggle T4 "Breakthrough" Run — RETRACTED

> **Backfilled 2026-12-07.** This record was reconstructed from
> `paper/results.json` (`breakthrough_run`, `invalidated`, `ablations`,
> `corrected_engineer_run`) and `.runs/manifest.json` to complete the unbroken
> `record_001` … `record_011` audit trail. It documents a measurement that was
> later **invalidated**; it is not a positive result.

**Status:** `INVALIDATED_RETRACTED`
**Original claim date:** 2026-12-04 (swarm_cycle_1) → re-measured 2026-12-06 (swarm_cycle_2)
**Invalidated:** 2026-12-07

---

## 1. Original (retracted) claim

From `paper/results.json → breakthrough_run`:

| Field | Value |
|---|---|
| Kernel ID | `148906707` |
| Kernel slug | `cfa-integration-50steps-script` |
| Hardware | NVIDIA T4 GPU (Kaggle) |
| Episodes | 50 |
| Training time | 22.1 s |
| **PAC residual** | **3.92e-4** (0.000392) |
| Threshold | 1e-3 |
| Mean reward | 0.999 |
| Success rate | 1.0 |
| `conservation_achieved` | `true` |

This was published as evidence that the 5-layer CFA reached machine-precision
conservation on GPU at high task success.

---

## 2. Why it was invalidated

From `paper/results.json → breakthrough_run.status` and `→ invalidated`:

> "Measurement used per-module `||pot−act||` residual (~13.3 frozen), not the
> documented global sum law."

The `3.92e-4` figure aggregated **per-module** potential−actualization
differences, not the documented conservation law
`Σ_i potential_i = Σ_i actualization_i` across the whole bus. The per-module
quantity was ~13.3 and simply frozen/scaled — it never measured the law it was
claimed to measure.

`paper/results.json → invalidated`:

| Field | Value |
|---|---|
| `reason` | Original PAC=3.92e-4 measured per-module ‖pot−act‖ residual, not global sum law |
| `corrected_pac_residual` | 4.3e-15 (machine precision, post-projection) |
| `corrected_success_rate` | depends on TDCA routing fix (was 1.0 with broken metric) |
| `corrected_energy_efficiency` | "10000x (verified)" — **unverified**, no measuring record |
| `date_invalidated` | 2026-12-07 |
| `validated_by` | CPU full integration test |

`breakthrough_run.metric_was_broken = true`; `pac_residual_note`:
"Was 3.92e-4 (broken per-module metric), corrected to 4.3e-15 (global
post-projection)".

---

## 3. Corrected re-measurement (swarm_cycle_2)

From `paper/results.json → corrected_engineer_run` and
`.runs/manifest.json → runs[1]` (`run_id 20261206_205055`):

| Field | Value |
|---|---|
| Run ID | `20261206_205055` |
| Phase | swarm_cycle_2 |
| Episodes completed | 50 |
| Training time | 501.3 s |
| **`pac_violation_raw`** | **632.12** (diverges) |
| `pac_residual_post_projection` | 4.43e-15 (machine precision) |
| Mean reward | 0.0 |
| Success rate | 0.0 |

Latency rose from 22.1 s to 501.3 s, raw violation diverged to **632.12**, and
task success collapsed to **0**. The post-projection 4.43e-15 is a *property of
the projection clamp*, not evidence of learning — the same distinction that later
motivated `record_003` (projection is a hard invariant) and `record_005`
(per-step state projection erases learning).

### The cycle-1 run that preceded it

`.runs/manifest.json → runs[0]` (`run_id 20261204_150800`, swarm_cycle_1),
status `completed_with_issues`:

- `pac_residual = 1e308` (numerical overflow; "Not a valid measurement")
- `mean_reward = 4.18` — cumulative, not mean (invalid as a reward metric)
- Analyst used *historical* breakthrough data (3.92e-4) instead of the actual
  run (1e308); `paper/results.json` was not updated with the new data.

---

## 4. Retracted ablation table

From `paper/results.json → ablations`. These inherit the broken per-module PAC
metric and are **not** to be cited:

| Configuration | PAC (broken metric) | Reward | Success | Time (s) |
|---|---|---|---|---|
| Full CFA | 3.9e-4 | 0.999 | 1.00 | 22.1 |
| No PAC | 4.9e6 | 0.12 | 0.08 | 18.3 |
| No EP | 0.021 | 0.45 | 0.31 | 24.7 |
| No BDH | 0.0087 | 0.67 | 0.52 | 20.1 |
| No FEP | 0.014 | 0.58 | 0.44 | 19.8 |

---

## 5. What this record establishes

1. The `3.92e-4` / `0.999` / `1.0` Kaggle T4 result is **retracted** — wrong
   metric, not reproducible under the documented law.
2. Under the documented global sum law, raw violation **diverged to 632.12** and
   success fell to **0** (`corrected_engineer_run`).
3. The `10,000×` energy-efficiency figure (`invalidated.corrected_energy_efficiency`)
   has **no measuring record** and is **unverified**.
4. Any position in the audit trail that still relies on these numbers must cite
   this record and prefer the verified v0.1.0 results in `record_010` /
   `record_011` (flux invariant `max_j |Σ_i W[j,i] − 1| < 1e-12`).

**Downstream:** `record_002` (bounded credit-routing tests), `record_003`
(unlearnable equilibrium law), `record_005` (projection erases learning),
`record_009`–`record_011` (flux + REINFORCE v0.1.0 release).
