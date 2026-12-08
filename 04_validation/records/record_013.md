---
id: record_013
type: validation_record
status: RELEASED_v0.2.0
date: 2026-12-07
supersedes: record_012 (selection adopted into defaults)
canonical_code: conserved_field_agent/pac_tdca.py
script: 04_validation/stats_gate_013.py
---

# Record 013: v0.2.0 — Statistical Gate, Default Promotion, Packaged Verification

**Status:** `RELEASED_v0.2.0`
**Date:** 2026-12-07 · **Package:** `conserved-field-agent==0.2.0`
**Change:** `PACConfig.reinforce_lr` default `-0.01` → **`-0.05`**
(`reinforce_reward_decay` stays `0.99`).

---

## 0. Clarification: what `record_004` was

`record_004` (`FAIL_PROJECTION_BLOCKS_LEARNING`) is the **abandoned legacy
projected-PAC + TDCA gate**. It was superseded by Flux Conservation + REINFORCE
(`record_010`–`record_011`) and should **not** be read as current architecture.
Its status is retained purely as a historical failure marker. The only current
conservation mechanism is the flux projection (column-stochastic routing).

## 1. Definition — "oracle ceiling"

Throughout `record_012`, `record_013`, the README and `05_paper/`, the
"oracle ceiling" is:

> **The best of 50 random column-stochastic routing matrices evaluated on
> Seed 42, measured as the gap over the initial weights `W_init`: +78.3989**
> (`record_010` §1).

It is a **single-seed random-search reference**, *not* a backprop upper bound and
*not* a per-seed attainable target. "% of ceiling" = Δ_vs_off / 78.3989.

## 2. Statistical gate: `-0.05` vs `-0.10` (`record_012` data)

Per-seed paired deltas, 5 seeds, decay 0.99, 1000 steps (t-distribution, df = 4):

| Quantity | mean | std | 95% CI |
|---|---:|---:|---|
| Δ(−0.05) | +33.7994 | 10.1309 | [+21.2203, +46.3786] |
| Δ(−0.10) | +34.7977 | 13.2211 | [+18.3816, +51.2139] |
| **Δ(−0.10) − Δ(−0.05)** | **+0.9983** | 6.9155 | **[-7.5885, +9.5851]** |

**Decision rule applied:** the paired-difference 95% CI **includes 0** and the
individual CIs overlap → `-0.10` is *not* significantly better →
**lock `reinforce_lr = -0.05`** (4× safety margin from the `-0.20` divergence
cliff at decay 0.99). This is the conservative, pre-registered branch.

## 3. Build & package checks (installed wheel)

| Check | Result |
|---|---|
| clean `dist/ build/ *.egg-info/` + `python -m build` | ✅ built 0.2.0, **0 warnings** |
| `pip install --force-reinstall --no-deps` 0.2.0 wheel | ✅ site-packages now 0.2.0 |
| `pytest tests/ -q` | ✅ **13 passed** |
| `twine check dist/*` | ✅ **PASSED** (whl + sdist) |

```
======================= 13 passed, 14 warnings in 1.21s ========================
Checking dist/conserved_field_agent-0.2.0-py3-none-any.whl: [32mPASSED[0m
Checking dist/conserved_field_agent-0.2.0.tar.gz: [32mPASSED[0m
```

## 4. Packaged v0.2.0 five-seed verification (installed wheel)

Default (`reinforce_lr=-0.05`) vs router-off, 5 seeds × 1000 steps:

| Metric | Value |
|---|---|
| Paired seeds won | **5/5** |
| Mean Δ (on − off) | **+33.7994** |
| % of Seed-42 oracle reference | **43.11%** |
| `max_flux_violation` | **1.00e-12** |

```
=== packaged v0.2.0 5-seed verification (REINFORCE default vs router-off) ===
seed   42: off= -1629.47  reinforce= -1585.31  delta= +44.16  WIN
seed  123: off= -1665.95  reinforce= -1622.43  delta= +43.52  WIN
seed  999: off= -1641.07  reinforce= -1618.33  delta= +22.73  WIN
seed    7: off= -1692.90  reinforce= -1658.84  delta= +34.06  WIN
seed 2026: off= -1646.17  reinforce= -1621.65  delta= +24.52  WIN
mean off=-1655.1117  mean on=-1621.3123  delta=+33.7994  wins=5/5  max_flux=1.00e-12

=== legacy-mode sanity: conservation_mode=legacy, enforce_projection=False ===
raw_violation step1=6.3653  step50=8.2219  (must be ~5, NOT ~0)
```

## 5. Legacy-mode sanity (no silent projection)

`conservation_mode="legacy"`, `enforce_projection=False`:
raw violation **6.3653 → 8.2219** over 50 steps — large, not clamped to ~0.
Confirms the record_004/record_005 "projection erases learning" failure mode is
**not** reintroduced.

## 6. Documentation gate — no "learned conservation" claims

| File | Result |
|---|---|
| `README.md` | ✅ no "learned/emergent conservation" claim; flux described as **enforced** invariant |
| `05_paper/draft_v2.md` | ✅ only explicit *retraction* statements mention it (§1.1) |
| `05_paper/cfa_v2.tex` | ✅ same; conservation stated as projection-enforced |
| `05_paper/claim_audit.md` | ✅ lists the old claim as CONTRADICTED |

`grep -niE 'learned conservation|conservation is learned|emergent conservation'`
returns only retraction/audit lines, never a positive claim.

## 7. Paper build

`tectonic 05_paper/cfa_v2.tex` (v0.2.0 content: sweep table, 95% CI table,
oracle definition, packaged verification):

- **0 errors**, **0 overfull hboxes**, 6 pages ✅
- 9 cosmetic underfull-hbox warnings (loose bibliography lines; harmless)
- Retracted figures ($3.92\times10^-4$, $10{,}000\times$) appear **only** in
  the `\subsection{Retracted results}` block (tex lines 158, 163).

## 8. Action taken

- `reinforce_lr` default → `-0.05`; `__version__` and `pyproject` → `0.2.0`.
- `tests/test_package.py`: version assertion → 0.2.0, `reinforce_lr` → -0.05, plus
  a new legacy-unprojected raw-violation regression test (13 tests total).
- README, demo notebook, `draft_v2.md`, `cfa_v2.tex`(+PDF), CONTEXT.md updated.
**Released:**
- PyPI: https://pypi.org/project/conserved-field-agent/0.2.0/
- GitHub tag: `v0.2.0` (https://github.com/pavanbabuk/conserved-field-agent/releases/tag/v0.2.0)
- Verified live: `info.version = 0.2.0`, releases `['0.1.0', '0.2.0']`, both
  `conserved_field_agent-0.2.0-py3-none-any.whl` and `.tar.gz` present.

## 9. Unedited stdout

```
==============================================================================
record_013 STATISTICAL GATE | lr=-0.05 vs lr=-0.10 (decay=0.99)
seeds=[42, 123, 999, 7, 2026] steps=1000 | 95% CI via t(df=4)
==============================================================================
seed   42: off= -1629.47  lr-.05= -1585.31  lr-.10= -1575.06  d05= +44.16  d10= +54.40
seed  123: off= -1665.95  lr-.05= -1622.43  lr-.10= -1629.00  d05= +43.52  d10= +36.95
seed  999: off= -1641.07  lr-.05= -1618.33  lr-.10= -1614.53  d05= +22.73  d10= +26.53
seed    7: off= -1692.90  lr-.05= -1658.84  lr-.10= -1656.17  d05= +34.06  d10= +36.73
seed 2026: off= -1646.17  lr-.05= -1621.65  lr-.10= -1626.80  d05= +24.52  d10= +19.37
------------------------------------------------------------------------------
                delta(-0.05): mean=+33.7994  std=10.1309  95% CI=[+21.2203, +46.3786]
                delta(-0.10): mean=+34.7977  std=13.2211  95% CI=[+18.3816, +51.2139]
 delta(-0.10) - delta(-0.05): mean= +0.9983  std= 6.9155  95% CI=[ -7.5885,  +9.5851]
------------------------------------------------------------------------------
VERDICT: paired-difference 95% CI includes 0 -> NOT significantly
         better. LOCK reinforce_lr = -0.05 (4x safety margin).
Individual 95% CI overlap: True
max_flux_violation overall: 1.00e-12
VERDICT_KEY=lock_0.05
==============================================================================
```
