# Paper Claim Audit — all drafts vs. verified validation records

**Date:** 2026-12-07 · **Release under audit:** `conserved-field-agent==0.1.0`
**Ground truth:** `04_validation/records/record_002.md` … `record_011.md`
**Drafts inspected:** `paper/cfa_paper.md`, `paper/cfa_paper_preview.md`,
`paper/cfa_paper.tex`, `paper/results.json`, `05_paper/draft_v2.md`, `05_paper/claim_audit.md`

**Note on `record_001.md` and `05_paper/outline.md`:** `record_001.md` now exists
(backfilled 2026-12-07, `status: INVALIDATED_RETRACTED`) reconstructed from
`paper/results.json` (`breakthrough_run`, `invalidated`, `ablations`,
`corrected_engineer_run`) and `.runs/manifest.json` — see that record for the
line-by-line retraction. `05_paper/outline.md` does not exist anywhere
(`find . -name 'outline*'` → no results). `paper/` drafts are the upstream sources
that `05_paper/` supersedes; there is no `05_paper/cfa_paper.md`.

---

## A. Retracted Kaggle T4 `3.92e-4` PAC residual and `10,000×` energy claims

| # | File : line | Claim | Status | Evidence |
|---|---|---|---|---|
| A1 | `paper/cfa_paper.md:19` | "…**PAC residual 3.92 × 10⁻⁴** … 50 training episodes in **22.1 seconds**, **mean reward 0.999**, **success rate 1.0**." | **RETRACTED** | `results.json.invalidated`: "Original PAC=3.92e-4 measured per-module ‖pot−act‖ residual, not global sum law"; corrected value 4.3e-15 (legacy global law) |
| A2 | `paper/cfa_paper.md:104-105` | Table rows: `PAC residual (final 10 eps) = 3.92×10⁻⁴`, `Mean reward = 0.999` | **RETRACTED** | same as A1 |
| A3 | `paper/cfa_paper.md:118` | Ablation row `Full CFA = 3.9×10⁻⁴ / 0.999 / 1.00` | **RETRACTED** | same as A1 |
| A4 | `paper/cfa_paper.md:155` | "**PAC residual 3.92 × 10⁻⁴ on GPU validates the approach.**" | **RETRACTED** | same as A1 |
| A5 | `paper/cfa_paper_preview.md:19, 86, 137` | Mirrors of A1–A4 | **RETRACTED** | same as A1 |
| A6 | `paper/cfa_paper.tex:23` (abstract) | "…PAC residual $3.92\times10^{-4}$ … mean reward $0.999$ and success rate $1.0$" | **RETRACTED** | same as A1 |
| A7 | `paper/cfa_paper.tex:106` | Table row `PAC residual (final 10 eps) & $3.92\times10^{-4}$` | **RETRACTED** | same as A1 |
| A8 | `paper/cfa_paper.tex:146` (conclusion) | "The PAC residual of $3.92\times10^{-4}$ on GPU **validates the approach**." | **RETRACTED** | same as A1 |
| A9 | `paper/results.json:corrected_energy_efficiency` | `"10000x (verified)"` | **UNVERIFIED** | No validation record measures energy. `record_011` verifies only flux `<1e-12`, 5/5 win rate, pytest/build. |
| A10 | `README.md:31,164` | "~10⁴× energy reduction vs. backprop … ✅ Verified" | **UNVERIFIED** | same as A9 |
| A11 | `paper/cfa_paper.tex:140` | "$10^4+$ oscillators" (JAX rewrite needed) | **NOT A CLAIM** | Future-work oscillator *count*, not an energy multiplier. Keep. |

**Correction applied in `draft_v2.md`:** only two conservation numbers are reported —
legacy global sum law `4.3e-15` (legacy mode only) and the **v0.1.0 flux invariant
`max_j |Σ_i W[j,i] − 1| < 1e-12`** (`record_010` §4, `record_011` §2). No energy
multiplier is claimed.

---

## B. Claims that PAC conservation (`Σpotential = Σactualization`) is *learned* by TDCA or EP

| # | File : line | Claim | Status | Evidence |
|---|---|---|---|---|
| B1 | `paper/cfa_paper.md:15` | "PAC Conservation Bus — **guarantees energy balance** (Potential ≈ Activation)" | **MISLEADING** | Guarantee, where true, comes from hard projection, not learning (`record_003` §2; `record_005` §2). |
| B2 | `paper/cfa_paper.md:106`+ | Implicit "learned/emergent conservation" framing | **CONTRADICTED** | `record_003` §2: "no weight matrix $W$ can learn this condition"; `record_002`: no credit rule reduced raw violation (A 5.17, B 5.10, C 5.58; all 0/3 converged). |
| B3 | `paper/cfa_paper.md` thesis (abstract/intro) | Conservation as emergent property of training | **CONTRADICTED** | `record_003` decision: projection is a **hard architectural invariant**; "remove all claims that PAC conservation is learned by TDCA or EP." |
| B4 | `paper/cfa_paper_preview.md` | Mirrors of B1–B3 | **CONTRADICTED** | same |
| B5 | `paper/cfa_paper.tex:23` | "a PAC conservation bus that **guarantees energy balance**" | **MISLEADING** | same as B1 |
| B6 | `paper/cfa_paper.tex:146` | "the first AI architecture with a **provable conservation law**" | **OVERCLAIM** | Only the *enforced invariant* is provable/measurable (`record_010`); "learned conservation" is falsified (`record_003`). |

**Correction applied in `draft_v2.md` §1:** `Σpotential = Σtanh(potential)` is
**mathematically unlearnable** under fresh external input — strict contraction of
`tanh` plus unbounded injection (`record_003` §2) — and per-step state projection
**erases learning** (`record_005` §2: all three conditions gave identical reward −0.5000,
final residual 0.0000, while route-weight deltas grew to ≈0.03).

---

## C. Claims that TDCA is the working / default L2 credit router

| # | File : line | Claim | Status | Evidence |
|---|---|---|---|---|
| C1 | `pyproject.toml` (pre-release) | description "…PAC conservation and **TDCA credit assignment**" | **FIXED** in v0.1.0 | reworded to "flux conservation and REINFORCE credit routing" |
| C2 | `paper/cfa_paper.md` §architecture | TDCA-net presented as the L2 credit mechanism | **CONTRADICTED** | `record_009` → `SUPERSEDED_BY_RECORD_010`; `record_010`: TDCA 2/5 vs A, **0/5** vs REINFORCE |
| C3 | `paper/cfa_paper.md` GPU section | TDCA credits assumed to be the learning path | **CONTRADICTED** | `record_010`: TDCA `credit_lr=0.01` is a **falsified baseline**; REINFORCE is default |
| C4 | `paper/cfa_paper*`, `paper/cfa_paper.tex` | No mention of the REINFORCE router | **STALE / OMISSION** | v0.1.0 default is `routing_mode="reinforce"` (`record_011` §0, §5.1) |
| C5 | `paper/cfa_paper.tex` §architecture | TDCA-net as the credit path | **CONTRADICTED** | same as C2/C3 |
| C6 | `05_paper/draft_v2.md` | Reports TDCA as **falsified baseline**, REINFORCE as default | **CORRECT** | consistent with `record_010` §4–5, `record_011` §0 |

**Correction applied in `draft_v2.md` §2, §3.3:** TDCA documented as a falsified baseline
(2/5 vs no-routing, 0/5 vs REINFORCE); Baseline-Subtracted REINFORCE Credit Routing is the
verified default (`record_010`, `record_011`).

---

## D. `05_paper/draft_v2.md` — quantitative claims re-verified against records

Every number in `draft_v2.md` was checked line-by-line against its cited record:

| Claim in `draft_v2.md` | Value | Record source | Match |
|---|---|---|---|
| Baseline step-50 raw violation | 5.17 ± 0.22 | `record_002` line 11 | ✅ |
| TDCA step-50 raw violation | 5.10 ± 0.31 | `record_002` line 12 | ✅ |
| Direct-EP step-50 raw violation | 5.58 ± 0.81 | `record_002` line 13 | ✅ |
| All conditions converged | 0/3 | `record_002` lines 11–13 | ✅ |
| Identical rewards under state projection | −0.5000, residual 0.0000 | `record_005` lines 28–30 | ✅ |
| Route-weight delta `‖rw_B−rw_A‖` | ≈0.03 @ step 50 | `record_005` line 17 | ✅ |
| Oracle gap `W_best − W_init` | +78.3989 | `record_010` line 22 | ✅ |
| Sign check `+lr / −lr / NoTDCA` | −322.4276 / −320.2655 / −321.2731 | `record_010` lines 38–40 | ✅ |
| Ablation A / B / C cum_reward | −1647.7709±20.8727 / −1650.1611±17.9898 / −1640.5836±17.5233 | `record_010` lines 80–82 | ✅ |
| Paired wins B>A / C>A / B>C | 2/5 / 4/5 / 0/5 | `record_010` lines 88–90 | ✅ |
| Max flux violation (ablation) | 1e-12 | `record_010` line 94 | ✅ |
| Packaged win rate / mean Δ / flux | 5/5 / +7.05 / 1.00e-12 | `record_011` lines 98–100 | ✅ |
| `tanh` contraction unlearnability | `|tanh x| < |x|`, unbounded injection | `record_003` lines 30–32 | ✅ |

**No unverified number appears in `draft_v2.md`; nothing is extrapolated to GPU/hardware.**

---

## E. Summary

| Category | Count | Action |
|---|---|---|
| Retracted `3.92e-4` / `0.999` / `1.0` claims | 8 (A1–A8, mirrored) | Remove; replace with flux invariant |
| Unverified `10⁴×` energy claims | 2 (A9–A10) | Remove / mark unverified |
| "Conservation is learned" claims | 6 (B1–B6) | Rewrite as enforced invariant |
| TDCA-as-default claims | 5 (C1–C5) | Rewrite; TDCA → falsified baseline |
| `draft_v2.md` numbers verified | 13/13 | ✅ all match cited records |

**Conclusion:** `paper/cfa_paper.md`, `paper/cfa_paper_preview.md`, and
`paper/cfa_paper.tex` **must not be cited or released**. `05_paper/draft_v2.md` is the
release-aligned manuscript, grounded strictly in `record_002`–`record_011`.
