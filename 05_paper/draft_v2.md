# Draft v2 — Conservation as an Enforced Invariant, and a Verified Credit Router

**Status:** release-aligned manuscript for `conserved-field-agent==0.1.0` · supersedes
`paper/cfa_paper.md`, `paper/cfa_paper_preview.md`, `paper/cfa_paper.tex`
**Grounded in:** `04_validation/records/record_002.md` … `record_011.md` (v0.1.0, `RELEASED_v0.1.0`)
**Claim audit:** `05_paper/claim_audit.md` (line-by-line; all 13 numbers below re-verified)
**Rule:** every quantitative claim below cites a specific `record_XXX.md`. Numbers appear only
where a record contains them; nothing is extrapolated.

---

## Abstract

We report what survived falsification in the Conserved-Field Agent (CFA) programme.
Two claims central to earlier drafts did not survive: that PAC conservation
($\sum_i \text{potential}_i = \sum_i \text{actualization}_i$) is *learned* by a credit
signal, and that TDCA is the working L2 router. Both are contradicted by our own
records. What does survive, and is verified as of v0.1.0, is narrower and more useful:

1. A **conservation law that is structurally enforced rather than learned** — column-stochastic
   routing flux, `max_j |Σ_i W[j,i] − 1| < 1e-12`, maintained every step while a router learns
   on top of it (`record_010`, `record_011`).
2. A **baseline-subtracted REINFORCE router** that captures part of the routing leverage
   available in the task, beating no-routing on 4/5 paired seeds in the 5-seed ablation
   (`record_010`) and 5/5 in the packaged verification (`record_011`).

The architecture is released as `pip install conserved-field-agent==0.1.0`.

---

## 1. Falsification / Negative Results

### 1.1 The equilibrium conservation law `Σpotential = Σtanh(potential)` is unlearnable

The L2 dynamics under test were

$$\text{potential}_i(t) = \text{input}_i(t) + \sum_j W_{j,i}\,\text{actualization}_j(t-1), \qquad
\text{actualization}_i(t) = \tanh(\text{potential}_i(t)).$$

`raw_violation()` demands $\sum_i \text{potential}_i(t) = \sum_i \tanh(\text{potential}_i(t))$.

Two facts make this impossible under fresh external input at each step (`record_003` §2):

1. **Strict contraction.** $|\tanh(x)| < |x|$ for all $x \ne 0$; equality only at the trivial
   zero state.
2. **Unbounded external injection.** Even if $W$ cancels `input_i(t)`, an uncorrelated
   `input_i(t+1)` arrives next step, so stationary convergence is impossible without an
   explicit projection.

Empirically, with projection disabled, no credit rule reduced the raw violation
(3 seeds, 50 steps; `record_002`): Baseline step-50 = **5.17 ± 0.22**,
TDCA = **5.10 ± 0.31**, Direct EP = **5.58 ± 0.81** — all "converged 0/3".
TDCA failed the strict criterion (improved on 2/3 seeds, degraded on 1/3), and Direct EP
was 7.9% worse than Baseline (`record_002`).

> **Consequence:** further learning-rate sweeps or credit-routing tweaks cannot repair this
> equation as written (`record_003` §2). The "learned conservation" thesis is withdrawn.

### 1.2 Per-step state projection erases learning

A second failure mode appears when the equilibrium law is instead *enforced* by
projection each step. The projection
(`self.actualization += violation / n_modules`) clamps the state to the manifold at
machine precision (~1e-16) *before* reward is computed. In a 3-way ablation
(`record_005` §2, 50 steps × 3 seeds), No-TDCA, TDCA (`credit_lr=0.01`) and
Reward-Modulated (`credit_lr=0.1`) all gave **identical rewards −0.5000** with
final PAC residual **0.0000**: credit-driven weight changes are real
(`‖rw_B − rw_A‖` grows to ≈0.03 by step 50, `record_005` §1) but are erased before
they can affect reward.

> **Consequence:** conservation must be a property enforced on the *routing*, not on the
> post-nonlinearity state. This motivated the reformulation in §2.

### 1.3 Retracted results

The Kaggle T4 "PAC residual 3.92e-4" figure reported in earlier drafts is retracted:
it measured a per-module ‖potential − actualization‖ residual, not the documented global
sum law (`paper/results.json` → `pac_residual_note`; `.runs/manifest.json`). The
"10,000× energy efficiency" figure has **no** supporting validation record and is likewise
withdrawn. (See `05_paper/claim_audit.md` for the full line-by-line audit.)

---

## 2. Verified L2 Architecture (v0.1.0)

### 2.1 Internal Flux Conservation

Instead of constraining the nonlinearity, the conserved quantity is **routing flux**.
Routing weights $W[i,j,d]$ (`[dst, src, dim]`) are **column-stochastic** over destinations:

$$\max_j \bigl|\textstyle\sum_i W[i,j,d] - 1\bigr| < 10^{-12} \quad \forall d.$$

They are produced by a column-softmax over destination axis 0 of **persistent logits**
`routing_logits[dst, src, dim]`, followed by exact renormalization. The violation
`flux_violation()` holds at **1.00e-12** on every seed and every condition across the
5-seed ablation (`record_010` §4) and the packaged verification (`record_011` §2).

Because the invariant lives on $W$ (not on `actualization`), the state itself is free to
change — unlike the equilibrium projection of §1.2.

### 2.2 Baseline-Subtracted REINFORCE Credit Routing

The default router (`routing_mode="reinforce"`) updates the **logits** in
`[dst, src, dim]` space with an exponential-moving-average baseline:

$$\text{credit} = r_t - \bar r_t, \qquad
\text{logits}[0,j,d] \mathrel{+}= \eta\,\text{credit}\,\lvert s_0[d]\rvert, \qquad \eta = -0.01,$$

where $\bar r_t$ is an EMA (decay 0.99) of the task reward and $s_0$ the first module's
state. The sign $\eta = -0.01$ was selected empirically: on Seed 42, 200 steps,
`+lr` gave cum −322.4276 vs `−lr` −320.2655 against No-TDCA −321.2731, so `−lr`
is the improving sign (`record_010` §2). Every logit update is followed by
`project_routing_weights_flux()`, so the flux invariant of §2.1 holds unconditionally.

Ablation evidence that this router is the *working* one (`record_010` §5):
the routing weights carry large task leverage — an oracle sweep of 50 random
column-stochastic matrices found a best-vs-initial reward gap of **+78.3989**
(`record_010` §1) — and REINFORCE captures a measurable part of it while TDCA does not.

---

## 3. Verified Empirical Table

### 3.1 5-seed, 1,000-step ablation (`record_010` §4)

Seeds 42, 123, 999, 7, 2026; `conservation_mode="flux"`.

| Condition | cum_reward (mean ± std) | final_25_mean |
|---|---|---|
| A: No TDCA | −1647.7709 ± 20.8727 | −1.5857 |
| B: TDCA Wired (`credit_lr=0.01`) | −1650.1611 ± 17.9898 | −1.5901 |
| C: REINFORCE (`lr=−0.01`) | **−1640.5836 ± 17.5233** | **−1.5795** |

Paired win counts (strictly out of 5, `record_010` §4):

| Comparison | Wins |
|---|---|
| B > A (TDCA beats no-TDCA) | 2/5 |
| C > A (REINFORCE beats no-TDCA) | **4/5** |
| B > C (TDCA beats REINFORCE) | 0/5 |

`max_flux_violation = 1e-12` for all conditions (`record_010` §4).

### 3.2 Packaged verification (`record_011` §2)

Packaged `PAC_TDCA_Integration`, `routing_mode="reinforce"` vs `routing_mode="none"`,
5 seeds × 1,000 steps:

| Metric | Value |
|---|---|
| Paired seeds won by REINFORCE | **5/5** |
| Mean Δ (reinforce − baseline) | **+7.05** |
| `max_flux_violation` | **1.00e-12** |

### 3.3 TDCA as a falsified baseline

TDCA (`routing_mode="tdca"`, `credit_lr=0.01`) is retained for reproducibility but is
**not** the default. It wins only **2/5** against no-routing and **0/5** against REINFORCE
(`record_010` §4), and its credit signal is not reward-aligned — it is computed from the
network forward pass rather than from task reward (`record_010` §5). Its record status is
`SUPERSEDED_BY_RECORD_010` (`record_009`).

> We do **not** report any fixed constant `C` for how many configs TDCA would need to be
> "retuned"; only the measured 2/5 and 0/5 counts above are claimed.

---

## 4. Reproducibility

```bash
pip install conserved-field-agent==0.1.0
```

- Default configuration is `conservation_mode="flux"`, `routing_mode="reinforce"`,
  `reinforce_lr=-0.01` (`record_011` §0, §5.1).
- End-to-end demonstration: `demo/cfa_demo.ipynb` — verifies the flux invariant
  (`max flux violation = 1.00e-12`, column sums = 1), shows REINFORCE on vs. off
  (Δ = +2.68 on the demo task), and runs the legacy TDCA router as an ablation
  (`record_011` §5.2).
- Package validation: `pytest tests/` → 12/12 passed; `twine check dist/*` → PASSED
  (`record_011` §5.3).
- Release: PyPI https://pypi.org/project/conserved-field-agent/0.1.0/ · tag `v0.1.0`
  (`record_011`).

---

## 5. What This Draft Does *Not* Claim

- No GPU or hardware speedup is claimed; no energy-efficiency multiplier is claimed.
- No conservation law is claimed to be *learned*; it is *enforced* (`record_003`, `record_005`).
- The +78.3989 oracle gap (`record_010` §1) is an upper bound on *available* leverage in one
  task, not a performance result; the realised router gain is the +7.05 mean Δ of §3.2.
- All numbers are from CPU runs at the stated seeds and step counts; they do not extrapolate
  to other benchmarks.

---

## 6. References to validation records

| Claim area | Record |
|---|---|
| Unlearnable equilibrium law; projection artifact | `record_002`, `record_003` |
| Per-step state projection erases learning | `record_005` |
| Flux invariant + oracle leverage + 5-seed ablation | `record_010` |
| TDCA superseded | `record_009` |
| Packaged verification, release | `record_011` |
| Retraction of `3.92e-4` / `10⁴×` | `paper/results.json`, `.runs/manifest.json`, `05_paper/claim_audit.md` |
