---
id: record_003
type: decision_memo
status: SUPERSEDED_ADOPTED_OPTION_2_FLUX
date: 2026-12-07
supersedes: record_002
canonical_code: conserved_field_agent/pac_tdca.py
blocker: L2 PAC Conservation Law (Mathematical Impossibility)
resolution: Option 2 adopted — flux conservation on routing (no state projection)
---

# Record 003: L2 PAC Conservation — Root Cause & Architectural Decision

## 1. Summary of Findings (Records 001–002 & Direct EP Sweep)
- **Projection artifact confirmed:** Machine-precision PAC residuals (`7.7e-16`) were produced exclusively by the hard projection step (`self.actualization += violation / self.n_modules`) in `enforce_conservation()`.
- **Unprojected ablation (`record_002`):** With `enforce_projection=False`, Baseline (`5.17 ± 0.22`), TDCA (`5.10 ± 0.31`), and Direct EP (`5.58 ± 0.81`) all failed to reduce `raw_violation()`.
- **Direct EP sweep (`run_direct_ep_sweep.py`, Seed 42):** Even with fixed RNG seeding (`Step 1 = 4.74` across all rows) and persistent updates routed to `routing_weights`, every row ended worse than Step 1 (`5.61`–`5.82` at `LR ≤ 1e-3`) and diverged at `LR ≥ 1e-2` (`57.7`–`658`, reproducing the Kaggle T4 `632` divergence).

---

## 2. Root Cause: Mathematical Impossibility
The current L2 state dynamics are:

$$\text{potential}_i(t) = \text{input}_i(t) + \sum_j W_{j,i} \cdot \text{actualization}_j(t-1)$$
$$\text{actualization}_i(t) = \tanh(\text{potential}_i(t))$$

`raw_violation()` requires the system to satisfy:

$$\sum_i \text{potential}_i(t) = \sum_i \tanh(\text{potential}_i(t))$$

Under fresh external `input_i(t)` at each step, **no weight matrix $W$ can learn this condition**:
1. **Strict contraction of $\tanh$:** $|\tanh(x)| < |x|$ for all $x \neq 0$; equality holds only at the trivial zero state $x = 0$.
2. **Unbounded external injection:** Even if $W$ cancels `input_i(t)` at step $t$, an uncorrelated `input_i(t+1)` arrives at step $t+1$, making stationary convergence impossible without an explicit projection step.

**Conclusion:** Further learning-rate sweeps or credit-routing tweaks (TDCA, Direct EP, or attention routing) cannot fix this equation as written.

---

## 3. Decision Options

### Option 1: Projection as a Hard Architectural Invariant (Fastest Path)
- **Mechanism:** Retain `enforce_projection=True` as a structural manifold constraint (analogous to LayerNorm or Softmax), rather than a learned objective.
- **Claims update:** Remove all claims that PAC conservation is *learned* by TDCA or EP; document it accurately as an enforced invariant.
- **Next validation (`record_004.md`):** Pivot ablations to test whether TDCA credits actually improve **task reward** on a non-random environment (and wire `credits` back into state/weight updates, since `step()` currently computes `credits` without applying them).
- **Tradeoff:** Unblocks benchmarking and paper drafting immediately, but drops the "emergent/learned conservation" novelty claim.

### Option 2: Redefine Conservation Around Internal Routing Flux (Learnable Path)
- **Mechanism:** Separate external input injection from internal conservation so a non-trivial learnable solution exists. Two candidate formulations:
  1. **Column-stochastic routing:** Conserve internal flux across modules ($\sum_i W_{j,i} = 1$) rather than equating pre- and post-nonlinearity sums.
  2. **Closed-system energy balance:** Include an explicit external work/source term in the conservation law ($\Delta E_{\text{internal}} = E_{\text{input}} - E_{\text{dissipation}}$) instead of forcing $\sum \text{potential} = \sum \tanh(\text{potential})$.
- **Next validation (`record_004.md`):** Implement the revised conservation residual in `pac_tdca.py` and re-run the unprojected 3-way ablation (`Baseline` vs. `TDCA` vs. `Direct EP`).
- **Tradeoff:** Preserves the "learned conservation" research thesis, but requires redesigning L2 math before any downstream benchmarks or releases.

---

## 4. Action Required
- [x] **Option 1 selected** — Projection as hard architectural invariant.
- [x] Remove remaining stale duplicates (`workspace/simulation/pac_tdca.py`, `build/lib/conserved_field_agent/pac_tdca.py`).
- [ ] Keep PyPI release (`v0.1.0`) **HELD** until `record_004.md` passes.