---
id: record_005
type: diagnostic_memo
status: COMPLETE
date: 2026-12-07
supersedes: record_004
canonical_code: conserved_field_agent/pac_tdca.py
---

# Record 005: TDCA Credit Wiring Diagnostic — Why Rewards Are Invariant to Learning

## 1. Sanity-Check Norms (50 steps, Seed 42, `enforce_projection=True`)

| Metric | Step 1 | Step 25 | Step 50 | Trend |
|--------|--------|---------|---------|-------|
| **Mean `||credits||`** | 0.586 | 0.585 | 0.588 | Stable ~0.58 — credits generated but magnitude fixed |
| **`||rw_B - rw_A||`** (L2 weight delta) | 0.001 | 0.015 | 0.029 | **Very slow growth** — weights move only ~0.03 in L2 norm |
| **Final PAC residual** | 0.000000 | — | — | **Invariant held** — projection clamps to machine precision |

**Perturbation test:** Adding N(0,1) noise to `routing_weights` *does* change the raw state dynamics, confirming the task IS sensitive to weight changes. However, the `enforce_projection=True` step immediately re-clamps the state to the conservation manifold, erasing the reward difference.

---

## 2. 3-Way Ablation (50 steps × 3 seeds, `enforce_projection=True`)

| Condition | credit_lr | Mean Reward | Final PAC Residual |
|-----------|-----------|-------------|-------------------|
| **A (No TDCA)** | 0.0 | -0.5000 | 0.0000 |
| **B (TDCA Wired)** | 0.01 | -0.5000 | 0.0000 |
| **C (Reward-Modulated)** | 0.1 | -0.5000 | 0.0000 |

**Result:** All three conditions produce **identical rewards and PAC residuals** across all 3 seeds (`42`, `123`, `999`).

**Interpretation:** The `enforce_projection=True` projection step (`self.actualization += violation / self.n_modules`) clamps the system to the conservation manifold at machine precision each integration step. This projection erases any credit-driven weight changes before they can affect the task reward, making reward signals invariant to the `credit_lr` setting.

**Root cause chain:**
1. TDCA credits are generated (`||credits|| ≈ 0.58`) and applied to `routing_weights`
2. Weight perturbation observed: `||rw_B - rw_A||` grows to only ~0.03 after 50 steps at `lr=0.01`
3. `enforce_conservation()` runs **after** each step, projecting `actualization` to `Σpotential = Σactualization` at `7.7e-16` precision
4. The projected state is used for reward computation (`−||actualization − target||`)
5. Since projection resets the state each step, weight changes from TDCA have **no persistent effect** on rewards

---

## 3. Failure Mode Diagnosis

**The projection invariant blocks learning.** With `enforce_projection=True`:
- Rewards are computed from projected `actualization` → fixed point → zero variance across conditions
- TDCA credit updates to `routing_weights` are real but ephemeral (erased by next step's projection)
- Even `credit_lr=0.1` (10× the original) produces no consistent reward improvement

**Two possible routes forward:**

### Route 1: Temporarily Disable Projection for Learning Test (`enforce_projection=False`)
- Remove the hard projection constraint to allow weight changes to persist
- Re-run 3-way ablation (A: No TDCA, B: TDCA Wired, C: Reward-Modulated)
- If differences appear → the task is learnable; the projection was the bottleneck

### Route 2: Redesign Task So Reward Is Computed Before Projection
- Capture `module_states` / reward signal **before** `enforce_conservation()` runs
- Use the pre-projection state for reward shaping, keep projection for invariant monitoring only

---

## 4. Action Required

- [ ] **Route 1:** Run `run_ablation_006.py` with `enforce_projection=False` across 3 seeds, 200 steps, conditions A/B/C
- [ ] **OR Route 2:** Modify `pac_tdca.py` `step()` to expose pre-projection states for reward computation
- [ ] Log results as `04_validation/records/record_006.md`
- [ ] Keep PyPI release (`v0.1.0`) **HELD** until learning-demonstrating ablation passes
- [ ] Do NOT modify `tests/test_package.py`
