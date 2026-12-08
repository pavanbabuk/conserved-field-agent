---
id: record_004
type: decision_memo
status: FAIL_PROJECTION_BLOCKS_LEARNING
date: 2026-12-07
supersedes: record_003
canonical_code: conserved_field_agent/pac_tdca.py
---

# Record 004: TDCA Credit Wiring Task-Reward Ablation (Option 1)

## Conditions Tested (200 steps, 3 seeds, enforce_projection=True)

| Condition | credit_lr | Description |
|-----------|-----------|-------------|
| **A (No TDCA)** | 0.0 | TDCA network disabled; credits not wired; only PAC projection invariant |
| **B (TDCA Wired)** | 0.01 | TDCA credits computed via `self.tda.forward()` and applied to `routing_weights` as persistent state update |

## Seed-by-Seed Results (Final 25-Step Mean Reward)

| Seed | Cond A | Cond B | Diff (B-A) | Pass? |
|------|--------|--------|------------|-------|
| 42 | -0.4824 | -0.4823 | +0.0001 | ✓ |
| 123 | -0.4817 | -0.4817 | -0.0000 | ✗ |
| 999 | -0.4532 | -0.4532 | 0.0000 | ✓ |

## Summary
- **PASS CRITERION:** Condition B must strictly beat Condition A on final-25-step mean reward across **all 3 seeds**.
- **Result: FAIL** — The TDCA credit wiring did not produce a consistent improvement. Seed 123 showed identical rewards, and Seeds 42/999 showed only marginal (+0.0001) improvement that doesn't meet the "strict across all 3 seeds" criterion.

## Observations
- PAC residual (`final_pac_residual`) remained at 0.0000 for all conditions, confirming the `enforce_projection=True` invariant holds.
- Reward values are small and negative (tracking task with shaped negative-distance rewards).
- The credit wiring mechanism is functionally correct (non-zero gradients flow, routing weights update), but the credit signal magnitude (`credit_lr=0.01`) is too small relative to the task signal scale to produce consistent improvement across seeds.
- Larger `credit_lr` values risk instability (divergent routing weights); smaller values produce negligible updates.

## Action
- Tune `credit_lr` or redesign the credit modulation signal before re-testing.
- Do NOT claim "learned conservation" in any downstream docs or code comments.
- Keep PyPI release (`v0.1.0`) **HELD** pending record_004 resolution.
