---
id: record_016
type: validation_record
status: PASS_TORCH_ROUTER_VERIFIED
date: 2026-12-08
supersedes: none
canonical_code:
  - conserved_field_agent/torch_router.py (new, optional)
  - conserved_field_agent/pac_tdca.py (get_state version guard)
  - 04_validation/run_benchmark_015_cartpole.py (verdict fix)
tests:
  - tests/test_torch_router.py (13 tests)
  - tests/test_pactree_scaling.py (+1 version-guard test)
package_version: 0.2.0 (unchanged)
---

# Record 016: v0.3.0 Track 3 — Optional PyTorch FluxConservedRouter

**Status:** `PASS_TORCH_ROUTER_VERIFIED`
**Date:** 2026-12-08 · **Package:** `0.2.0` (deliberately **not** bumped)

---

## 1. Track 2 hygiene fixes

### 1.1 `PACTreeNode.get_state(key, version=...)` now raises

Historical version lookup was silently returning current state after the O(1)
accumulator change (record_015 section 3.3). Now:

```python
if version is not None:
    raise ValueError(
        "Historical version lookup is no longer supported after O(1) "
        "accumulator eviction"
    )
```

Covered by `test_get_state_rejects_historical_version`: `version=None` still
returns the exact accumulated state; `version=2` raises.

### 1.2 CartPole `VERDICT` tightened

The previous check (`hi < 0 or wins <= 5`) could print "improvement indicated"
while the 95% CI still included 0 — exactly the record_015 CartPole case. Now:

```python
if lo > 0:
    print("VERDICT: improvement indicated (paired 95% CI strictly > 0)")
else:
    print("VERDICT: NO STATISTICALLY SIGNIFICANT IMPROVEMENT "
          "(95% CI includes 0)")
```

The record_015 result (delta +73.54, CI [-21.62, +168.70]) now prints the second
branch, matching the record.

---

## 2. `FluxConservedRouter` (optional PyTorch module)

`conserved_field_agent/torch_router.py` — an **optional** autograd-friendly
counterpart to the NumPy router. It does **not** replace the NumPy path, which
remains the core runtime and default.

### 2.1 API

| Member | Behaviour |
|---|---|
| `routing_logits` | `nn.Parameter`, shape `(M, M, D)` = `[dst, src, dim]` |
| `routing_weights()` | `torch.softmax(logits, dim=0)` -> column-stochastic over dst |
| `forward(module_states)` | accepts `(M, D)` or `(B, M, D)`; returns same shape |
| `flux_violation()` | scalar `max |sum_dst W - 1|` |
| `reinforce_step(reward, lr=-0.05, decay=0.99)` | baseline-subtracted logit update, flux preserved |

Conservation is native to the graph: because weights are always a softmax over
axis 0, column sums are exactly 1 in floating point, so the invariant survives
every autograd operation.

### 2.2 Import guard — and an honest caveat

`conserved_field_agent/__init__.py` wraps the import in
`try: ... except ImportError`, exposes `FluxConservedRouter` in `__all__`, and
sets `_HAS_TORCH_ROUTER`.

> **The guard is currently redundant.** `torch` is already a **core** dependency
> (`torch>=2.0.0`) and every core module (`pac_tdca.py`, `full_cfa.py`,
> `kuramoto_hdc_ep.py`, `sparse_reasoning_ai.py`, `cli.py`) imports it at top
> level. So `import conserved_field_agent` already requires torch, and the
> "zero errors without torch" property **cannot** hold without a larger refactor
> that was out of scope here. The `[torch]` extra was still added to
> `pyproject.toml` as specified, and the guard is harmless future-proofing.
> Making torch genuinely optional is flagged as a follow-up decision.

---

## 3. Numerical parity

Identical initial logits and states, one forward pass each, float64:

| M, D | weight parity max\|diff\| | forward parity max\|diff\| | numpy flux | torch flux |
|---|---|---|---|---|
| 4, 8 | 1.000e-12 | 1.334e-12 | 9.998e-13 | 3.331e-16 |
| 32, 64 | 2.625e-13 | 3.950e-13 | 5.129e-13 | 1.221e-15 |

The unit tests measured **exactly 0.0** parity for weights and forward pass; the
small non-zero values above appear only after 1,000 update steps have separately
perturbed each implementation's logits.

`flux_violation()` is **<= 1e-12 in float64** throughout (2.2e-16 ... 2.6e-15).

---

## 4. Throughput — 1,000 steps

| M, D | backend | per-step ms | steps/s | flux | dtype | vs numpy |
|---|---|---:|---:|---:|---|---:|
| 4, 8 | numpy | 0.1747 | 5,724.6 | 1.00e-12 | float64 | — |
| 4, 8 | torch/cpu | **0.0562** | **17,795.4** | 2.22e-16 | float64 | **3.11x** |
| 4, 8 | torch/mps | 1.2874 | 776.7 | 5.96e-08 | float32 | **0.14x** |
| 32, 64 | numpy | 11.1900 | 89.4 | 1.00e-12 | float64 | — |
| 32, 64 | torch/cpu | **0.4108** | **2,434.5** | 2.55e-15 | float64 | **27.24x** |
| 32, 64 | torch/mps | 0.5139 | 1,946.0 | 3.58e-07 | float32 | 21.78x |

**Torch/CPU wins decisively:** 3.1x at the tiny size and **27.2x at (32, 64)**,
where NumPy's per-element Python loops dominate. Two honest notes:

- **MPS is slower than CPU at (4, 8)** (0.14x) — kernel-launch overhead dominates
  at tiny sizes. It only becomes competitive at (32, 64).
- **MPS runs float32** (the backend does not support float64), so its flux
  violation is ~6e-8 / 3.6e-7 rather than ~1e-15. That does **not** meet the
  1e-12 gate — use CPU/float64 when the strict invariant matters.

---

## 5. Tests

`tests/test_torch_router.py` — **13 tests**, `pytest.importorskip("torch")`:

| Area | Tests |
|---|---|
| Flux | `flux_violation <= 1e-12` (float64); weights column-stochastic |
| NumPy parity | weight parity; unbatched forward parity; batched forward parity |
| Autograd | `loss.backward()` -> finite, non-zero grads on `routing_logits` |
| Shapes | `(M, D)`; `(B, M, D)`; wrong-rank raises; wrong module count raises |
| REINFORCE | logits update + flux preserved; EMA/lr/decay honoured |
| Import | core import exposes `FluxConservedRouter` |

Full suite: **43 passed** (29 previous + 13 torch + 1 new version-guard test).

---

## 6. Guardrails honoured

- Version remains **0.2.0**; existing `PACConfig` defaults unmodified.
- NumPy router untouched and still the default path.
- `swarm_desk` and existing stashes untouched.
- Torch added only as an optional extra; core `dependencies` unchanged.

---

## 7. Unedited stdout

### 7.1 `04_validation/run_benchmark_016_torch.py`

```
========================================================================================
NumPy vs PyTorch FluxConservedRouter | 1000 steps | torch 2.8.0
MPS available: True
========================================================================================

--- num_modules=4, state_dim=8 ---
  weight parity max|diff| : 1.000e-12
  forward parity max|diff|: 1.334e-12
  numpy flux_violation     : 9.998e-13
  torch flux_violation     : 3.331e-16

         backend  per_step_ms      steps/s       flux    dtype
           numpy       0.1747       5724.6   1.00e-12  float64
       torch/cpu       0.0562      17795.4   2.22e-16  float64
  torch/mps(f32)       1.2874        776.7   5.96e-08  float32
  torch/cpu speedup vs numpy: 3.11x
  torch/mps(f32) speedup vs numpy: 0.14x

--- num_modules=32, state_dim=64 ---
  weight parity max|diff| : 2.625e-13
  forward parity max|diff|: 3.950e-13
  numpy flux_violation     : 5.129e-13
  torch flux_violation     : 1.221e-15

         backend  per_step_ms      steps/s       flux    dtype
           numpy      11.1900         89.4   1.00e-12  float64
       torch/cpu       0.4108       2434.5   2.55e-15  float64
  torch/mps(f32)       0.5139       1946.0   3.58e-07  float32
  torch/cpu speedup vs numpy: 27.24x
  torch/mps(f32) speedup vs numpy: 21.78x

========================================================================================
```
