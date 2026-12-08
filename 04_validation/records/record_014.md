---
id: record_014
type: validation_record
status: PASS_CHECKPOINTING_VERIFIED
date: 2026-12-08
supersedes: none
canonical_code: conserved_field_agent/pac_tdca.py
script: 04_validation/run_checkpoint_verify_014.py
tests: tests/test_checkpointing.py
package_version: 0.2.0 (unchanged — v0.3.0 withheld until Tracks 2 & 3)
---

# Record 014: v0.3.0 Track 1 — Deterministic Seeding + Bit-Exact Checkpointing

**Status:** `PASS_CHECKPOINTING_VERIFIED`
**Date:** 2026-12-08 · **Package version:** `0.2.0` (deliberately **not** bumped)

---

## 1. What was implemented

### 1.1 Deterministic per-instance RNG

- `PACConfig.seed: Optional[int] = None` — new field.
- `PACConservationBus` now owns `self._rng = np.random.default_rng(config.seed)`
  and draws the initial routing weights from it via `standard_normal`, replacing
  the global `np.random.randn` call.
- `PAC_TDCA_Integration` owns `self._torch_gen` (a seeded `torch.Generator`) used
  for the torch `randn` calls in the **legacy TDCA path** (`next_gs`/`next_mo`),
  which previously used the global torch RNG.
- `seed=None` preserves prior behaviour (OS entropy); **global numpy/torch RNGs
  are never seeded or consumed** by construction or stepping.

### 1.2 Checkpointing (`save` / `load`)

`agent.save(path) -> Path` and `PAC_TDCA_Integration.load(path)` use **stdlib
`json` + NumPy `.npz` only** (zero new dependencies).

Serialized state:
| Item | Representation |
|---|---|
| `PACConfig` (all fields) | JSON string in `__meta__` |
| `module_states`, `global_state` | arrays |
| `routing_logits` (persistent logit space) | array |
| `routing_weights`, `potential`, `actualization` | arrays (legacy/projection state) |
| REINFORCE state (`reward_ema`, `step_count`) | JSON scalars |
| `np` RNG `bit_generator.state` | JSON (embedded object) |
| torch generator state | JSON list (`get_state().tolist()`) |
| legacy TDCA params (if present) | `tdca_param_N` arrays |

`format_version = "1"`. Loading raises `ValueError` for: missing file, missing
`__meta__` key, unsupported `format_version`, invalid config, and corrupt RNG
state.

---

## 2. Test suite

`pytest tests/ -q` → **23 passed** (13 pre-existing + **10 new** in
`tests/test_checkpointing.py`).

New tests (all passing):
| Test | Asserts |
|---|---|
| `test_same_seed_identical_trajectory` | seed=42 twice → `max diff == 0.0` over 200 steps; logits equal; flux ≤ 1e-12 |
| `test_different_seed_diverges` | seed 42 vs 43 → `max diff > 1e-6` |
| `test_seeding_does_not_touch_global_rng` | global legacy RNG stream unchanged by construct+step |
| `test_bit_exact_resume` | 500→save→load→500 equals continuous 1000; state/logit diff ≤ 1e-15; flux ≤ 1e-12; rewards identical; `step_count == 1000` |
| `test_config_roundtrip` | loaded `asdict(cfg)` equals original |
| `test_save_returns_path_with_npz_suffix` | suffix normalization |
| `test_load_missing_file_raises` | `ValueError` "not found" |
| `test_load_missing_meta_raises` | `ValueError` "__meta__" |
| `test_load_bad_format_version_raises` | `ValueError` "format_version" |
| `test_load_corrupt_config_raises` | `ValueError` "invalid config" |

### Two test bugs found and fixed during development

1. **Invalid global-RNG baseline.** The first version compared the global stream
   against `np.random.default_rng(12345).standard_normal(5)`. `default_rng`
   (PCG64) and the legacy `RandomState` (MT19937) produce *different* values for
   the same seed, so the assertion failed for correct code. Fixed to capture the
   legacy stream directly. The implementation was never at fault — verified by
   probing each class individually.
2. **Mismatched input streams in the resume test.** The continuous run and the
   resumed run drew the second-half inputs from different generators, so the
   divergence was the test's, not the checkpoint's. Fixed by sharing one
   `Generator` across the save/load boundary.

---

## 3. Five-seed resume verification (standalone script)

Continuous 1,000 steps vs 500 → `save` → `load` → 500, identical continued
input stream, seeds `42, 123, 999, 7, 2026`, `n_modules=4`, `module_dim=64`:

| seed | max_state_diff | max_logit_diff | flux A | flux B | reward equal | steps | ok |
|---|---:|---:|---:|---:|---|---|---|
| 42   | 0.000e+00 | 0.000e+00 | 1.00e-12 | 1.00e-12 | True | 1000/1000 | ✅ |
| 123  | 0.000e+00 | 0.000e+00 | 1.00e-12 | 1.00e-12 | True | 1000/1000 | ✅ |
| 999  | 0.000e+00 | 0.000e+00 | 1.00e-12 | 1.00e-12 | True | 1000/1000 | ✅ |
| 7    | 0.000e+00 | 0.000e+00 | 1.00e-12 | 1.00e-12 | True | 1000/1000 | ✅ |
| 2026 | 0.000e+00 | 0.000e+00 | 1.00e-12 | 1.00e-12 | True | 1000/1000 | ✅ |

- `max_state_diff = 0.000e+00` and `max_logit_diff = 0.000e+00` on all seeds
  (bit-exact, not merely within tolerance).
- `max_flux_violation = 1.00e-12` on both the continuous and resumed agents.
- Determinism cross-check: seed=42 twice → `0.000e+00`; seed 42 vs 43 →
  `1.376e+00` (correctly divergent).

**Cross-process check:** a checkpoint written in one Python process and loaded
in another reproduced `|module_states|₁ = 79.09764559986752` exactly, with
`step_count = 30` preserved — confirming the format is process-independent and
not relying on in-memory state.

---

## 4. Guardrails honoured

- **No version bump:** `pyproject.toml` and `__version__` remain `0.2.0`.
  v0.3.0 will be cut after Tracks 2 & 3.
- **No new dependencies:** `json` + `numpy` + existing `torch` only.
- `swarm_desk` and existing git stashes untouched.

---

## 5. Unedited stdout

```
========================================================================================
record_014 CHECKPOINT RESUME VERIFICATION (5 seeds, 1000 steps)
continuous 1000  vs  500 -> save -> load -> 500 | n_modules=4 dim=64
========================================================================================
  seed   state_diff   logit_diff    flux_A    flux_B  reward_eq       steps   ok
----------------------------------------------------------------------------------------
    42    0.000e+00    0.000e+00  1.00e-12  1.00e-12       True  1000/1000     Y
   123    0.000e+00    0.000e+00  1.00e-12  1.00e-12       True  1000/1000     Y
   999    0.000e+00    0.000e+00  1.00e-12  1.00e-12       True  1000/1000     Y
     7    0.000e+00    0.000e+00  1.00e-12  1.00e-12       True  1000/1000     Y
  2026    0.000e+00    0.000e+00  1.00e-12  1.00e-12       True  1000/1000     Y
----------------------------------------------------------------------------------------
checkpoints written under a temp dir (auto-removed): 5
ALL_SEEDS_PASS=True
========================================================================================

Determinism: seed=42 twice, 200 steps, independent input streams
  same-seed max_state_diff = 0.000e+00 (must be 0.0)
  seed42-vs-43 max_state_diff = 1.376e+00 (must be > 1e-6)
========================================================================================
```
