# Record 011 — Package Promotion: REINFORCE Router as Default + Release Verification

**Status:** `RELEASED_v0.1.0`
**Date:** 2026-12-07
**Canonical code:** `conserved_field_agent/pac_tdca.py`
**Supersedes:** record_009 (status `SUPERSEDED_BY_RECORD_010`), record_010

**PyPI:** https://pypi.org/project/conserved-field-agent/0.1.0/
**GitHub tag:** `v0.1.0`

---

## 0. Changes promoted

### `PACConfig` (new defaults)
| Field | Before | After |
|---|---|---|
| `conservation_mode` | `"legacy"` | **`"flux"`** |
| `routing_mode` | *(absent)* | **`"reinforce"`** |
| `reinforce_lr` | *(absent)* | **`-0.01`** (verified winning sign) |
| `reinforce_reward_decay` | *(absent)* | **`0.99`** |
| `credit_lr` | `0.01` | `0.01` (legacy TDCA only) |

### `PAC_TDCA_Integration.step()`
- **`routing_mode="reinforce"` (default):** baseline-subtracted REINFORCE in logit
  space, axis `[dst, src, dim]`, softmax over `dst` (axis 0):
  ```
  credit   = reward − reward_ema            (EMA, decay 0.99)
  logits[0, j, d] += lr * credit * |module_states[0][d]|   (lr = −0.01)
  project_routing_weights_flux()            → flux_violation() < 1e-12
  ```
- **`routing_mode="tdca"` (legacy):** original TDCA-network credit path,
  unchanged, retained for ablation/reproducibility.
- Conservation is enforced by `project_routing_weights_flux()` regardless of
  router — it is **not** learned by TDCA.

### `record_009.md`
Header status changed `FAIL_AXIS_FIX_PARTIAL` → **`SUPERSEDED_BY_RECORD_010`**.

### `README.md`
- Removed all claims that TDCA is the default router or that TDCA learns conservation.
- Documents **Internal Flux Conservation** (column-stochastic invariant, < 1e-12)
  and **REINFORCE Credit Routing** as the default.
- Legacy TDCA explicitly marked non-default / ablation-only.

### `tests/test_package.py`
Rewritten to assert the new defaults and legacy compatibility (see §1).

---

## 1. Pytest (all tests must pass)

```
tests/test_package.py::test_import PASSED                                [  8%]
tests/test_package.py::test_pac_config PASSED                            [ 16%]
tests/test_package.py::test_pac_integration_step PASSED                  [ 25%]
tests/test_package.py::test_flux_conservation_invariant PASSED           [ 33%]
tests/test_package.py::test_reinforce_router_updates_on_reward PASSED    [ 41%]
tests/test_package.py::test_reinforce_router_inactive_without_reward PASSED [ 50%]
tests/test_package.py::test_legacy_modes_initialize[tdca-flux] PASSED    [ 58%]
tests/test_package.py::test_legacy_modes_initialize[reinforce-legacy] PASSED [ 66%]
tests/test_package.py::test_legacy_modes_initialize[tdca-legacy] PASSED  [ 75%]
tests/test_package.py::test_cfa_config PASSED                            [ 83%]
tests/test_package.py::test_full_cfa_agent PASSED                        [ 91%]
tests/test_package.py::test_kuramoto_config PASSED                       [100%]
======================= 12 passed, 14 warnings in 1.66s ========================
```

**Result: 12 passed, 0 failed.** New/updated assertions:
- `conservation_mode == "flux"`, `routing_mode == "reinforce"`, `reinforce_lr == -0.01`
- `flux_violation() < 1e-12` sustained over 50 learning steps; column sums == 1
- `routing_logits` **and** `routing_weights` both change on non-constant reward
- router inactive (no logit change) when reward is `None`
- legacy `tdca`/`legacy` combinations initialize and step cleanly

---

## 2. Packaged 5-seed verification (packaged `PAC_TDCA_Integration`)

`04_validation/verify_packaged_router.py` — calls the **packaged** class with
`conservation_mode="flux"`, comparing `routing_mode="reinforce"` (default)
against `routing_mode="none"` (router off), 1,000 steps, 5 seeds.

```
==============================================================================
record_011 PACKAGED ROUTER VERIFICATION (5 seeds, 1000 steps)
Packaged PAC_TDCA_Integration | conservation_mode='flux'
==============================================================================
Seed   42: baseline=  -1629.5  reinforce=  -1618.3  delta=  +11.2  WIN  flux<=1e-12
Seed  123: baseline=  -1666.0  reinforce=  -1656.8  delta=   +9.2  WIN  flux<=1e-12
Seed  999: baseline=  -1641.1  reinforce=  -1637.9  delta=   +3.1  WIN  flux<=1e-12
Seed    7: baseline=  -1692.9  reinforce=  -1685.8  delta=   +7.1  WIN  flux<=1e-12
Seed 2026: baseline=  -1646.2  reinforce=  -1641.5  delta=   +4.7  WIN  flux<=1e-12
------------------------------------------------------------------------------
Mean baseline (router off) : -1655.11
Mean packaged reinforce    : -1648.06
Delta                      : +7.05
Win rate                   : 5/5 paired seeds
Max flux violation         : 1.00e-12
==============================================================================
VERDICT: PASS (need >=4/5 wins and max_flux<1e-12)
```

**Result:** 5/5 paired seeds improved by the packaged REINFORCE router
(mean Δ = **+7.05**), `max_flux_violation = 1.00e-12`. This reproduces and exceeds
record_010's 4/5 win rate.

---

## 3. Build check

```
Successfully built conserved_field_agent-0.1.0.tar.gz and conserved_field_agent-0.1.0-py3-none-any.whl
dist/conserved_field_agent-0.1.0-py3-none-any.whl   32,119 bytes
dist/conserved_field_agent-0.1.0.tar.gz             34,115 bytes
```

`python -m build` succeeded; wheel + sdist generated in `dist/`.

---

## 4. Release gate

| Gate | Requirement | Result |
|---|---|---|
| Pytest | all pass | ✅ 12/12 |
| 5-seed win rate (packaged) | ≥ 4/5 | ✅ 5/5 |
| Flux conservation | < 1e-12 | ✅ 1.00e-12 |
| Build | wheel + sdist | ✅ both built |
| README accuracy | no TDCA-default claims | ✅ updated |
| record_009 closed | superseded header | ✅ |

**Status: RELEASED_v0.1.0.** Published 2026-12-07 — https://pypi.org/project/conserved-field-agent/0.1.0/

---

## 5. Final Pre-Release Hygiene Pass (approved for v0.1.0)

### 5.1 `pyproject.toml` license + metadata
- `license = {text = "MIT"}` → SPDX expression **`license = "MIT"`**
- Removed deprecated `License :: OSI Approved :: MIT License` classifier.
- Added `license-files = ["LICENSE"]` and created the missing `LICENSE` (MIT) file.
- **Also fixed a pre-existing build-blocking TOML error**: `optional-dependencies = {`
  was a bare multi-line inline-table opener; converted to the `[project.optional-dependencies]`
  table. (This is why earlier builds emitted confusing warnings.)
- Description updated to drop the "TDCA credit assignment" claim.

### 5.2 `demo/cfa_demo.ipynb` synced
The notebook was **invalid JSON** (unescaped newlines) with legacy/incorrect API calls
(`total_pac_residual`, `agent.tdca_net`, `use_tdca=`/`tdca_type=` kwargs, malformed
`%pip installed`). Rewritten as valid nbformat-4 JSON and verified to execute
end-to-end against the repo package:
- Documents Internal Flux Conservation + REINFORCE Credit Routing (matches README).
- Ablation: `routing_mode="reinforce"` vs `"none"` (delta +2.68 on the demo task).
- Legacy `tdca` router shown as ablation-only.
- Confirms `max flux violation = 1.00e-12` and `column sums == 1`.

### 5.3 Rebuild · reinstall · checks
| Step | Result |
|---|---|
| `rm -rf dist build *.egg-info` then `python -m build` | ✅ sdist + wheel built, **0 warnings** |
| wheel now bundles `conserved_field_agent-0.1.0.dist-info/licenses/LICENSE` | ✅ |
| `pip install --force-reinstall --no-deps dist/…whl` | ✅ site-packages copy updated |
| site-packages import from `/tmp` | ✅ `flux` / `reinforce` / `-0.01` |
| `pytest tests/ -q` | ✅ **12 passed** |
| `twine check dist/*` | ✅ **PASSED** (whl + sdist) |

```
Checking dist/conserved_field_agent-0.1.0-py3-none-any.whl: PASSED
Checking dist/conserved_field_agent-0.1.0.tar.gz: PASSED
======================= 12 passed, 14 warnings in 1.26s ========================
```

### 5.4 Release state
- Status: **`RELEASED_v0.1.0`**
- Published to PyPI: https://pypi.org/project/conserved-field-agent/0.1.0/
- Annotated tag **`v0.1.0`** pushed to GitHub.
- Commands originally run by the maintainer:

```bash
git push origin main
git push --tags
twine upload dist/conserved_field_agent-0.1.0-py3-none-any.whl dist/conserved_field_agent-0.1.0.tar.gz
```