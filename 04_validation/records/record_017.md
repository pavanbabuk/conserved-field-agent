---
id: record_017
type: validation_record
status: PACKAGING_FIX_VERIFIED_v0.3.0_RELEASED
date: 2026-12-08
supersedes: none
canonical_code: conserved_field_agent/full_cfa.py
package_version: 0.3.0
---

# Record 017: v0.3.0 release verification found a broken installed wheel (fixed)

**Status:** `PACKAGING_FIX_VERIFIED_v0.3.0_RELEASED`
**Date:** 2026-12-08 · **Package:** `0.3.0`

---

## 1. What the release gate caught

Running the test suite **against the installed 0.3.0 wheel** (executed from
`/tmp`, so imports resolve to site-packages rather than the repo) produced:

```
1 failed, 42 passed
FAILED tests/test_package.py::test_full_cfa_agent
```

```
full_cfa.py:87: in __init__
    from simulation.kuramoto_hdc_ep import HDCEncoder
E   ModuleNotFoundError: No module named 'simulation'
```

### Why it matters

`conserved_field_agent/full_cfa.py:87` imported `HDCEncoder` from the
top-level `simulation/` directory, which is **not shipped in the wheel**. The
import only resolved when the process CWD was the repository root, so:

- `pytest` run from the repo passed (repo root on `sys.path`).
- The **installed package was broken**: `ConservedFieldAgent(...)` raised
  `ModuleNotFoundError` for any end user, in any directory.

This is exactly the class of bug a source-tree test run cannot catch, and it
would have shipped to PyPI unnoticed if the gate had only run `pytest` in-repo.

## 2. Fix

```diff
-        from simulation.kuramoto_hdc_ep import HDCEncoder
+        from .kuramoto_hdc_ep import HDCEncoder  # package-relative: works in the installed wheel
```

The package already ships `conserved_field_agent/kuramoto_hdc_ep.py`. Verified
that `class HDCEncoder` onward is **byte-identical** between
`simulation/kuramoto_hdc_ep.py` and `conserved_field_agent/kuramoto_hdc_ep.py`,
so the switch is behaviour-preserving:

```
$ diff <(sed -n '/class HDCEncoder/,$p' conserved_field_agent/kuramoto_hdc_ep.py) \
       <(sed -n '/class HDCEncoder/,$p' simulation/kuramoto_hdc_ep.py)
IDENTICAL from HDCEncoder onward
```

## 3. Re-verification against the installed wheel

| Check | Result |
|---|---|
| clean rebuild | ✅ 0 warnings |
| `twine check dist/*` | ✅ PASSED (whl + sdist) |
| force-reinstall 0.3.0 wheel | ✅ |
| `pytest tests/ -q` **from `/tmp`** (site-packages) | ✅ **43 passed** |
| `ConservedFieldAgent(...)` from `/tmp` | ✅ constructs |

```
======================= 43 passed, 14 warnings in 13.76s =======================
ConservedFieldAgent OK: ConservedFieldAgent
```

## 4. Lesson applied to the release process

The release gate now requires the suite to pass **against the installed wheel
from a neutral working directory**, not just from the repo root. A repo-root
`pytest` run is necessary but not sufficient: it can pass while the packaged
distribution is broken.

## 5. Shipped

v0.3.0 was published via GitHub Actions Trusted Publishing (OIDC), run
`48127673251`: build job and publish job both **success**. Verified live:

```
latest: 0.3.0
releases: ['0.1.0', '0.2.0', '0.3.0']
0.3.0 files: ['conserved_field_agent-0.3.0-py3-none-any.whl',
              'conserved_field_agent-0.3.0.tar.gz']
```

https://pypi.org/project/conserved-field-agent/0.3.0/
