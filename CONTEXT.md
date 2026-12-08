# CONTEXT.md — Conserved-Field Agent (CFA) · ICM Catalog

**Project:** conserved-field-agent · **Version:** v0.3.0 (released) · **Updated:** 2026-12-07
**Repo:** https://github.com/pavanbabuk/conserved-field-agent

This is the index of record (ICM = **I**ndex of **C**anonical **M**aterials) for the
CFA milestone. It tells you, in one place, what is released, which validation records
are authoritative, and which manuscript to cite.

---

## 1. Release status — LIVE

| Artifact | Location | Status |
|---|---|---|
| PyPI package (current) | `conserved-field-agent==0.3.0` · https://pypi.org/project/conserved-field-agent/0.3.0/ | ✅ **RELEASED** |
| PyPI previous | `conserved-field-agent==0.2.0` · https://pypi.org/project/conserved-field-agent/0.2.0/ | ✅ live |
| PyPI previous | `conserved-field-agent==0.1.0` · https://pypi.org/project/conserved-field-agent/0.1.0/ | ✅ live |
| GitHub tag (current) | `v0.3.0` · https://github.com/pavanbabuk/conserved-field-agent/releases/tag/v0.3.0 | ✅ **RELEASED** |
| GitHub tag (previous) | `v0.2.0` · https://github.com/pavanbabuk/conserved-field-agent/releases/tag/v0.2.0 | ✅ live |
| GitHub tag (previous) | `v0.1.0` · https://github.com/pavanbabuk/conserved-field-agent/releases/tag/v0.1.0 | ✅ live |
| Install | `pip install conserved-field-agent==0.3.0` | ✅ |

**Verified defaults (v0.3.0):** `conservation_mode="flux"`, `routing_mode="reinforce"`,
`reinforce_lr=-0.05`, `reinforce_reward_decay=0.99` (v0.1.0 shipped `-0.01`).
New in v0.3.0: `PACConfig(seed=...)`, `agent.save()`/`load()`, O(1) PACTree,
optional `FluxConservedRouter`.

**Release gate evidence** (`04_validation/records/record_011.md`): pytest 12/12,
packaged 5-seed verification 5/5 wins (mean Δ +7.05), `max_flux_violation` 1.00e-12,
`python -m build` + `twine check dist/*` PASSED.

---

## 2. Validation record library (record_001 – record_011)

Full, unbroken audit trail in `04_validation/records/`. Each record is the canonical
source for its claim; nothing in the manuscript is asserted without a citation to one.

| Record | Title / subject | Status |
|---|---|---|
| `record_001.md` | Kaggle T4 "breakthrough" (PAC 3.92e-4, reward 0.999, success 1.0) — backfilled from `paper/results.json` + `.runs/manifest.json`; raw violation diverged to 632 | `INVALIDATED_RETRACTED` |
| `record_002.md` | Bounded credit-routing tests; no rule reduces raw violation (A 5.17, B 5.10, C 5.58) | `INCONCLUSIVE` |
| `record_003.md` | `Σpotential = Σtanh(potential)` is mathematically unlearnable under fresh external input | `SUPERSEDED_ADOPTED_OPTION_2_FLUX` |
| `record_004.md` | TDCA task-reward ablation under force-projection | `FAIL_PROJECTION_BLOCKS_LEARNING` |
| `record_005.md` | Per-step state projection erases learning (all conditions → −0.5000, residual 0.0000) | `COMPLETE` (negative result) |
| `record_006.md` | TDCA task-reward ablation without projection | `PASS_UNPROJECTED_TDCA` |
| `record_007.md` | Early flux ablation | `PASS_UNPROJECTED` |
| `record_008.md` | 200-step flux ablation (`credit_lr=0.01`) | `FAIL_REWARD_NOISE_FLOOR` |
| `record_009.md` | 1000-step 3-way ablation (axis-fix partial) | `SUPERSEDED_BY_RECORD_010` |
| `record_010.md` | Oracle leverage +78.3989; 5-seed ablation; REINFORCE 4/5 vs no-routing, 0/5 vs TDCA | `PASS_LEVERAGE_EXISTS / FLUX_CONSERVATION_WORKS_TDCA_REPLACE` |
| `record_011.md` | Packaged promotion, pytest/build/twine, release | `RELEASED_v0.1.0` |
| `record_012.md` | Oracle-gap hyperparameter sweep; `-0.05` and `-0.10` both ~43-44% of ceiling | `HYPERPARAMETER_SWEEP_BEST_LR_0.1_DECAY_0.99` |
| `record_013.md` | 95% CI gate (locked `-0.05`), v0.2.0 promotion + packaged verification (5/5, +33.80, 43.11%) | `RELEASED_v0.2.0` |
| `record_014.md` | v0.3.0 Track 1: deterministic per-instance seeding + bit-exact `save`/`load` checkpointing; 5/5 seeds resume with 0.0 state/logit diff, flux 1e-12 | `PASS_CHECKPOINTING_VERIFIED` |
| `record_015.md` | v0.3.0 Track 2: regime-shift FAIL (helps R1 +18.5, hurts R2-4 −44..−60, 0/10 wins; decay 0.90 mitigates to −4.78, still 0/10) + CartPole 9/10 wins, Δ +73.5, CI [−21.6,+168.7] includes 0 (KEEP as documented limitation) + PACTree O(T)→O(1) fix (step ratio 1.15×, deltas capped at 4096) | `MIXED_REGIME_FAIL_CARTPOLE_PASS_UNSCALED_CI` |
| `record_016.md` | v0.3.0 Track 3: optional PyTorch `FluxConservedRouter` (`[torch]` extra) — exact NumPy parity (0.0 in tests, <=1.3e-12 after 1000 updates), flux <=1e-12 float64, autograd-verified; torch/cpu 3.1x @ (4,8) and **27.2x** @ (32,64) vs NumPy; MPS float32 only (~1e-7 flux, slower at small size). Plus hygiene: `get_state(version)` now raises, CartPole VERDICT requires CI>0 | `PASS_TORCH_ROUTER_VERIFIED` |
| `record_017.md` | v0.3.0 release gate: installed wheel was **broken** (`full_cfa.py` imported `HDCEncoder` from unshipped top-level `simulation/`); fixed to package-relative import; 43/43 now pass against the installed wheel from a neutral CWD | `PACKAGING_FIX_VERIFIED_v0.3.0_RELEASED` |

> Note: `record_001.md` was reconstructed on 2026-12-07 from the machine-readable
> sources (`paper/results.json` → `breakthrough_run`, `invalidated`,
> `ablations`, `corrected_engineer_run`; `.runs/manifest.json` → `runs[]`) so that
> the audit trail `record_001`–`record_011` is unbroken. It documents a retraction,
> not a positive result.

---

## 3. Manuscript

| File | Role |
|---|---|
| `05_paper/draft_v2.md` | **Current manuscript (markdown)** — release-aligned, grounded strictly in `record_002`–`record_011`. Supersedes `paper/`. |
| `05_paper/cfa_v2.tex` | **Current manuscript (LaTeX, arXiv-ready)** — compiled copy `cfa_v2.pdf`. Typeset tables for `record_002`, `record_005`, `record_010`, `record_011`; BibTeX-ready references. Tectonic build: **0 errors**. |
| `05_paper/claim_audit.md` | Line-by-line audit of all earlier drafts against the records; lists every retracted/unverified/misleading claim and the correction applied. |
| `paper/cfa_paper.md`, `paper/cfa_paper_preview.md`, `paper/cfa_paper.tex` | **Legacy archive — do not cite.** Contains retracted `3.92e-4` / `10,000×` / TDCA-default claims. Preserved as historical reference only. |

**Build the PDF:**
```bash
cd 05_paper && tectonic cfa_v2.tex     # or: pdflatex cfa_v2.tex && pdflatex cfa_v2.tex
```

---

## 4. What is verified vs. retracted (one line each)

- ✅ **Verified:** column-stochastic routing flux `max_j |Σ_i W[j,i] − 1| < 1e-12`
  maintained every step (`record_010`, `record_011`).
- ✅ **Verified:** baseline-subtracted REINFORCE router (v0.2.0 `η = −0.05`) beats
  no-routing 5/5 packaged with Δ **+33.80** (43.11% of the Seed-42 oracle
  reference) (`record_010`, `record_011`, `record_012`, `record_013`).
- ℹ️ **Oracle reference:** +78.40 = best of 50 random routing matrices on Seed 42
  over `W_init` — a single-seed random-search reference, not a backprop bound.
- ❌ **Retracted:** Kaggle T4 PAC `3.92e-4` / reward `0.999` / success `1.0` — wrong
  metric; raw violation was 632.12 (`record_001`).
- ❌ **Unverified:** `10,000×` energy efficiency — no measuring record (`record_001`,
  `claim_audit.md`).
- ❌ **Falsified:** "conservation is learned by TDCA/EP" (`record_003`, `record_005`).
- ❌ **Falsified:** TDCA as the default/working L2 router — 2/5 vs no-routing,
  0/5 vs REINFORCE (`record_009`, `record_010`).

---

## 5. Repository map

```
conserved_field_agent/        # package source (pac_tdca.py is canonical L2)
tests/test_package.py         # 12 tests; covers flux invariant + REINFORCE defaults
demo/cfa_demo.ipynb           # end-to-end demo (flux invariant + router ablation)
04_validation/
  records/record_001-011.md   # canonical validation record library
  run_ablation_009.py         # 3-way ablation (superseded by record_010 findings)
  verify_packaged_router.py   # packaged 5-seed verification (record_011)
  check_task_learnability.py  # oracle leverage check (record_010 §1)
05_paper/                     # current manuscript + audit (see §3)
paper/                        # LEGACY archive — do not cite
```

---

## 6. Release steps (maintainer)

```bash
git push origin main          # if not yet pushed
git push --tags               # push v0.1.0 tag if not yet pushed
twine upload dist/*           # only if re-releasing a new version
```

For future patches: bump `version` in `pyproject.toml`, rebuild (`python -m build`),
`twine check dist/*`, reinstall, pytest, tag, publish.
