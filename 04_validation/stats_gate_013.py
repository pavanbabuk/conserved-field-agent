#!/usr/bin/env python3
"""
record_013 statistical gate: per-seed deltas for reinforce_lr = -0.05 vs -0.10
(decay=0.99), packaged PAC_TDCA_Integration, 5 seeds x 1000 steps.

Computes mean +/- std and 95% CI (t, df=4) for each delta vs router-off,
plus the paired difference delta(-0.10) - delta(-0.05) and its 95% CI.

Run: /usr/bin/python3 04_validation/stats_gate_013.py
"""

import numpy as np
import torch
import sys
from scipy import stats
sys.path.insert(0, '/Users/pavankottu/conserved_field_agent')

from conserved_field_agent.pac_tdca import PACConfig, PAC_TDCA_Integration

SEEDS = [42, 123, 999, 7, 2026]
N_STEPS = 1000


def make_target(seed, step, module_dim):
    ph = (seed * 1000 + step) % 50 / 50.0 * np.pi
    return np.array([np.cos(ph), np.sin(ph)] + [0.0] * (module_dim - 2))


def make_inputs(target, cfg, rng):
    out = []
    for mi in range(cfg.n_modules):
        if mi == 0:
            out.append(target + rng.standard_normal(cfg.module_dim) * 0.05)
        else:
            out.append(rng.standard_normal(cfg.module_dim) * 0.1)
    return out


def run(seed, routing_mode, lr=None, decay=0.99):
    kw = dict(n_modules=4, module_dim=64, conservation_mode="flux",
              routing_mode=routing_mode, reinforce_reward_decay=decay)
    if lr is not None:
        kw["reinforce_lr"] = lr
    cfg = PACConfig(**kw)
    np.random.seed(seed)
    torch.manual_seed(seed)
    ag = PAC_TDCA_Integration(cfg)
    ag.pac_bus.project_routing_weights_flux()
    rng = np.random.default_rng(seed)
    tot, worst, prev = 0.0, 0.0, None
    for step in range(N_STEPS):
        target = make_target(seed, step, cfg.module_dim)
        ag.step(make_inputs(target, cfg, rng), prev)
        r = -float(np.linalg.norm(ag.module_states[0] - target))
        prev = np.full(cfg.n_modules, r)
        worst = max(worst, ag.pac_bus.flux_violation())
        tot += r
    return tot, worst


def ci95(x):
    x = np.asarray(x, float)
    n = len(x)
    m = x.mean()
    se = x.std(ddof=1) / np.sqrt(n)
    tcrit = stats.t.ppf(0.975, df=n - 1)
    return m, x.std(ddof=1), m - tcrit * se, m + tcrit * se


def main():
    print("=" * 78)
    print("record_013 STATISTICAL GATE | lr=-0.05 vs lr=-0.10 (decay=0.99)")
    print(f"seeds={SEEDS} steps={N_STEPS} | 95% CI via t(df=4)")
    print("=" * 78)

    base, r05, r10 = {}, {}, {}
    fl = 0.0
    for s in SEEDS:
        b, fb = run(s, "none")
        a5, f5 = run(s, "reinforce", lr=-0.05)
        a1, f1 = run(s, "reinforce", lr=-0.10)
        base[s], r05[s], r10[s] = b, a5, a1
        fl = max(fl, fb, f5, f1)
        print(f"seed {s:>4}: off={b:9.2f}  lr-.05={a5:9.2f}  lr-.10={a1:9.2f}"
              f"  d05={a5-b:+7.2f}  d10={a1-b:+7.2f}")

    d05 = [r05[s] - base[s] for s in SEEDS]
    d10 = [r10[s] - base[s] for s in SEEDS]
    diff = [d10[i] - d05[i] for i in range(len(SEEDS))]

    print("-" * 78)
    for name, vals in [("delta(-0.05)", d05), ("delta(-0.10)", d10),
                       ("delta(-0.10) - delta(-0.05)", diff)]:
        m, sd, lo, hi = ci95(vals)
        print(f"{name:>28}: mean={m:+8.4f}  std={sd:7.4f}  "
              f"95% CI=[{lo:+8.4f}, {hi:+8.4f}]")

    # equivalence test: paired difference CI vs 0
    m, sd, lo, hi = ci95(diff)
    print("-" * 78)
    if lo <= 0 <= hi:
        print("VERDICT: paired-difference 95% CI includes 0 -> NOT significantly")
        print("         better. LOCK reinforce_lr = -0.05 (4x safety margin).")
        verdict = "lock_0.05"
    elif lo > 0:
        print("VERDICT: -0.10 is significantly better (paired CI strictly > 0).")
        print("         STOP AND REPORT before bumping the version.")
        verdict = "stop_report"
    else:
        print("VERDICT: -0.10 is significantly WORSE (paired CI strictly < 0).")
        print("         LOCK reinforce_lr = -0.05.")
        verdict = "lock_0.05"
    # also report overlap of the two individual CIs
    _, _, lo5, hi5 = ci95(d05)
    _, _, lo1, hi1 = ci95(d10)
    overlap = not (hi5 < lo1 or hi1 < lo5)
    print(f"Individual 95% CI overlap: {overlap}")
    print(f"max_flux_violation overall: {fl:.2e}")
    print(f"VERDICT_KEY={verdict}")
    print("=" * 78)


if __name__ == '__main__':
    main()
