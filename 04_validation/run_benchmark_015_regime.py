#!/usr/bin/env python3
"""
record_015 Benchmark A: non-stationary regime-shift routing task.

2,000-step streaming task. The target module/vector flips abruptly every 500
steps (4 regimes). Paired routing_mode="reinforce" vs routing_mode="none",
10 seeds. Reports overall delta, per-regime delta (does the router ADAPT after
a shift, or stay stuck in Regime 1's logits?), and flux violation.

Zero new dependencies.

Run: /usr/bin/python3 04_validation/run_benchmark_015_regime.py
"""

import numpy as np
import torch
import sys
sys.path.insert(0, '/Users/pavankottu/conserved_field_agent')

from conserved_field_agent.pac_tdca import PACConfig, PAC_TDCA_Integration

SEEDS = [42, 123, 999, 7, 2026, 101, 202, 303, 404, 505]
N_STEPS = 2000
REGIME_LEN = 500
N_REGIMES = 4
NMOD, DIM = 4, 64


def target_for(step, dim):
    """Abrupt regime shifts: the signal module AND the target vector change."""
    regime = min(step // REGIME_LEN, N_REGIMES - 1)
    signal_module = regime % NMOD          # which module carries the signal
    # Orthogonal-ish target per regime so regimes are genuinely distinct
    t = np.zeros(dim)
    t[regime % dim] = 1.0
    t[(regime + 7) % dim] = 0.5
    return regime, signal_module, t


def make_inputs(target, signal_module, cfg, rng):
    out = []
    for mi in range(cfg.n_modules):
        if mi == signal_module:
            out.append(target + rng.standard_normal(cfg.module_dim) * 0.05)
        else:
            out.append(rng.standard_normal(cfg.module_dim) * 0.1)
    return out


def run(seed, routing_mode, decay=0.99):
    cfg = PACConfig(n_modules=NMOD, module_dim=DIM, conservation_mode="flux",
                    routing_mode=routing_mode, seed=seed,
                    reinforce_lr=-0.05, reinforce_reward_decay=decay)
    np.random.seed(seed)   # kept for any legacy torch/global paths; agent uses cfg.seed
    torch.manual_seed(seed)
    agent = PAC_TDCA_Integration(cfg)
    agent.pac_bus.project_routing_weights_flux()

    rng = np.random.default_rng(10_000 + seed)
    rewards = []
    per_regime = [[] for _ in range(N_REGIMES)]
    worst_flux = 0.0
    prev_reward = None

    for step in range(N_STEPS):
        regime, signal_module, target = target_for(step, cfg.module_dim)
        inputs = make_inputs(target, signal_module, cfg, rng)
        agent.step(inputs, prev_reward)
        r = -float(np.linalg.norm(agent.module_states[0] - target))
        prev_reward = np.full(cfg.n_modules, r)
        worst_flux = max(worst_flux, agent.pac_bus.flux_violation())
        rewards.append(r)
        per_regime[regime].append(r)

    return {
        "cum": float(np.sum(rewards)),
        "per_regime": [float(np.sum(x)) for x in per_regime],
        "flux": worst_flux,
    }


def ci95(x):
    from scipy import stats
    x = np.asarray(x, float)
    m = x.mean()
    se = x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0
    t = stats.t.ppf(0.975, df=len(x) - 1)
    return m, x.std(ddof=1), m - t * se, m + t * se


def evaluate(decay):
    print("=" * 92)
    print(f"Benchmark A: non-stationary regime shift | decay={decay} | "
          f"{len(SEEDS)} seeds x {N_STEPS} steps ({N_REGIMES} regimes x {REGIME_LEN})")
    print("=" * 92)

    off, on = {}, {}
    flux = 0.0
    for s in SEEDS:
        off[s] = run(s, "none", decay)
        on[s] = run(s, "reinforce", decay)
        flux = max(flux, off[s]["flux"], on[s]["flux"])
        print(f"seed {s:>4}: off={off[s]['cum']:9.2f}  on={on[s]['cum']:9.2f}  "
              f"d={on[s]['cum']-off[s]['cum']:+8.2f}")

    d = [on[s]["cum"] - off[s]["cum"] for s in SEEDS]
    m, sd, lo, hi = ci95(d)
    wins = sum(1 for s in SEEDS if on[s]["cum"] > off[s]["cum"])
    print("-" * 92)
    print(f"OVERALL delta: mean={m:+.4f} std={sd:.4f} 95%CI=[{lo:+.4f}, {hi:+.4f}] "
          f"wins={wins}/10")

    print("\nPer-regime delta (does it ADAPT after a shift?):")
    print(f"{'regime':>7} {'off_sum':>12} {'on_sum':>12} {'delta':>10} {'wins':>6}")
    regime_ok = True
    for r in range(N_REGIMES):
        dr = [on[s]["per_regime"][r] - off[s]["per_regime"][r] for s in SEEDS]
        rw = sum(1 for s in SEEDS if dr and on[s]["per_regime"][r] > off[s]["per_regime"][r])
        om = np.mean([off[s]["per_regime"][r] for s in SEEDS])
        nm = np.mean([on[s]["per_regime"][r] for s in SEEDS])
        print(f"{r+1:>7} {om:>12.2f} {nm:>12.2f} {nm-om:>+10.2f} {rw:>4}/10")
        if r > 0 and nm - om <= 0:
            regime_ok = False

    print(f"\nmax_flux_violation = {flux:.2e} (must be <= 1e-12)")
    # adaptation verdict: does the router still help AFTER the first shift?
    post = []
    for r in range(1, N_REGIMES):
        post += [on[s]["per_regime"][r] - off[s]["per_regime"][r] for s in SEEDS]
    pm, psd, plo, phi = ci95(post)
    print(f"POST-SHIFT (regimes 2-4) delta: mean={pm:+.4f} 95%CI=[{plo:+.4f}, {phi:+.4f}]")
    adapted = phi > 0
    print(f"ADAPTS_AFTER_SHIFT={adapted}  ALL_REGIMES_POSITIVE={regime_ok}")
    print(f"flux_ok={flux <= 1e-12}")
    print("=" * 92)
    return {"overall": (m, sd, lo, hi, wins), "post": (pm, plo, phi),
            "adapted": adapted, "flux": flux, "decay": decay}


def main():
    r99 = evaluate(0.99)
    print()
    # Only test the faster-decay variant if 0.99 failed to adapt post-shift
    if not r99["adapted"]:
        print("0.99 failed to adapt post-shift -> testing faster decay 0.90\n")
        r90 = evaluate(0.90)
    else:
        r90 = None
        print("0.99 adapts post-shift; skipping the 0.90 fallback "
              "(per instruction, only test it if 0.99 fails).")
    print("\nDone.")


if __name__ == "__main__":
    main()
