#!/usr/bin/env python3
"""
record_012: why does packaged REINFORCE capture only ~9% of the +78.40 oracle ceiling?

Controlled 5-seed x 1000-step sweep over the PACKAGED PAC_TDCA_Integration
(conservation_mode="flux", routing_mode="reinforce").

  LR sweep:        reinforce_lr        in [-0.01, -0.05, -0.1, -0.2]
  Baseline decay:  reinforce_reward_decay in [0.9, 0.99]

For each config: mean cum_reward +/- std, delta vs router-off baseline,
% of the +78.3989 oracle ceiling (record_010 s1), paired wins out of 5,
and max_flux_violation (must stay < 1e-12).

Run: /usr/bin/python3 04_validation/run_ablation_012.py
"""

import numpy as np
import torch
import sys
sys.path.insert(0, '/Users/pavankottu/conserved_field_agent')

from conserved_field_agent.pac_tdca import PACConfig, PAC_TDCA_Integration

SEEDS = [42, 123, 999, 7, 2026]
N_STEPS = 1000
ORACLE_GAP = 78.3989          # record_010 s1
LRS = [-0.01, -0.05, -0.1, -0.2]
DECAYS = [0.9, 0.99]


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


def run(seed, routing_mode, lr=None, decay=None):
    """One packaged run. routing_mode='none' -> router off baseline."""
    kwargs = dict(n_modules=4, module_dim=64,
                  conservation_mode="flux", routing_mode=routing_mode)
    if lr is not None:
        kwargs["reinforce_lr"] = lr
    if decay is not None:
        kwargs["reinforce_reward_decay"] = decay
    cfg = PACConfig(**kwargs)

    np.random.seed(seed)
    torch.manual_seed(seed)
    agent = PAC_TDCA_Integration(cfg)
    agent.pac_bus.project_routing_weights_flux()

    rng = np.random.default_rng(seed)
    rewards = []
    worst_flux = 0.0
    prev_reward = None

    for step in range(N_STEPS):
        target = make_target(seed, step, cfg.module_dim)
        inputs = make_inputs(target, cfg, rng)
        # Feed last step's task reward so the packaged router can learn from it.
        agent.step(inputs, prev_reward)
        reward_now = -float(np.linalg.norm(agent.module_states[0] - target))
        prev_reward = np.full(cfg.n_modules, reward_now)
        worst_flux = max(worst_flux, agent.pac_bus.flux_violation())
        rewards.append(reward_now)

    return float(np.sum(rewards)), worst_flux, np.isfinite(np.sum(rewards))


def main():
    print("=" * 92)
    print("record_012 SWEEP | packaged PAC_TDCA_Integration | flux + reinforce")
    print(f"seeds={SEEDS} steps={N_STEPS} oracle_gap={ORACLE_GAP}")
    print("=" * 92)

    # --- router-off baseline ---
    print("\n[baseline] routing_mode='none'")
    base = {}
    base_flux = 0.0
    diverged = False
    for s in SEEDS:
        cum, wf, finite = run(s, "none")
        base[s] = cum
        base_flux = max(base_flux, wf)
        diverged |= (not finite)
        print(f"  seed {s:>4}: cum={cum:9.2f}  max_flux={wf:.0e}")
    base_vals = np.array([base[s] for s in SEEDS])
    base_mean = base_vals.mean()
    print(f"  mean={base_mean:.4f} +/- {base_vals.std():.4f}  "
          f"max_flux={base_flux:.2e}  diverged={diverged}")

    results = []
    print("\n" + "-" * 92)
    print(f"{'lr':>7} {'decay':>6} {'mean cum':>12} {'std':>8} "
          f"{'delta':>9} {'%ceil':>7} {'wins':>6} {'max_flux':>10} {'ok':>4}")
    print("-" * 92)

    for decay in DECAYS:
        for lr in LRS:
            vals = {}
            mflux = 0.0
            finite_all = True
            for s in SEEDS:
                cum, wf, finite = run(s, "reinforce", lr=lr, decay=decay)
                vals[s] = cum
                mflux = max(mflux, wf)
                finite_all &= finite
            arr = np.array([vals[s] for s in SEEDS])
            mean = arr.mean()
            std = arr.std()
            delta = mean - base_mean
            pct = 100.0 * delta / ORACLE_GAP
            wins = sum(1 for s in SEEDS if vals[s] > base[s])
            ok = (mflux < 1e-12) and finite_all
            results.append(dict(lr=lr, decay=decay, mean=mean, std=std,
                                delta=delta, pct=pct, wins=wins,
                                max_flux=mflux, ok=ok))
            print(f"{lr:>7.2f} {decay:>6.2f} {mean:>12.4f} {std:>8.4f} "
                  f"{delta:>+9.4f} {pct:>6.2f}% {wins:>4}/5 {mflux:>10.2e} "
                  f"{'Y' if ok else 'n':>4}")

    print("-" * 92)

    # --- select best stable config: 5/5 wins, flux ok, max delta ---
    stable = [r for r in results if r["wins"] == 5 and r["ok"]]
    print("\nEligible (5/5 wins AND flux<1e-12 AND no divergence):",
          len(stable))
    if stable:
        best = max(stable, key=lambda r: r["delta"])
        print(f"BEST STABLE: reinforce_lr={best['lr']}, decay={best['decay']} "
              f"-> mean={best['mean']:.4f}, delta={best['delta']:+.4f} "
              f"({best['pct']:.2f}% of ceiling), wins={best['wins']}/5, "
              f"max_flux={best['max_flux']:.2e}")
    else:
        # fall back to highest delta with flux ok
        ok_any = [r for r in results if r["ok"]]
        if ok_any:
            best = max(ok_any, key=lambda r: r["delta"])
            print(f"NO 5/5 config. Best flux-valid: lr={best['lr']}, "
                  f"decay={best['decay']} -> delta={best['delta']:+.4f}, "
                  f"wins={best['wins']}/5")
        else:
            best = None
            print("NO flux-valid config found (all diverged).")
    print("=" * 92)
    return results, base_mean, best


if __name__ == '__main__':
    main()
