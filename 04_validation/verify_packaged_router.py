#!/usr/bin/env python3
"""
record_011 verification: 5-seed, 1000-step run using the PACKAGED
PAC_TDCA_Integration with default routing_mode="reinforce" vs baseline
(credit router disabled).

Confirms the packaged router reproduces record_010's 4/5 win rate and
max_flux_violation < 1e-12.

Run: /usr/bin/python3 04_validation/verify_packaged_router.py
"""

import numpy as np
import torch
import sys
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


def run(seed, use_router):
    """use_router=True  -> packaged default (routing_mode='reinforce')
       use_router=False -> baseline: router disabled (routing_mode='none')."""
    cfg = PACConfig(n_modules=4, module_dim=64,
                    conservation_mode="flux",
                    routing_mode=("reinforce" if use_router else "none"))
    np.random.seed(seed)
    torch.manual_seed(seed)
    agent = PAC_TDCA_Integration(cfg)
    agent.pac_bus.project_routing_weights_flux()

    rng = np.random.default_rng(seed)
    rewards = []
    prev_reward = None
    worst_flux = 0.0
    for step in range(N_STEPS):
        target = make_target(seed, step, cfg.module_dim)
        inputs = make_inputs(target, cfg, rng)
        # Two-phase: step to get the new module state, compute the task reward,
        # then feed that reward back so the packaged router can learn from it.
        agent.step(inputs, prev_reward)
        reward_now = -np.linalg.norm(agent.module_states[0] - target)
        prev_reward = np.full(cfg.n_modules, reward_now)
        worst_flux = max(worst_flux, agent.pac_bus.flux_violation())
        rewards.append(reward_now)
    return float(np.sum(rewards)), worst_flux


def main():
    print("=" * 78)
    print("record_011 PACKAGED ROUTER VERIFICATION (5 seeds, 1000 steps)")
    print("Packaged PAC_TDCA_Integration | conservation_mode='flux'")
    print("=" * 78)

    rows = []
    worst_overall = 0.0
    for s in SEEDS:
        cum_a, f_a = run(s, use_router=False)
        cum_b, f_b = run(s, use_router=True)
        win = cum_b > cum_a
        rows.append((s, cum_a, cum_b, win))
        worst_overall = max(worst_overall, f_a, f_b)
        print(f"Seed {s:>4}: baseline={cum_a:9.1f}  reinforce={cum_b:9.1f}  "
              f"delta={cum_b-cum_a:+7.1f}  {'WIN' if win else 'lose'}  "
              f"flux<={max(f_a,f_b):.0e}")

    wins = sum(1 for r in rows if r[3])
    base_mean = np.mean([r[1] for r in rows])
    re_mean = np.mean([r[2] for r in rows])
    print("-" * 78)
    print(f"Mean baseline (router off) : {base_mean:.2f}")
    print(f"Mean packaged reinforce    : {re_mean:.2f}")
    print(f"Delta                      : {re_mean-base_mean:+.2f}")
    print(f"Win rate                   : {wins}/5 paired seeds")
    print(f"Max flux violation         : {worst_overall:.2e}")
    print("=" * 78)
    ok = (wins >= 4) and (worst_overall < 1e-12)
    print(f"VERDICT: {'PASS' if ok else 'FAIL'} "
          f"(need >=4/5 wins and max_flux<1e-12)")
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
