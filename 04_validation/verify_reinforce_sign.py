#!/usr/bin/env python3
"""
Verify whether reinforce_lr sign is actually wired.

Runs the exact REINFORCE condition body from run_ablation_009.py at
lr=+0.01 and lr=-0.01, 200 steps, Seed 42, and compares against No TDCA.

Also instruments: does agent.pac_bus.routing_logits actually change and does
routing_weights differ from W_init at the end?

Run: /usr/bin/python3 04_validation/verify_reinforce_sign.py
"""

import numpy as np
import torch
import sys
sys.path.insert(0, '/Users/pavankottu/conserved_field_agent')

from conserved_field_agent.pac_tdca import PACConfig, PAC_TDCA_Integration

SEED = 42
N_STEPS = 200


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


def run_reinforce(cfg, seed, n_steps, lr, tag):
    rng = np.random.default_rng(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    agent = PAC_TDCA_Integration(cfg)
    agent.config.conservation_mode = "flux"
    agent.pac_bus.project_routing_weights_flux()

    W_init = agent.pac_bus.routing_weights.copy()
    reward_ema = 0.0
    reward_decay = 0.99
    rewards = []
    logit_changes = 0.0

    for step in range(n_steps):
        target = make_target(seed, step, cfg.module_dim)
        inputs = make_inputs(target, cfg, rng)

        agent.step(inputs, np.zeros(cfg.n_modules))
        agent.pac_bus.project_routing_weights_flux()

        a0 = agent.module_states[0]
        task_reward = -np.linalg.norm(a0 - target)
        reward_ema = reward_decay * reward_ema + (1 - reward_decay) * task_reward
        credit = task_reward - reward_ema

        before = agent.pac_bus.routing_logits.copy()
        with torch.no_grad():
            current_logits = agent.pac_bus.routing_logits.copy()
            for j in range(cfg.n_modules):
                for dim in range(cfg.module_dim):
                    activity = abs(a0[dim]) if dim < len(a0) else 0.0
                    current_logits[0, j, dim] += credit * activity * lr
            agent.pac_bus.routing_logits[:] = current_logits
            agent.pac_bus.project_routing_weights_flux()
        logit_changes += float(np.max(np.abs(agent.pac_bus.routing_logits - before)))

        rewards.append(task_reward)

    cum = float(np.sum(rewards))
    W_final = agent.pac_bus.routing_weights.copy()
    dW = float(np.max(np.abs(W_final - W_init)))
    print(f"{tag:>18}: cum={cum:.4f}  max|dW|={dW:.6f}  sum|dlogits|={logit_changes:.4f}")
    return cum, dW


def run_no_tdca(cfg, seed, n_steps):
    rng = np.random.default_rng(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    agent = PAC_TDCA_Integration(cfg)
    agent.config.conservation_mode = "flux"
    agent.config.credit_lr = 0.0
    agent.pac_bus.project_routing_weights_flux()
    W_init = agent.pac_bus.routing_weights.copy()
    rewards = []
    for step in range(n_steps):
        target = make_target(seed, step, cfg.module_dim)
        inputs = make_inputs(target, cfg, rng)
        agent.step(inputs, np.zeros(cfg.n_modules))
        agent.pac_bus.project_routing_weights_flux()
        rewards.append(-np.linalg.norm(agent.module_states[0] - target))
    dW = float(np.max(np.abs(agent.pac_bus.routing_weights - W_init)))
    print(f"{'No TDCA':>18}: cum={np.sum(rewards):.4f}  max|dW|={dW:.6f}")
    return float(np.sum(rewards))


def main():
    cfg = PACConfig(n_modules=4, module_dim=64, enforce_projection=False,
                    conservation_mode="flux")
    print("=" * 70)
    print(f"REINFORCE SIGN WIRING CHECK | seed={SEED} | steps={N_STEPS}")
    print("=" * 70)
    a = run_no_tdca(cfg, SEED, N_STEPS)
    p, _pW = run_reinforce(cfg, SEED, N_STEPS, +0.01, "REINFORCE +lr")
    m, _mW = run_reinforce(cfg, SEED, N_STEPS, -0.01, "REINFORCE -lr")
    print("-" * 70)
    print(f"|+lr - -lr|      = {abs(p - m):.6f}")
    print(f"(+lr) - NoTDCA   = {p - a:+.4f}")
    print(f"(-lr) - NoTDCA   = {m - a:+.4f}")
    print("=" * 70)


if __name__ == '__main__':
    main()
