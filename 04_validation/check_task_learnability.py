#!/usr/bin/env python3
"""
Task ceiling / oracle check for the task used in run_ablation_009.py.

Question: does routing_weights have strong leverage on the reward?
  - cum_reward(W_init): reward with the agent's initial routing weights.
  - Sample 50 random column-stochastic routing matrices (softmax over random
    logits), evaluate each, keep the best -> W_best.
  - Print cum_reward(W_init), cum_reward(W_best), gap = best - init.

Run: /usr/bin/python3 04_validation/check_task_learnability.py
"""

import numpy as np
import torch
import sys
sys.path.insert(0, '/Users/pavankottu/conserved_field_agent')

from conserved_field_agent.pac_tdca import PACConfig, PAC_TDCA_Integration

SEED = 42
N_STEPS = 1000
N_SAMPLES = 50


def make_target(seed, step, module_dim):
    target_phase = (seed * 1000 + step) % 50 / 50.0 * np.pi
    return np.array([np.cos(target_phase), np.sin(target_phase)] + [0.0] * (module_dim - 2))


def make_inputs(target, cfg, rng):
    inputs = []
    for mi in range(cfg.n_modules):
        if mi == 0:
            inputs.append(target + rng.standard_normal(cfg.module_dim) * 0.05)
        else:
            inputs.append(rng.standard_normal(cfg.module_dim) * 0.1)
    return inputs


def rollout_with_weights(cfg, seed, n_steps, W, rng):
    """Run the same task loop but with routing weights pinned to W each step.

    TDCA credits are disabled (rewards=zeros but credit_lr=0) so routing stays
    exactly at W: we re-pin W before every step.
    """
    np.random.seed(seed)
    torch.manual_seed(seed)

    agent = PAC_TDCA_Integration(cfg)
    agent.config.conservation_mode = "flux"
    agent.config.credit_lr = 0.0

    rewards = []
    for step in range(n_steps):
        target = make_target(seed, step, cfg.module_dim)
        inputs = make_inputs(target, cfg, rng)

        # Pin routing weights before the step so routing is held at W
        agent.pac_bus.routing_weights[:] = W
        # Keep logits consistent with W so any internal projection is a no-op
        with np.errstate(divide='ignore'):
            agent.pac_bus.routing_logits = np.log(np.maximum(W, 1e-12))

        agent.step(inputs, np.zeros(cfg.n_modules))

        a0 = agent.module_states[0]
        rewards.append(-np.linalg.norm(a0 - target))

    return float(np.sum(rewards))


def main():
    cfg = PACConfig(n_modules=4, module_dim=64, enforce_projection=False,
                    conservation_mode="flux")
    rng = np.random.default_rng(SEED)

    # --- W_init: the agent's default initial routing (column-stochastic) ---
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    probe = PAC_TDCA_Integration(cfg)
    probe.pac_bus.project_routing_weights_flux()
    W_init = probe.pac_bus.routing_weights.copy()

    print("=" * 70)
    print("TASK CEILING / ORACLE CHECK")
    print(f"Task: run_ablation_009 task | seed={SEED} | steps={N_STEPS} | samples={N_SAMPLES}")
    print("=" * 70)
    print(f"W_init: shape={W_init.shape}, flux_violation={np.max(np.abs(W_init.sum(axis=0)-1)):.2e}")

    cum_init = rollout_with_weights(cfg, SEED, N_STEPS, W_init, np.random.default_rng(SEED))
    print(f"\ncum_reward(W_init) = {cum_init:.4f}")

    # --- Sample random column-stochastic routing matrices ---
    best_cum = -np.inf
    best_idx = -1
    best_W = None
    cums = []
    for k in range(N_SAMPLES):
        # Random logits -> column softmax over destination axis (axis 0)
        logits = rng.standard_normal((cfg.n_modules, cfg.n_modules, cfg.module_dim)) * 2.0
        # column softmax over axis=0
        e = np.exp(logits - logits.max(axis=0, keepdims=True))
        W = e / e.sum(axis=0, keepdims=True)
        # exact renormalize
        W = W / W.sum(axis=0, keepdims=True)

        cum = rollout_with_weights(cfg, SEED, N_STEPS, W, np.random.default_rng(SEED))
        cums.append(cum)
        if cum > best_cum:
            best_cum = cum
            best_idx = k
            best_W = W

    cums = np.array(cums)
    gap = best_cum - cum_init

    print(f"Sampled {N_SAMPLES} random column-stochastic W:")
    print(f"  mean cum_reward = {cums.mean():.4f} ± {cums.std():.4f}")
    print(f"  min            = {cums.min():.4f}")
    print(f"  max (W_best)   = {best_cum:.4f}  (sample #{best_idx})")
    print(f"\ncum_reward(W_best) = {best_cum:.4f}")
    print(f"GAP (W_best - W_init) = {gap:+.4f}")

    print("\n" + "=" * 70)
    if gap >= 50.0:
        print("VERDICT: LEVERAGE EXISTS (gap >= 50). Task is learnable via routing.")
        print("         Proceed with ablation on the existing task.")
    else:
        print("VERDICT: GAP < 50. Task is mostly noise w.r.t. routing weights.")
        print("         SWITCH to the selective-routing benchmark (run_ablation_010.py).")
    print("=" * 70)


if __name__ == '__main__':
    main()
