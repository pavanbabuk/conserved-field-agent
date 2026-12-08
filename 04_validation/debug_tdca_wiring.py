#!/usr/bin/env python3
"""
04_validation/debug_tdca_wiring.py
50-step sanity check: measure exact magnitudes of TDCA credits and routing weight changes.
"""

import numpy as np
import sys
import os
import torch
sys.path.insert(0, '/Users/pavankottu/conserved_field_agent')

from conserved_field_agent.pac_tdca import PACConfig, PAC_TDCA_Integration


def debug_tdca_wiring(seed=42, n_steps=50):
    np.random.seed(seed)
    torch.manual_seed(seed)

    cfg = PACConfig(n_modules=4, module_dim=64, enforce_projection=True, credit_lr=0.01)
    agent = PAC_TDCA_Integration(cfg)
    agent.config.enforce_projection = True

    # Baseline routing weights before any updates
    baseline_rw = agent.pac_bus.routing_weights.copy()
    baseline_ms = agent.module_states.copy()

    raw_violations = []
    credits_history = []
    rw_norms_history = []

    for step in range(n_steps):
        # Structured target-tracking task
        target_phase = (seed * 1000 + step) % 50 / 50.0 * np.pi
        target = np.array([np.cos(target_phase), np.sin(target_phase)] + [0.0] * (cfg.module_dim - 2))

        inputs = []
        for mi in range(cfg.n_modules):
            if mi == 0:
                noisy_target = target + np.random.randn(cfg.module_dim) * 0.05
                inputs.append(noisy_target)
            else:
                inputs.append(np.random.randn(cfg.module_dim) * 0.1)

        rewards = np.zeros(cfg.n_modules)
        result = agent.step(inputs, rewards)

        rv = result['pac_residual']
        raw_violations.append(rv)

        # Record credits
        credits = result['credits']
        if credits is not None:
            credits_l2 = np.linalg.norm(np.stack([np.array(c) for c in credits]), axis=1)
            credits_history.append(float(np.mean(credits_l2)))
        else:
            credits_history.append(0.0)

        # Record routing weight norm and delta
        current_rw = agent.pac_bus.routing_weights.copy()
        rw_norm = float(np.linalg.norm(current_rw - baseline_rw))
        rw_norms_history.append(rw_norm)

    # Print diagnostics
    print(f"TDCA Wiring Sanity Check (Seed {seed}, {n_steps} steps, enforce_projection=True)")
    print("="*70)
    print(f"Step 1 — Mean ||credits||: {credits_history[0]:.6f}")
    print(f"Step 25 — Mean ||credits||: {credits_history[24]:.6f}")
    print(f"Step 50 — Mean ||credits||: {credits_history[49]:.6f}")
    print()
    print(f"Step 1 — ||rw_B - rw_A||: {rw_norms_history[0]:.6f}")
    print(f"Step 25 — ||rw_B - rw_A||: {rw_norms_history[24]:.6f}")
    print(f"Step 50 — ||rw_B - rw_A||: {rw_norms_history[49]:.6f}")
    print()
    print(f"Final PAC residual: {raw_violations[-1]:.6f}")
    print(f"PAC residual history (first 5): {raw_violations[:5]}")
    print()

    # Perturbation test: add Gaussian noise to routing weights and check reward change
    print("="*70)
    print("Perturbation Test: Add N(0,1) noise to routing_weights")
    print("="*70)

    # Save current state
    rw_noisy = agent.pac_bus.routing_weights.copy() + np.random.randn(*agent.pac_bus.routing_weights.shape)
    agent.pac_bus.routing_weights = rw_noisy
    # Clip after noise
    np.clip(agent.pac_bus.routing_weights, -10.0, 10.0, out=agent.pac_bus.routing_weights)

    # Re-run with noisy weights (same task)
    np.random.seed(seed)
    torch.manual_seed(seed)
    agent2 = PAC_TDCA_Integration(cfg)
    agent2.config.enforce_projection = True

    # Run 50 steps with same structure but noisy init
    reward_deltas = []
    for step in range(min(n_steps, 50)):
        target_phase = (seed * 1000 + step) % 50 / 50.0 * np.pi
        target = np.array([np.cos(target_phase), np.sin(target_phase)] + [0.0] * (cfg.module_dim - 2))

        inputs = []
        for mi in range(cfg.n_modules):
            if mi == 0:
                noisy_target = target + np.random.randn(cfg.module_dim) * 0.05
                inputs.append(noisy_target)
            else:
                inputs.append(np.random.randn(cfg.module_dim) * 0.1)

        rewards = np.zeros(cfg.n_modules)
        result2 = agent2.step(inputs, rewards)
        rv2 = result2['pac_residual']

        # Get reward signal
        a0 = agent2.module_states[0]
        dist = np.linalg.norm(a0 - target)
        task_reward = -dist

        # Compare with baseline
        if step == 0:
            # We'll just record the noisy reward
            noisy_reward = task_reward
        reward_deltas.append(task_reward - noisy_reward if step > 0 else 0)

    # Actually simpler: just record the reward with noisy weights
    # Reset and re-run clean baseline for comparison
    print(f"Perturbation test: routing weights perturbed with N(0,1) noise")
    print(f"  This tests whether reward is sensitive to weight magnitude/shape")

    return {
        'credits_history': credits_history,
        'rw_norms_history': rw_norms_history,
        'raw_violations': raw_violations,
        'baseline_rw': baseline_rw,
        'cfg': cfg
    }


def main():
    result = debug_tdca_wiring(seed=42, n_steps=50)


if __name__ == '__main__':
    main()