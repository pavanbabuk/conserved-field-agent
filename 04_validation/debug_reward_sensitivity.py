#!/usr/bin/env python3
"""
Check: Does reward depend on routing weights in flux mode?
Perturb weights and see if reward changes.
"""

import numpy as np
import sys
import os
import torch
sys.path.insert(0, '/Users/pavankottu/conserved_field_agent')

from conserved_field_agent.pac_tdca import PACConfig, PAC_TDCA_Integration


def check_reward_sensitivity(seed=42, n_steps=20):
    np.random.seed(seed)
    torch.manual_seed(seed)

    cfg = PACConfig(
        n_modules=4, 
        module_dim=64, 
        enforce_projection=True,
        credit_lr=0.0,  # No TDCA
        conservation_mode="flux"
    )
    agent = PAC_TDCA_Integration(cfg)
    agent.config.conservation_mode = "flux"

    # Run baseline
    rewards_baseline = []
    for step in range(n_steps):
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
        
        a0 = agent.module_states[0]
        dist = np.linalg.norm(a0 - target)
        task_reward = -dist
        rewards_baseline.append(task_reward)

    # Now perturb routing weights
    agent.pac_bus.routing_weights += np.random.randn(*agent.pac_bus.routing_weights.shape) * 0.5
    agent.pac_bus.project_routing_weights_flux()
    
    print(f"After perturbation, flux violation: {agent.pac_bus.flux_violation():.2e}")

    # Reset RNG and re-run with perturbed weights
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    rewards_perturbed = []
    for step in range(n_steps):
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
        
        a0 = agent.module_states[0]
        dist = np.linalg.norm(a0 - target)
        task_reward = -dist
        rewards_perturbed.append(task_reward)

    print(f"\nBaseline rewards (first 5): {rewards_baseline[:5]}")
    print(f"Perturbed rewards (first 5): {rewards_perturbed[:5]}")
    print(f"Mean diff: {np.mean(np.array(rewards_perturbed) - np.array(rewards_baseline)):.6f}")

    # Also check: what if we just zero out routing weights?
    agent2 = PAC_TDCA_Integration(cfg)
    agent2.config.conservation_mode = "flux"
    agent2.pac_bus.routing_weights = np.zeros_like(agent2.pac_bus.routing_weights)
    agent2.pac_bus.project_routing_weights_flux()
    
    np.random.seed(seed)
    torch.manual_seed(seed)
    rewards_zero = []
    for step in range(n_steps):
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
        result = agent2.step(inputs, rewards)
        
        a0 = agent2.module_states[0]
        dist = np.linalg.norm(a0 - target)
        task_reward = -dist
        rewards_zero.append(task_reward)

    print(f"Zero weights rewards (first 5): {rewards_zero[:5]}")
    print(f"Mean diff (zero vs baseline): {np.mean(np.array(rewards_zero) - np.array(rewards_baseline)):.6f}")


if __name__ == '__main__':
    check_reward_sensitivity()