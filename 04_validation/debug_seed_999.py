#!/usr/bin/env python3
"""
Debug seed 999 specifically - why does TDCA hurt performance?
"""

import numpy as np
import sys
import os
import torch
sys.path.insert(0, '/Users/pavankottu/conserved_field_agent')

from conserved_field_agent.pac_tdca import PACConfig, PAC_TDCA_Integration


def debug_seed_999():
    seed = 999
    np.random.seed(seed)
    torch.manual_seed(seed)

    cfg = PACConfig(
        n_modules=4, 
        module_dim=64, 
        enforce_projection=True,
        credit_lr=0.02,
        conservation_mode="flux"
    )
    agent = PAC_TDCA_Integration(cfg)
    agent.config.conservation_mode = "flux"
    agent.pac_bus.project_routing_weights_flux()

    rewards_a = []
    rewards_b = []
    
    # Run 200 steps and track rewards
    for step in range(200):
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
        
        # Check credits before step
        gs = torch.tensor(agent.global_state).unsqueeze(0).float()
        mo = torch.tensor(agent.module_states).unsqueeze(0).float()
        credits_list = agent.tdca.forward(gs, mo)
        credits_np = [c.squeeze(0).detach().numpy() for c in credits_list]
        
        mean_credits = [c.mean() for c in credits_np]
        norm_credits = [np.linalg.norm(c) for c in credits_np]
        
        result = agent.step(inputs, rewards)
        
        a0 = agent.module_states[0]
        dist = np.linalg.norm(a0 - target)
        task_reward = -dist
        
        rewards_b.append(task_reward)
        
        if step % 50 == 0:
            print(f"Step {step}: reward={task_reward:.4f}, credits_mean={mean_credits}, credits_norm={norm_credits}")
            print(f"  Target: {target[:3]}")
            print(f"  Module 0 state: {a0[:3]}")

    # Run again with NO TDCA (credit_lr=0)
    np.random.seed(seed)
    torch.manual_seed(seed)
    cfg_a = PACConfig(
        n_modules=4, 
        module_dim=64, 
        enforce_projection=True,
        credit_lr=0.0,
        conservation_mode="flux"
    )
    agent_a = PAC_TDCA_Integration(cfg_a)
    agent_a.config.conservation_mode = "flux"
    agent_a.pac_bus.project_routing_weights_flux()
    
    rewards_a = []
    for step in range(200):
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
        result = agent_a.step(inputs, rewards)
        a0 = agent_a.module_states[0]
        dist = np.linalg.norm(a0 - target)
        task_reward = -dist
        rewards_a.append(task_reward)

    final_25_a = np.mean(rewards_a[-25:])
    final_25_b = np.mean(rewards_b[-25:])
    
    print(f"\nSeed {seed}:")
    print(f"  A (no TDCA) final 25 mean: {final_25_a:.4f}")
    print(f"  B (TDCA) final 25 mean: {final_25_b:.4f}")
    print(f"  Diff (B-A): {final_25_b - final_25_a:.4f}")


if __name__ == '__main__':
    debug_seed_999()