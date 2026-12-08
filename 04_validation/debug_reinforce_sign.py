#!/usr/bin/env python3
"""
Check REINFORCE gradient sign: +lr vs -lr on Seed 42, 200 steps.
"""

import numpy as np
import sys
import os
import torch
sys.path.insert(0, '/Users/pavankottu/conserved_field_agent')

from conserved_field_agent.pac_tdca import PACConfig, PAC_TDCA_Integration

def run_reinforce_with_lr(cfg, n_steps, seed, lr_sign):
    """Run REINFORCE with learning rate sign (+1 or -1)."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    agent = PAC_TDCA_Integration(cfg)
    agent.config.conservation_mode = "flux"
    agent.pac_bus.project_routing_weights_flux()
    
    reward_ema = 0.0
    reward_decay = 0.99
    reinforce_lr = 0.01 * lr_sign  # Sign-modulated LR
    activity_trace = np.zeros((cfg.n_modules, cfg.module_dim))
    
    rewards = []
    flux_violations = []
    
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
        
        result = agent.step(inputs, np.zeros(cfg.n_modules))
        
        agent.pac_bus.project_routing_weights_flux()
        fw = agent.pac_bus.flux_violation()
        flux_violations.append(float(fw))
        
        a0 = agent.module_states[0]
        target_norm = np.linalg.norm(target)
        dist = np.linalg.norm(a0 - target)
        task_reward = -dist
        
        reward_ema = reward_decay * reward_ema + (1 - reward_decay) * task_reward
        
        # REINFORCE update with sign-modulated LR
        with torch.no_grad():
            current_logits = agent.pac_bus.routing_logits.copy()
            credit = task_reward - reward_ema
            
            for j in range(cfg.n_modules):
                for dim in range(cfg.module_dim):
                    activity = abs(a0[dim]) if dim < len(a0) else 0.0
                    logits_update = credit * activity * reinforce_lr
                    current_logits[0, j, dim] += logits_update
            
            agent.pac_bus.routing_logits[:] = current_logits
            agent.pac_bus.project_routing_weights_flux()
        
        rewards.append(task_reward)
    
    cum_reward = np.sum(rewards)
    final_25_mean = np.mean(rewards[-25:])
    init_25_mean = np.mean(rewards[:25])
    
    return {
        'cum_reward': cum_reward,
        'final_25_mean': final_25_mean,
        'init_25_mean': init_25_mean,
    }

cfg = PACConfig(n_modules=4, module_dim=64, enforce_projection=False, conservation_mode="flux")

print("REINFORCE with +lr (lr_sign=+1):")
result_pos = run_reinforce_with_lr(cfg, 200, 42, +1)
print(f"  cum_reward: {result_pos['cum_reward']:.4f}")
print(f"  init_25: {result_pos['init_25_mean']:.4f}")
print(f"  final_25: {result_pos['final_25_mean']:.4f}")

print("\nREINFORCE with -lr (lr_sign=-1):")
result_neg = run_reinforce_with_lr(cfg, 200, 42, -1)
print(f"  cum_reward: {result_neg['cum_reward']:.4f}")
print(f"  init_25: {result_neg['init_25_mean']:.4f}")
print(f"  final_25: {result_neg['final_25_mean']:.4f}")

print(f"\nDifference (+lr vs -lr):")
print(f"  cum_reward diff: {result_pos['cum_reward'] - result_neg['cum_reward']:.4f}")
print(f"  final_25 diff: {result_pos['final_25_mean'] - result_neg['final_25_mean']:.4f}")

# Also compare to No TDCA baseline
np.random.seed(42)
torch.manual_seed(42)
agent_no_tdca = PAC_TDCA_Integration(cfg)
agent_no_tdca.config.conservation_mode = "flux"
agent_no_tdca.pac_bus.project_routing_weights_flux()

nt_rewards = []
for step in range(200):
    target_phase = (42 * 1000 + step) % 50 / 50.0 * np.pi
    target = np.array([np.cos(target_phase), np.sin(target_phase)] + [0.0] * (cfg.module_dim - 2))
    
    inputs = []
    for mi in range(cfg.n_modules):
        if mi == 0:
            noisy_target = target + np.random.randn(cfg.module_dim) * 0.05
            inputs.append(noisy_target)
        else:
            inputs.append(np.random.randn(cfg.module_dim) * 0.1)
    
    result = agent_no_tdca.step(inputs, np.zeros(cfg.n_modules))
    agent_no_tdca.pac_bus.project_routing_weights_flux()

nt_cum = np.sum(nt_rewards) if nt_rewards else 0
# Actually need to redo this properly...
# Let me just track rewards
nt_rewards_track = []
for step in range(200):
    target_phase = (42 * 1000 + step) % 50 / 50.0 * np.pi
    target = np.array([np.cos(target_phase), np.sin(target_phase)] + [0.0] * (cfg.module_dim - 2))
    
    inputs = []
    for mi in range(cfg.n_modules):
        if mi == 0:
            noisy_target = target + np.random.randn(cfg.module_dim) * 0.05
            inputs.append(noisy_target)
        else:
            inputs.append(np.random.randn(cfg.module_dim) * 0.1)
    
    result = agent_no_tdca.step(inputs, np.zeros(cfg.n_modules))
    agent_no_tdca.pac_bus.project_routing_weights_flux()
    
    a0 = agent_no_tdca.module_states[0]
    target_norm = np.linalg.norm(target)
    dist = np.linalg.norm(a0 - target)
    task_reward = -dist
    nt_rewards_track.append(task_reward)

nt_cum = np.sum(nt_rewards_track)
nt_final_25 = np.mean(nt_rewards_track[-25:])
nt_init_25 = np.mean(nt_rewards_track[:25])

print(f"\nNo TDCA baseline (200 steps, Seed 42):")
print(f"  cum_reward: {nt_cum:.4f}")
print(f"  init_25: {nt_init_25:.4f}")
print(f"  final_25: {nt_final_25:.4f}")
