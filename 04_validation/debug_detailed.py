#!/usr/bin/env python3
"""
Detailed debug: Track weights, logits, module states, and cum_reward for TDCA Wired vs No TDCA, Seed 42.
"""

import numpy as np
import sys
import os
import torch
sys.path.insert(0, '/Users/pavankottu/conserved_field_agent')

from conserved_field_agent.pac_tdca import PACConfig, PAC_TDCA_Integration

cfg = PACConfig(n_modules=4, module_dim=64, enforce_projection=False, conservation_mode="flux")

# Condition A: No TDCA
np.random.seed(42)
torch.manual_seed(42)
agent_a = PAC_TDCA_Integration(cfg)
agent_a.config.conservation_mode = "flux"
agent_a.pac_bus.project_routing_weights_flux()

# Condition B: TDCA Wired
np.random.seed(42)
torch.manual_seed(42)
agent_b = PAC_TDCA_Integration(cfg)
agent_b.config.conservation_mode = "flux"
agent_b.pac_bus.project_routing_weights_flux()

n_steps = 1000

# Track everything
agent_a_cum_reward = 0.0
agent_b_cum_reward = 0.0
agent_a_logits_history = []
agent_b_logits_history = []
agent_a_weight_history = []
agent_b_weight_history = []
agent_a_flux_history = []
agent_b_flux_history = []

for step in range(n_steps):
    target_phase = (42 * 1000 + step) % 50 / 50.0 * np.pi
    target = np.array([np.cos(target_phase), np.sin(target_phase)] + [0.0] * (cfg.module_dim - 2))
    
    inputs = []
    for mi in range(cfg.n_modules):
        if mi == 0:
            noisy_target = target + np.random.randn(cfg.module_dim) * 0.05
            inputs.append(noisy_target)
        else:
            inputs.append(np.random.randn(cfg.module_dim) * 0.1)
    
    rewards_a = np.zeros(cfg.n_modules)
    rewards_b = np.zeros(cfg.n_modules)
    
    # Step both agents
    result_a = agent_a.step(inputs, rewards_a)
    result_b = agent_b.step(inputs, rewards_b)
    
    # Project both
    agent_a.pac_bus.project_routing_weights_flux()
    agent_b.pac_bus.project_routing_weights_flux()
    
    # Track
    a0 = agent_a.module_states[0]
    b0 = agent_b.module_states[0]
    
    dist_a = np.linalg.norm(a0 - target)
    dist_b = np.linalg.norm(b0 - target)
    
    task_reward_a = -dist_a
    task_reward_b = -dist_b
    
    agent_a_cum_reward += task_reward_a
    agent_b_cum_reward += task_reward_b
    
    agent_a_logits_history.append(agent_a.pac_bus.routing_logits.copy())
    agent_b_logits_history.append(agent_b.pac_bus.routing_logits.copy())
    
    agent_a_weight_history.append(agent_a.pac_bus.routing_weights.copy())
    agent_b_weight_history.append(agent_b.pac_bus.routing_weights.copy())
    
    fw_a = agent_a.pac_bus.flux_violation()
    fw_b = agent_b.pac_bus.flux_violation()
    agent_a_flux_history.append(float(fw_a))
    agent_b_flux_history.append(float(fw_b))

# Final divergence
agent_a.pac_bus.project_routing_weights_flux()
agent_b.pac_bus.project_routing_weights_flux()

logits_a_final = agent_a.pac_bus.routing_logits.copy()
logits_b_final = agent_b.pac_bus.routing_logits.copy()
weights_a_final = agent_a.pac_bus.routing_weights.copy()
weights_b_final = agent_b.pac_bus.routing_weights.copy()

logit_diff = np.linalg.norm(logits_b_final - logits_a_final)
weight_diff = np.linalg.norm(weights_b_final - weights_a_final)

print(f"Seed 42, {n_steps} steps:")
print(f"  ||routing_logits_B - routing_logits_A||: {logit_diff:.6f}")
print(f"  ||routing_weights_B - routing_weights_A||: {weight_diff:.6f}")
print(f"  cum_reward_A: {agent_a_cum_reward:.4f}")
print(f"  cum_reward_B: {agent_b_cum_reward:.4f}")
print(f"  |cum_reward_B - cum_reward_A|: {abs(agent_b_cum_reward - agent_a_cum_reward):.6f}")
print(f"  max_flux_A: {max(agent_a_flux_history):.2e}")
print(f"  max_flux_B: {max(agent_b_flux_history):.2e}")

# Also check per-step divergence
first_logits_a = agent_a_logits_history[0].copy()
first_logits_b = agent_b_logits_history[0].copy()
init_logit_diff = np.linalg.norm(first_logits_b - first_logits_a)
print(f"  Initial ||logits_B - logits_A||: {init_logit_diff:.6f}")

# Check if module states diverge
a0_final = agent_a.module_states[0]
b0_final = agent_b.module_states[0]
state_diff = np.linalg.norm(b0_final - a0_final)
print(f"  Final ||module_state_B - module_state_A||: {state_diff:.6f}")
