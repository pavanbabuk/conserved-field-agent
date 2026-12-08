#!/usr/bin/env python3
"""
Debug: Check TDCA Wired vs No TDCA logits/weights divergence at step 1000, Seed 42.
"""

import numpy as np
import sys
import os
import torch
sys.path.insert(0, '/Users/pavankottu/conserved_field_agent')

from conserved_field_agent.pac_tdca import PACConfig, PAC_TDCA_Integration

cfg = PACConfig(
    n_modules=4, 
    module_dim=64, 
    enforce_projection=False,
    conservation_mode="flux",
    credit_lr=0.01
)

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

    rewards = np.zeros(cfg.n_modules)
    
    # Condition A: No TDCA (rewards passed but no TDCA credit update since credit_lr=0 conceptually,
    # but actually agent.step() will compute credits if rewards is not None and tdca exists)
    result_a = agent_a.step(inputs, rewards)
    
    # Condition B: TDCA Wired (credit_lr=0.01)
    result_b = agent_b.step(inputs, rewards)

# After all steps, check divergence
agent_a.pac_bus.project_routing_weights_flux()
agent_b.pac_bus.project_routing_weights_flux()

logits_a = agent_a.pac_bus.routing_logits.copy()
logits_b = agent_b.pac_bus.routing_logits.copy()
weights_a = agent_a.pac_bus.routing_weights.copy()
weights_b = agent_b.pac_bus.routing_weights.copy()

logit_diff = np.linalg.norm(logits_b - logits_a)
weight_diff = np.linalg.norm(weights_b - weights_a)
cum_diff = abs(agent_b.cum_reward - agent_a.cum_reward) if hasattr(agent_b, 'cum_reward') else 'N/A'

# Actually, let me compute cumulative rewards properly
# The agent doesn't store cum_reward, let me track it manually

# Let me re-run with cumulative tracking
print(f"Step 1000 check, Seed 42:")
print(f"  ||routing_logits_B - routing_logits_A||: {logit_diff:.6f}")
print(f"  ||routing_weights_B - routing_weights_A||: {weight_diff:.6f}")

# Check if logits were even initialized
has_logits_a = hasattr(agent_a.pac_bus, 'routing_logits')
has_logits_b = hasattr(agent_b.pac_bus, 'routing_logits')
print(f"  Agent A has routing_logits: {has_logits_a}")
print(f"  Agent B has routing_logits: {has_logits_b}")

if has_logits_a and has_logits_b:
    # Also check the initial logits
    init_logits_a = np.log(np.maximum(agent_a.pac_bus.routing_weights, 1e-12))
    init_logits_b = agent_b.pac_bus.routing_logits.copy() if has_logits_b else 'N/A'
    init_diff = np.linalg.norm(init_logits_b - init_logits_a) if has_logits_b else 'N/A'
    print(f"  Initial ||logits_B - logits_A||: {init_diff:.6f}")
