#!/usr/bin/env python3
"""
20-step sanity check: Condition A (No TDCA) vs Condition C (REINFORCE)
Seed 42, checking if routing_logits and routing_weights diverge.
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
    credit_lr=0.1
)

# Condition A: No TDCA
np.random.seed(42)
torch.manual_seed(42)
agent_a = PAC_TDCA_Integration(cfg)
agent_a.config.conservation_mode = "flux"
agent_a.pac_bus.project_routing_weights_flux()

# Condition C: REINFORCE (TDCA wired with credit updates)
np.random.seed(42)
torch.manual_seed(42)
agent_c = PAC_TDCA_Integration(cfg)
agent_c.config.conservation_mode = "flux"
agent_c.pac_bus.project_routing_weights_flux()
# Initialize routing_logits
agent_c.pac_bus.routing_logits = np.log(np.maximum(agent_c.pac_bus.routing_weights, 1e-12))

for step in range(20):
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
    
    # Condition A: No TDCA
    result_a = agent_a.step(inputs, rewards)
    
    # Condition C: REINFORCE-style credit update
    # Compute "reward" from module state distance
    a0 = agent_c.module_states[0]
    dist = np.linalg.norm(a0 - target)
    task_reward = -dist
    
    # Compute TDCA credits (dummy, just to get the signal shape)
    gs = torch.tensor(agent_c.global_state).unsqueeze(0).float()
    mo = torch.tensor(agent_c.module_states).unsqueeze(0).float()
    credits_list = agent_c.tdca.forward(gs, mo)
    credits = [c.squeeze(0).detach().numpy() for c in credits_list]
    
    credit_lr = 0.1
    n_modules = cfg.n_modules
    module_dim = cfg.module_dim
    
    # REINFORCE-style logit update (baseline-subtracted would need EMA, 
    # using simple credit for now)
    for i in range(n_modules):
        for j in range(n_modules):
            if j != i:
                for dim in range(module_dim):
                    credit_val = credits[i][dim] if dim < len(credits[i]) else 0.0
                    # Current (buggy) update: logits[j, i, dim]
                    # Fix: logits[i, j, dim] to match project_routing_weights_flux axis
                    agent_c.pac_bus.routing_logits[i, j, dim] += credit_lr * 10.0 * credit_val * agent_c.module_states[j][dim]
    
    # Apply softmax via project_routing_weights_flux
    agent_c.pac_bus.project_routing_weights_flux()
    
    # Track metrics
    if step == 0:
        # Log initial state
        logits_a = agent_a.pac_bus.routing_logits.copy() if hasattr(agent_a.pac_bus, 'routing_logits') else 'N/A'
        weights_a = agent_a.pac_bus.routing_weights.copy()
        logits_c = agent_c.pac_bus.routing_logits.copy()
        weights_c = agent_c.pac_bus.routing_weights.copy()
        
        print(f"Step 0 initial:")
        print(f"  Agent A - has routing_logits: {hasattr(agent_a.pac_bus, 'routing_logits')}")
        print(f"  Agent C - ||logits_C - logits_A|| init: N/A (need step 1 to see change)")
        print(f"  Agent C - ||weights_C - weights_A|| init: {np.linalg.norm(weights_c - weights_a):.6f}")
        print(f"  Agent C - cum_reward init: will track")
        print(f"  Agent A - cum_reward init: will track")
    
    # Track rewards
    a0_a = agent_a.module_states[0]
    dist_a = np.linalg.norm(a0_a - target)
    reward_a = -dist_a
    
    a0_c = agent_c.module_states[0]
    dist_c = np.linalg.norm(a0_c - target)
    reward_c = -dist_c
    
    # Track flux violation
    agent_a.pac_bus.project_routing_weights_flux()
    agent_c.pac_bus.project_routing_weights_flux()
    fw_a = agent_a.pac_bus.flux_violation()
    fw_c = agent_c.pac_bus.flux_violation()
    
    # Track weight/or logit distance
    if step == 0 or step == 19:
        # Compare weights and logits after projection
        try:
            w_diff = np.linalg.norm(agent_c.pac_bus.routing_weights - agent_a.pac_bus.routing_weights)
            # Compare logits (need to re-compute from weights for agent A since it may not have logits)
            if hasattr(agent_a.pac_bus, 'routing_logits'):
                l_diff = np.linalg.norm(agent_c.pac_bus.routing_logits - agent_a.pac_bus.routing_logits)
            else:
                # Recompute logits from weights
                l_diff = np.linalg.norm(np.log(np.maximum(agent_c.pac_bus.routing_weights, 1e-12)) - 
                                          np.log(np.maximum(agent_a.pac_bus.routing_weights, 1e-12)))
            print(f"Step {step}: weight_diff={w_diff:.6f}, logit_diff={l_diff:.6f}, reward_A={reward_a:.4f}, reward_C={reward_c:.4f}, flux_A={fw_a:.0e}, flux_C={fw_c:.0e}")
        except Exception as e:
            print(f"Step {step}: error={e}")

# Final comparison
agent_a.pac_bus.project_routing_weights_flux()
agent_c.pac_bus.project_routing_weights_flux()

final_w_diff = np.linalg.norm(agent_c.pac_bus.routing_weights - agent_a.pac_bus.routing_weights)
print(f"\nFinal ||routing_weights_C - routing_weights_A||: {final_w_diff:.6f}")
print(f"Final flux_A: {agent_a.pac_bus.flux_violation():.0e}, flux_C: {agent_c.pac_bus.flux_violation():.0e}")

# Check if logits were updated
has_logits_a = hasattr(agent_a.pac_bus, 'routing_logits')
has_logits_c = hasattr(agent_c.pac_bus, 'routing_logits')
print(f"Agent A has routing_logits: {has_logits_a}")
print(f"Agent C has routing_logits: {has_logits_c}")

if has_logits_a and has_logits_c:
    l_diff = np.linalg.norm(agent_c.pac_bus.routing_logits - agent_a.pac_bus.routing_logits)
    print(f"||routing_logits_C - routing_logits_A||: {l_diff:.6f}")
    