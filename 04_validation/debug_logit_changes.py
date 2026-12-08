#!/usr/bin/env python3
"""
Debug: Check logit changes and flux violation with the new credit update.
"""

import numpy as np
import sys
import os
import torch
sys.path.insert(0, '/Users/pavankottu/conserved_field_agent')

from conserved_field_agent.pac_tdca import PACConfig, PAC_TDCA_Integration


def debug_logit_changes(seed=42, n_steps=20, credit_lr=0.5):
    np.random.seed(seed)
    torch.manual_seed(seed)

    cfg = PACConfig(
        n_modules=4, 
        module_dim=64, 
        enforce_projection=True,
        credit_lr=credit_lr,
        conservation_mode="flux"
    )
    agent = PAC_TDCA_Integration(cfg)
    agent.config.conservation_mode = "flux"
    agent.pac_bus.project_routing_weights_flux()
    
    prev_logits = agent.pac_bus.routing_logits.copy()
    prev_rw = agent.pac_bus.routing_weights.copy()
    
    print(f"Initial flux violation: {agent.pac_bus.flux_violation():.2e}")
    print(f"Initial col sums (first col, first 5 dims): {agent.pac_bus.routing_weights[:, 0, 0][:5]}")
    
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
        
        logit_delta = np.linalg.norm(agent.pac_bus.routing_logits - prev_logits)
        rw_delta = np.linalg.norm(agent.pac_bus.routing_weights - prev_rw)
        prev_logits = agent.pac_bus.routing_logits.copy()
        prev_rw = agent.pac_bus.routing_weights.copy()
        
        flux_viol = agent.pac_bus.flux_violation()
        
        if step < 5:
            print(f"\nStep {step}:")
            print(f"  Credit norm: mean={np.mean([np.mean(c) for c in result['credits']]):.6f}")
            print(f"  ||logits delta||: {logit_delta:.6f}")
            print(f"  ||rw delta||: {rw_delta:.6f}")
            print(f"  Flux violation: {flux_viol:.2e}")
            
            # Check column sums
            col_sums = agent.pac_bus.routing_weights.sum(axis=0)
            print(f"  Col sums (all src, dim 0-4): {col_sums[:, :5].flatten()}")
            print(f"  Max col sum deviation: {np.max(np.abs(col_sums - 1.0)):.2e}")


if __name__ == '__main__':
    debug_logit_changes()