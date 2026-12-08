#!/usr/bin/env python3
"""
Debug: Why does TDCA credit wiring have zero effect in flux mode?
Check if softmax projection erases the credit updates.
"""

import numpy as np
import sys
import os
import torch
sys.path.insert(0, '/Users/pavankottu/conserved_field_agent')

from conserved_field_agent.pac_tdca import PACConfig, PAC_TDCA_Integration


def debug_flux_credit_wiring(seed=42, n_steps=10):
    np.random.seed(seed)
    torch.manual_seed(seed)

    cfg = PACConfig(
        n_modules=4, 
        module_dim=64, 
        enforce_projection=True,
        credit_lr=0.01,
        conservation_mode="flux"
    )
    agent = PAC_TDCA_Integration(cfg)
    agent.config.conservation_mode = "flux"

    print("Debugging flux credit wiring...")
    print(f"Initial routing_weights shape: {agent.pac_bus.routing_weights.shape}")
    print(f"Initial flux violation: {agent.pac_bus.flux_violation():.2e}")
    
    # Check initial weights
    print(f"Initial col sums (first dim): {agent.pac_bus.routing_weights[:, 0, 0].sum():.6f}")
    print(f"Initial col sums (all dims, src=0): {agent.pac_bus.routing_weights[:, 0, :].sum(axis=0)[:5]}")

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
        
        # Capture state before step
        rw_before = agent.pac_bus.routing_weights.copy()
        
        result = agent.step(inputs, rewards)
        
        # Capture state after step
        rw_after = agent.pac_bus.routing_weights.copy()
        
        # Compute weight delta
        rw_delta = np.linalg.norm(rw_after - rw_before)
        
        # Check credits
        credits = result['credits']
        credit_norm = 0.0
        if credits is not None:
            credit_norm = np.mean([np.linalg.norm(c) for c in credits])
        
        flux_viol = result['pac_residual']
        
        if step < 5:
            print(f"\nStep {step}:")
            print(f"  Credit norm: {credit_norm:.6f}")
            print(f"  ||rw_after - rw_before||: {rw_delta:.6f}")
            print(f"  Flux violation: {flux_viol:.2e}")
            
            # Check column sums
            col_sums = agent.pac_bus.routing_weights.sum(axis=0)
            print(f"  Col sums (src=0, first 5 dims): {col_sums[0, :5]}")
            print(f"  Col sums (all src, dim=0): {col_sums[:, 0]}")
            
            # Check if any weights changed
            if rw_delta > 1e-6:
                print(f"  *** WEIGHTS CHANGED ***")
            else:
                print(f"  *** NO WEIGHT CHANGE ***")


if __name__ == '__main__':
    debug_flux_credit_wiring()