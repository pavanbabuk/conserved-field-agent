#!/usr/bin/env python3
"""
Debug: Check if logit updates are actually changing the softmax output.
"""

import numpy as np
import sys
import os
import torch
sys.path.insert(0, '/Users/pavankottu/conserved_field_agent')

from conserved_field_agent.pac_tdca import PACConfig, PAC_TDCA_Integration


def debug_logit_updates(seed=42, n_steps=10):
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

    print("Debugging logit updates in flux mode...")
    print(f"Initial routing_logits shape: {agent.pac_bus.routing_logits.shape if hasattr(agent.pac_bus, 'routing_logits') else 'not initialized'}")
    
    # Initialize logits
    agent.pac_bus.project_routing_weights_flux()
    print(f"After init, flux violation: {agent.pac_bus.flux_violation():.2e}")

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
        logits_before = agent.pac_bus.routing_logits.copy() if hasattr(agent.pac_bus, 'routing_logits') else None
        rw_before = agent.pac_bus.routing_weights.copy()
        
        result = agent.step(inputs, rewards)
        
        # Capture state after step
        logits_after = agent.pac_bus.routing_logits.copy() if hasattr(agent.pac_bus, 'routing_logits') else None
        rw_after = agent.pac_bus.routing_weights.copy()
        
        # Compute deltas
        logit_delta = np.linalg.norm(logits_after - logits_before) if logits_before is not None else 0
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
            print(f"  ||logits delta||: {logit_delta:.6f}")
            print(f"  ||rw delta||: {rw_delta:.6f}")
            print(f"  Flux violation: {flux_viol:.2e}")
            
            # Check column sums
            col_sums = agent.pac_bus.routing_weights.sum(axis=0)
            print(f"  Col sums (all src, dim=0): {col_sums[:, 0]}")
            print(f"  Col sums (src=0, first 5 dims): {col_sums[0, :5]}")


if __name__ == '__main__':
    debug_logit_updates()