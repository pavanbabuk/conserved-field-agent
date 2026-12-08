#!/usr/bin/env python3
"""
Debug: What are the TDCA credits actually?
"""

import numpy as np
import sys
import os
import torch
sys.path.insert(0, '/Users/pavankottu/conserved_field_agent')

from conserved_field_agent.pac_tdca import PACConfig, PAC_TDCA_Integration


def debug_credits(seed=42, n_steps=5):
    np.random.seed(seed)
    torch.manual_seed(seed)

    cfg = PACConfig(
        n_modules=4, 
        module_dim=64, 
        enforce_projection=True,
        credit_lr=0.5,
        conservation_mode="flux"
    )
    agent = PAC_TDCA_Integration(cfg)
    agent.config.conservation_mode = "flux"

    print("Debugging TDCA credits...")
    agent.pac_bus.project_routing_weights_flux()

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
        
        # Manually call TDCA forward to see credits
        gs = torch.tensor(agent.global_state).unsqueeze(0).float()
        mo = torch.tensor(agent.module_states).unsqueeze(0).float()
        
        credits_list = agent.tdca.forward(gs, mo)
        credits_np = [c.squeeze(0).detach().numpy() for c in credits_list]
        
        print(f"\nStep {step}:")
        for i, c in enumerate(credits_np):
            print(f"  Module {i} credit: mean={c.mean():.6f}, std={c.std():.6f}, norm={np.linalg.norm(c):.6f}")
        
        # Now step
        result = agent.step(inputs, rewards)
        
        # Check logits delta
        if step == 0:
            prev_logits = agent.pac_bus.routing_logits.copy()
        else:
            logit_delta = np.linalg.norm(agent.pac_bus.routing_logits - prev_logits)
            rw_delta = np.linalg.norm(agent.pac_bus.routing_weights - prev_rw)
            print(f"  ||logits delta||: {logit_delta:.6f}")
            print(f"  ||rw delta||: {rw_delta:.6f}")
            prev_logits = agent.pac_bus.routing_logits.copy()
            prev_rw = agent.pac_bus.routing_weights.copy()


if __name__ == '__main__':
    debug_credits()