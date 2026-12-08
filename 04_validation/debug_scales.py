#!/usr/bin/env python3
"""
Debug: Check module state scale and credit scale.
"""

import numpy as np
import sys
import os
import torch
sys.path.insert(0, '/Users/pavankottu/conserved_field_agent')

from conserved_field_agent.pac_tdca import PACConfig, PAC_TDCA_Integration


def debug_scales(seed=42, n_steps=3):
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
    agent.pac_bus.project_routing_weights_flux()

    print(f"Module state scale: mean={np.mean(np.abs(agent.module_states)):.4f}, std={np.std(agent.module_states):.4f}")
    print(f"Module state norm per module: {[np.linalg.norm(s) for s in agent.module_states]}")
    
    # Check target scale
    target_phase = seed % 50 / 50.0 * np.pi
    target = np.array([np.cos(target_phase), np.sin(target_phase)] + [0.0] * (cfg.module_dim - 2))
    print(f"Target norm: {np.linalg.norm(target):.4f}")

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
        
        gs = torch.tensor(agent.global_state).unsqueeze(0).float()
        mo = torch.tensor(agent.module_states).unsqueeze(0).float()
        
        credits_list = agent.tdca.forward(gs, mo)
        credits_np = [c.squeeze(0).detach().numpy() for c in credits_list]
        
        print(f"\nStep {step}:")
        for i, c in enumerate(credits_np):
            print(f"  Module {i} credit mean={c.mean():.6f}, std={c.std():.6f}, norm={np.linalg.norm(c):.6f}")
        
        # Also check target vs actual
        result = agent.step(inputs, rewards)
        a0 = agent.module_states[0]
        dist = np.linalg.norm(a0 - target)
        print(f"  Task distance: {dist:.4f}, task reward: {-dist:.4f}")


if __name__ == '__main__':
    debug_scales()