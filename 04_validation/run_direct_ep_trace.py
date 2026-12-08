#!/usr/bin/env python3
"""
Direct EP penalty trace - see violation evolution over 50 steps.
"""

import numpy as np
import sys
import os
import torch
sys.path.insert(0, '/Users/pavankottu/conserved_field_agent')

from conserved_field_agent.pac_tdca import PACConfig, PAC_TDCA_Integration


def run_direct_ep_trace(seed, penalty_lr, penalty_sign):
    """
    Run Direct EP with detailed trace of violation over steps.
    """
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    cfg = PACConfig(n_modules=4, module_dim=32)
    cfg.enforce_projection = False
    
    agent = PAC_TDCA_Integration(cfg)
    agent.config.enforce_projection = False
    agent.tdca = None
    agent.pgt_trainer = None
    
    violations = []
    
    for step in range(50):
        inputs = [np.random.randn(cfg.module_dim) for _ in range(cfg.n_modules)]
        rewards = np.zeros(cfg.n_modules)
        rewards[0] = 1.0
        
        # Standard step
        result = agent.step(inputs, rewards)
        rv = agent.pac_bus.raw_violation()
        violations.append(rv)
        
        # Apply Direct EP penalty gradient update to routing_weights
        for _ in range(10):
            violation_vec = agent.pac_bus.potential.sum(axis=0) - agent.pac_bus.actualization.sum(axis=0)
            violation_norm = np.linalg.norm(violation_vec)
            
            if violation_norm > 1e-12:
                for i in range(cfg.n_modules):
                    for j in range(cfg.n_modules):
                        if j != i:
                            gradient = violation_vec * agent.pac_bus.actualization[j] / cfg.n_modules
                            if penalty_sign == -1:
                                agent.pac_bus.routing_weights[j, i, :] -= penalty_lr * gradient
                            else:
                                agent.pac_bus.routing_weights[j, i, :] += penalty_lr * gradient
                np.clip(agent.pac_bus.routing_weights, -10.0, 10.0, out=agent.pac_bus.routing_weights)
        
        if step % 10 == 0 or step == 49:
            print(f"  Step {step:2d}: violation = {rv:.4f}")
    
    return violations


def main():
    seed = 42
    # Test a few LRs
    lrs = [1e-4, 1e-3, 1e-2, 1e-1]
    signs = [-1, +1]  # -1 = minimize, +1 = maximize
    
    for sign in signs:
        sign_str = '-' if sign == -1 else '+'
        print(f"\nSign {sign_str} (penalty lr = 1e-3):")
        violations = run_direct_ep_trace(seed, 1e-3, sign)
        print(f"  Step 1: {violations[0]:.4f}, Step 50: {violations[49]:.4f}")
        print(f"  Change: {violations[49] - violations[0]:.4f}")


if __name__ == '__main__':
    main()