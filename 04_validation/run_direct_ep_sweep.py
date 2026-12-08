#!/usr/bin/env python3
"""
Direct EP penalty sign/step-size sweep (seed 42 only, 50 steps, enforce_projection=False).
Tests penalty learning rates [1e-3, 1e-2, 1e-1, 1e0] with both + and - update signs.
Logs step-1 vs step-50 raw_violation for each.

FIXED:
1. Reset RNG seed (numpy + torch) at start of each row for identical Step 1
2. Apply penalty to routing_weights (persistent state) so update persists across steps
3. Use multiple iterations per step to match enforce_conservation's 10 iterations
"""

import numpy as np
import sys
import os
import torch
sys.path.insert(0, '/Users/pavankottu/conserved_field_agent')

from conserved_field_agent.pac_tdca import PACConfig, PAC_TDCA_Integration


def run_direct_ep_with_penalty(seed, penalty_lr, penalty_sign):
    """
    Run one Direct EP sweep condition with explicit conservation penalty.
    penalty_sign: +1 means adding gradient (increasing violation), -1 means subtracting (decreasing)
    """
    # Reset RNG for identical Step 1 across all rows
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    cfg = PACConfig(n_modules=4, module_dim=32)
    cfg.enforce_projection = False
    
    agent = PAC_TDCA_Integration(cfg)
    agent.config.enforce_projection = False
    agent.tdca = None
    agent.pgt_trainer = None
    
    raw_violations = []
    
    for step in range(50):
        inputs = [np.random.randn(cfg.module_dim) for _ in range(cfg.n_modules)]
        rewards = np.zeros(cfg.n_modules)
        rewards[0] = 1.0
        
        # Standard step
        result = agent.step(inputs, rewards)
        rv = agent.pac_bus.raw_violation()
        raw_violations.append(rv)
        
        # Apply Direct EP penalty gradient update to routing_weights (persistent state)
        # Match enforce_conservation: 10 iterations per step, lr=0.01
        for _ in range(10):  # Match enforce_conservation's fixed-point iterations
            violation_vec = agent.pac_bus.potential.sum(axis=0) - agent.pac_bus.actualization.sum(axis=0)
            violation_norm = np.linalg.norm(violation_vec)
            
            if violation_norm > 1e-12:
                # Apply penalty to routing_weights (persistent across steps)
                # gradient = violation_vec * actualization_j (from chain rule)
                for i in range(cfg.n_modules):
                    for j in range(cfg.n_modules):
                        if j != i:
                            gradient = violation_vec * agent.pac_bus.actualization[j] / cfg.n_modules
                            if penalty_sign == -1:
                                agent.pac_bus.routing_weights[j, i, :] -= penalty_lr * gradient
                            else:
                                agent.pac_bus.routing_weights[j, i, :] += penalty_lr * gradient
                
                # Clip routing weights to prevent explosion
                np.clip(agent.pac_bus.routing_weights, -10.0, 10.0, out=agent.pac_bus.routing_weights)
    
    step1 = raw_violations[0]
    step50 = raw_violations[49]
    mean_rv = float(np.mean(raw_violations))
    max_rv = float(np.max(raw_violations))
    
    return {
        'step_1': step1,
        'step_50': step50,
        'mean': mean_rv,
        'max': max_rv
    }


def main():
    seed = 42
    lrs = [1e-3, 1e-2, 1e-1, 1e0]  # Higher LRs to match enforce_conservation scale
    signs = [+1, -1]  # +1 = add gradient, -1 = subtract gradient
    
    print(f"Direct EP Penalty Sweep (Seed {seed}, 50 steps, enforce_projection=False)")
    print(f"{'='*80}")
    print(f"{'Sign':<6} {'LR':<10} {'Step 1':>12} {'Step 50':>12} {'Mean':>12} {'Max':>12}")
    print(f"{'-'*80}")
    
    step1_values = []
    step50_values = []
    
    for sign in signs:
        for lr in lrs:
            result = run_direct_ep_with_penalty(seed, lr, sign)
            sign_str = '+' if sign == +1 else '-'
            print(f"{sign_str:<6} {lr:<10.0e} {result['step_1']:>12.2e} {result['step_50']:>12.2e} {result['mean']:>12.2e} {result['max']:>12.2e}")
            step1_values.append(result['step_1'])
            step50_values.append(result['step_50'])
    
    print(f"{'='*80}")
    print("Key check: Step 1 must be identical across all rows (same seed)")
    print(f"Step 1 values: {['{:.2e}'.format(v) for v in step1_values]}")
    print(f"Step 50 values: {['{:.2e}'.format(v) for v in step50_values]}")
    print()
    print("Interpretation:")
    print("  Sign -1 (subtract gradient) should DECREASE violation if variable alignment is correct")
    print("  Sign +1 (add gradient) should INCREASE violation if variable alignment is correct")
    print("  If sign=-1 drives step-50 toward 0 at appropriate LR -> penalty works")
    print("  If sign=+1 drives step-50 away from 0 -> gradient sign is correct")


if __name__ == '__main__':
    main()