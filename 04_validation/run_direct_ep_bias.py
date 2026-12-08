#!/usr/bin/env python3
"""
Try applying penalty to a persistent potential bias that accumulates.
"""

import numpy as np
import sys
import os
import torch
sys.path.insert(0, '/Users/pavankottu/conserved_field_agent')

from conserved_field_agent.pac_tdca import PACConfig, PAC_TDCA_Integration


def run_direct_ep_bias_penalty(seed, penalty_lr, penalty_sign):
    """
    Run Direct EP with penalty applied to a persistent potential bias.
    The bias accumulates the gradient each step and is added to potential computation.
    """
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    cfg = PACConfig(n_modules=4, module_dim=32)
    cfg.enforce_projection = False
    
    agent = PAC_TDCA_Integration(cfg)
    agent.config.enforce_projection = False
    agent.tdca = None
    agent.pgt_trainer = None
    
    # Add a persistent bias term
    agent.pac_bus.potential_bias = np.zeros((cfg.n_modules, cfg.module_dim))
    
    raw_violations = []
    
    for step in range(50):
        inputs = [np.random.randn(cfg.module_dim) for _ in range(cfg.n_modules)]
        rewards = np.zeros(cfg.n_modules)
        rewards[0] = 1.0
        
        # Standard step - compute potential WITH bias
        for i in range(cfg.n_modules):
            # Add bias to the input
            biased_input = inputs[i] + agent.pac_bus.potential_bias[i]
            routed = np.sum(agent.pac_bus.routing_weights[:, i, :] * agent.pac_bus.actualization, axis=0)
            agent.pac_bus.potential[i] = biased_input + routed
        
        # Module processing
        for i in range(cfg.n_modules):
            agent.module_states[i] = np.tanh(agent.pac_bus.potential[i])
            agent.pac_bus.compute_actualization(i, agent.module_states[i])
        
        rv = agent.pac_bus.raw_violation()
        raw_violations.append(rv)
        
        # Apply penalty gradient
        violation_vec = agent.pac_bus.potential.sum(axis=0) - agent.pac_bus.actualization.sum(axis=0)
        violation_norm = np.linalg.norm(violation_vec)
        
        if violation_norm > 1e-12:
            # Update potential bias (persistent across steps)
            # gradient = violation_vec / n_modules (we want to reduce the sum difference)
            if penalty_sign == -1:
                # Subtract gradient (minimize violation)
                bias_adjustment = -penalty_lr * violation_vec / cfg.n_modules
            else:
                # Add gradient (maximize violation)
                bias_adjustment = +penalty_lr * violation_vec / cfg.n_modules
            
            agent.pac_bus.potential_bias += bias_adjustment
        
        # Re-derive actualization from the updated potential (so the update persists into next step)
        # But actualization will be recomputed from scratch next step...
        # Instead, we just keep the bias accumulated
    
    step1 = raw_violations[0]
    step50 = raw_violations[49]
    mean_rv = float(np.mean(raw_violations))
    max_rv = float(np.max(raw_violations))
    
    return {
        'step_1': step1,
        'step_50': step50,
        'mean': mean_rv,
        'max': max_rv,
        'violations': raw_violations
    }


def main():
    seed = 42
    lrs = [1e-4, 1e-3, 1e-2]
    signs = [-1, +1]  # -1 = subtract gradient (minimize), +1 = add gradient (maximize)
    
    print(f"Direct EP Bias Penalty Sweep (Seed {seed}, 50 steps, enforce_projection=False)")
    print(f"{'='*80}")
    print(f"{'Sign':<6} {'LR':<10} {'Step 1':>12} {'Step 50':>12} {'Mean':>12} {'Max':>12}")
    print(f"{'-'*80}")
    
    step1_values = []
    step50_values = []
    
    for sign in signs:
        for lr in lrs:
            result = run_direct_ep_bias_penalty(seed, lr, sign)
            sign_str = '-' if sign == -1 else '+'
            print(f"{sign_str:<6} {lr:<10.0e} {result['step_1']:>12.2e} {result['step_50']:>12.2e} {result['mean']:>12.2e} {result['max']:>12.2e}")
            step1_values.append(result['step_1'])
            step50_values.append(result['step_50'])
    
    print(f"{'='*80}")
    print("Key check: Step 1 must be identical across all rows (same seed)")
    print(f"Step 1 values: {['{:.2e}'.format(v) for v in step1_values]}")
    print(f"Step 50 values: {['{:.2e}'.format(v) for v in step50_values]}")
    print()


if __name__ == '__main__':
    main()