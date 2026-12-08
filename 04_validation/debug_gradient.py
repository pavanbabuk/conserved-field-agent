#!/usr/bin/env python3
"""
Debug the Direct EP penalty gradient scale.
"""

import numpy as np
import sys
import os
import torch
sys.path.insert(0, '/Users/pavankottu/conserved_field_agent')

from conserved_field_agent.pac_tdca import PACConfig, PAC_TDCA_Integration


def debug_gradient_scale(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    cfg = PACConfig(n_modules=4, module_dim=32)
    cfg.enforce_projection = False
    
    agent = PAC_TDCA_Integration(cfg)
    agent.config.enforce_projection = False
    agent.tdca = None
    agent.pgt_trainer = None
    
    inputs = [np.random.randn(cfg.module_dim) for _ in range(cfg.n_modules)]
    rewards = np.zeros(cfg.n_modules)
    rewards[0] = 1.0
    
    # One step to see the scale
    result = agent.step(inputs, rewards)
    
    print(f"Module_dim: {cfg.module_dim}")
    print(f"N_modules: {cfg.n_modules}")
    print()
    
    print(f"potential shape: {agent.pac_bus.potential.shape}")
    print(f"actualization shape: {agent.pac_bus.actualization.shape}")
    print(f"routing_weights shape: {agent.pac_bus.routing_weights.shape}")
    print()
    
    violation_vec = agent.pac_bus.potential.sum(axis=0) - agent.pac_bus.actualization.sum(axis=0)
    print(f"violation_vec shape: {violation_vec.shape}")
    print(f"violation_vec norm: {np.linalg.norm(violation_vec):.4f}")
    print(f"violation_vec mean abs: {np.mean(np.abs(violation_vec)):.4f}")
    print(f"violation_vec min/max: {violation_vec.min():.4f} / {violation_vec.max():.4f}")
    print()
    
    print(f"actualization[0] shape: {agent.pac_bus.actualization[0].shape}")
    print(f"actualization[0] norm: {np.linalg.norm(agent.pac_bus.actualization[0]):.4f}")
    print(f"actualization[0] mean abs: {np.mean(np.abs(agent.pac_bus.actualization[0])):.4f}")
    print()
    
    # Gradient for one weight
    j = 0
    i = 1
    gradient = violation_vec * agent.pac_bus.actualization[j] / cfg.n_modules
    print(f"Gradient for W[{j},{i},:] shape: {gradient.shape}")
    print(f"Gradient norm: {np.linalg.norm(gradient):.4f}")
    print(f"Gradient mean abs: {np.mean(np.abs(gradient)):.4f}")
    print(f"Gradient min/max: {gradient.min():.4f} / {gradient.max():.4f}")
    print()
    
    # Compare with original enforce_conservation scale
    original_lr = 0.01
    orig_update = original_lr * violation_vec * agent.pac_bus.actualization[j] / cfg.n_modules
    print(f"Original enforce_conservation update (lr=0.01) norm: {np.linalg.norm(orig_update):.4f}")
    print(f"Original update mean abs: {np.mean(np.abs(orig_update)):.4f}")
    print()
    
    # Test my LR
    my_lr = 1e-3
    my_update = my_lr * violation_vec * agent.pac_bus.actualization[j] / cfg.n_modules
    print(f"My update (lr={my_lr}) norm: {np.linalg.norm(my_update):.4f}")
    print(f"My update mean abs: {np.mean(np.abs(my_update)):.4f}")
    print()
    
    # Ratio
    ratio = np.linalg.norm(my_update) / np.linalg.norm(orig_update)
    print(f"Ratio (my/original): {ratio:.4f}")


if __name__ == '__main__':
    debug_gradient_scale()