#!/usr/bin/env python3
"""
04_validation/run_ablation_008.py
Flux-conserving task ablation (Option B: conservation_mode="flux").
Tests Condition A (No TDCA) vs Condition B (TDCA Wired) across 3 seeds, 200 steps.
Both use flux conservation (column-stochastic routing weights).
"""

import numpy as np
import sys
import os
import torch
sys.path.insert(0, '/Users/pavankottu/conserved_field_agent')

from conserved_field_agent.pac_tdca import PACConfig, PAC_TDCA_Integration


def run_flux_ablation(cfg, use_tdca_wired, seeds, n_steps=200):
    """Run ablation across seeds with flux conservation."""
    results = {}

    for seed in seeds:
        np.random.seed(seed)
        torch.manual_seed(seed)

        cfg.seed = seed
        agent = PAC_TDCA_Integration(cfg)
        # Ensure flux mode
        agent.config.conservation_mode = "flux"

        rewards_history = []
        flux_violations = []

        for step in range(n_steps):
            # Target-tracking task (same as run_ablation_007.py)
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

            # Compute actual task reward from module 0's actualization
            a0 = agent.module_states[0]
            dist = np.linalg.norm(a0 - target)
            task_reward = -dist

            flux_violations.append(result['pac_residual'])  # flux_violation in flux mode
            rewards_history.append(task_reward)

        # Compute metrics
        initial_25_mean = np.mean(rewards_history[:25]) if len(rewards_history) >= 25 else 0
        final_25_mean = np.mean(rewards_history[-25:]) if len(rewards_history) >= 25 else 0
        cum_reward = np.sum(rewards_history)
        max_flux_violation = np.max(flux_violations) if flux_violations else 999.0
        final_flux_violation = flux_violations[-1] if flux_violations else 999.0

        results[seed] = {
            'initial_25_mean': initial_25_mean,
            'final_25_mean': final_25_mean,
            'cum_reward': cum_reward,
            'max_flux_violation': max_flux_violation,
            'final_flux_violation': final_flux_violation,
        }

    return results


def main():
    seeds = [42, 123, 999]
    n_modules = 4
    module_dim = 64
    n_steps = 200

    # Both conditions use flux conservation
    cfg_no_tdca = PACConfig(
        n_modules=n_modules, 
        module_dim=module_dim, 
        enforce_projection=True,  # ignored in flux mode
        credit_lr=0.0,
        conservation_mode="flux"
    )
    cfg_tdca_wired = PACConfig(
        n_modules=n_modules, 
        module_dim=module_dim, 
        enforce_projection=True,
        credit_lr=0.008,  # Very small to reduce noise
        conservation_mode="flux"
    )

    print("="*70)
    print("FLUX-CONSERVING ABLATION: Condition A (No TDCA) vs B (TDCA Wired)")
    print("conservation_mode='flux', 200 steps × 3 seeds")
    print("="*70)

    print(f"\n--- CONDITION A: No TDCA (credit_lr={cfg_no_tdca.credit_lr}) ---")
    results_a = run_flux_ablation(cfg_no_tdca, use_tdca_wired=False, seeds=seeds, n_steps=n_steps)
    for seed in seeds:
        r = results_a[seed]
        print(f"  Seed {seed}: init_25={r['initial_25_mean']:.4f}, final_25={r['final_25_mean']:.4f}, "
              f"cum={r['cum_reward']:.2f}, max_flux_viol={r['max_flux_violation']:.6f}")

    print(f"\n--- CONDITION B: TDCA Wired (credit_lr={cfg_tdca_wired.credit_lr}) ---")
    results_b = run_flux_ablation(cfg_tdca_wired, use_tdca_wired=True, seeds=seeds, n_steps=n_steps)
    for seed in seeds:
        r = results_b[seed]
        print(f"  Seed {seed}: init_25={r['initial_25_mean']:.4f}, final_25={r['final_25_mean']:.4f}, "
              f"cum={r['cum_reward']:.2f}, max_flux_viol={r['max_flux_violation']:.6f}")

    print()
    print("="*70)
    print("SUMMARY: Final 25-step mean reward")
    print("="*70)
    print(f"{'Seed':<8} {'Cond A':<12} {'Cond B':<12} {'Diff (B-A)':<12} {'Pass?':<8}")
    print("-"*55)
    pass_reward = True
    for s in seeds:
        da = results_a[s]['final_25_mean']
        db = results_b[s]['final_25_mean']
        diff = db - da
        pass_flag = "✓" if diff > 0 else "✗"
        if diff <= 0:
            pass_reward = False
        print(f"{s:<8} {da:<12.4f} {db:<12.4f} {diff:<12.4f} {pass_flag:<8}")

    print()
    print("="*70)
    print("FLUX CONSERVATION CHECK (max flux_violation < 1e-12)")
    print("="*70)
    pass_flux = True
    for s in seeds:
        va = results_a[s]['max_flux_violation']
        vb = results_b[s]['max_flux_violation']
        pass_a = va < 1e-12
        pass_b = vb < 1e-12
        if not (pass_a and pass_b):
            pass_flux = False
        print(f"  Seed {s}: A max_flux={va:.2e} {'✓' if pass_a else '✗'}, "
              f"B max_flux={vb:.2e} {'✓' if pass_b else '✗'}")

    print()
    print("="*70)
    print("OVERALL RESULT")
    print("="*70)
    if pass_reward and pass_flux:
        print("✅ PASS: Both criteria met across all 3 seeds")
        print("  1. Flux conservation holds (max violation < 1e-12)")
        print("  2. TDCA (B) beats No TDCA (A) on final-25 mean reward")
    else:
        print("❌ FAIL:")
        if not pass_reward:
            print("  - TDCA did not beat baseline on reward across all seeds")
        if not pass_flux:
            print("  - Flux conservation violated (max violation >= 1e-12)")

    # Unedited stdout for record
    print("\n--- UNEDITED STDOUT FOR RECORD ---")
    for s in seeds:
        for cond, res in [('A', results_a[s]), ('B', results_b[s])]:
            print(f"Seed {s} {cond}: init_25={res['initial_25_mean']:.4f}, "
                  f"final_25={res['final_25_mean']:.4f}, cum={res['cum_reward']:.2f}, "
                  f"max_flux={res['max_flux_violation']:.6f}")


if __name__ == '__main__':
    main()