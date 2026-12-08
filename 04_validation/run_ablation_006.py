#!/usr/bin/env python3
"""
04_validation/run_ablation_006.py
3-way ablation WITHOUT projection (enforce_projection=False).
Tests whether the task is learnable when projection doesn't erase weight changes.
"""

import numpy as np
import sys
import os
import torch
sys.path.insert(0, '/Users/pavankottu/conserved_field_agent')

from conserved_field_agent.pac_tdca import PACConfig, PAC_TDCA_Integration


def run_3way_no_projection(seeds, n_steps=200):
    """Run A/B/C with enforce_projection=False to see if learning occurs."""
    results = {}

    for seed in seeds:
        np.random.seed(seed)
        torch.manual_seed(seed)

        for cond_name, credit_lr in [
            ('A_NoTDCA', 0.0),
            ('B_TDCA', 0.01),
            ('C_RewardMod', 0.1),
        ]:
            cfg = PACConfig(n_modules=4, module_dim=64, enforce_projection=False, credit_lr=credit_lr)
            agent = PAC_TDCA_Integration(cfg)
            agent.config.enforce_projection = False

            rewards_history = []
            pac_residuals = []
            raw_violations = []

            for step in range(n_steps):
                # Target-tracking task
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

                # Record
                pac_residuals.append(result['pac_residual'])
                raw_violations.append(agent.pac_bus.raw_violation())
                rewards_history.append(task_reward)

            # Compute metrics
            initial_25_mean = np.mean(rewards_history[:25]) if len(rewards_history) >= 25 else 0
            final_25_mean = np.mean(rewards_history[-25:]) if len(rewards_history) >= 25 else 0
            cum_reward = np.sum(rewards_history)
            final_pac_res = pac_residuals[-1] if pac_residuals else 999.0
            final_raw_violation = raw_violations[-1] if raw_violations else 999.0

            key = f'seed{seed}_{cond_name}'
            results[key] = {
                'cond': cond_name,
                'credit_lr': credit_lr,
                'initial_25_mean': initial_25_mean,
                'final_25_mean': final_25_mean,
                'cum_reward': cum_reward,
                'final_pac_residual': final_pac_res,
                'final_raw_violation': final_raw_violation,
            }

    return results


def main():
    seeds = [42, 123, 999]
    n_steps = 200

    print("="*70)
    print("3-WAY ABLATION (NO PROJECTION): A vs B vs C")
    print("enforce_projection=False, 200 steps × 3 seeds")
    print("="*70)

    results = run_3way_no_projection(seeds, n_steps=n_steps)

    # Print per-seed
    for seed in seeds:
        print(f"\nSeed {seed}:")
        for cond in ['A_NoTDCA', 'B_TDCA', 'C_RewardMod']:
            key = f'seed{seed}_{cond}'
            r = results[key]
            print(f"  {cond}: lr={r['credit_lr']}, "
                  f"init_25={r['initial_25_mean']:.4f}, "
                  f"final_25={r['final_25_mean']:.4f}, "
                  f"cum={r['cum_reward']:.2f}, "
                  f"PAC_res={r['final_pac_residual']:.4f}, "
                  f"raw_viol={r['final_raw_violation']:.4f}")

    # Summary table
    print("\n" + "="*70)
    print("SUMMARY: Final 25-step mean reward")
    print("="*70)
    print(f"{'Seed':<8} {'A (lr=0.0)':<14} {'B (lr=0.01)':<14} {'C (lr=0.1)':<14}")
    print("-"*55)
    for s in seeds:
        ra = results[f'seed{s}_A_NoTDCA']['final_25_mean']
        rb = results[f'seed{s}_B_TDCA']['final_25_mean']
        rc = results[f'seed{s}_C_RewardMod']['final_25_mean']
        print(f"{s:<8} {ra:<14.4f} {rb:<14.4f} {rc:<14.4f}")

    print("\n" + "="*70)
    print("Analysis: Does removing projection enable learning?")
    print("="*70)


if __name__ == '__main__':
    main()