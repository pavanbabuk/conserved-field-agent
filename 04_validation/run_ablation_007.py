#!/usr/bin/env python3
"""
04_validation/run_ablation_007.py
Final validation: Condition A (No TDCA) vs B (TDCA Wired) with projection OFF.
Strict pass criterion: B must beat A on final-25 mean reward across all 3 seeds.
"""

import numpy as np
import sys
import os
import torch
sys.path.insert(0, '/Users/pavankottu/conserved_field_agent')

from conserved_field_agent.pac_tdca import PACConfig, PAC_TDCA_Integration


def run_final_ablation(seeds, n_steps=200):
    results = {}

    for seed in seeds:
        np.random.seed(seed)
        torch.manual_seed(seed)

        for cond_name, credit_lr in [
            ('A_NoTDCA', 0.0),
            ('B_TDCA', 0.01),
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

                a0 = agent.module_states[0]
                dist = np.linalg.norm(a0 - target)
                task_reward = -dist

                pac_residuals.append(result['pac_residual'])
                raw_violations.append(agent.pac_bus.raw_violation())
                rewards_history.append(task_reward)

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
    print("FINAL VALIDATION: Condition A (No TDCA) vs B (TDCA Wired)")
    print("enforce_projection=False, 200 steps × 3 seeds")
    print("="*70)

    results = run_final_ablation(seeds, n_steps=n_steps)

    # Print per-seed
    for seed in seeds:
        print(f"\nSeed {seed}:")
        for cond in ['A_NoTDCA', 'B_TDCA']:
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
    print("FINAL SUMMARY: Final 25-step mean reward")
    print("="*70)
    print(f"{'Seed':<8} {'A (lr=0.0)':<14} {'B (lr=0.01)':<14} {'Diff (B-A)':<12} {'Pass?':<8}")
    print("-"*60)
    pass_all = True
    for s in seeds:
        ra = results[f'seed{s}_A_NoTDCA']['final_25_mean']
        rb = results[f'seed{s}_B_TDCA']['final_25_mean']
        diff = rb - ra
        pass_flag = "✓" if diff > 0 else "✗"
        if diff <= 0:
            pass_all = False
        print(f"{s:<8} {ra:<14.4f} {rb:<14.4f} {diff:<12.4f} {pass_flag:<8}")

    print()
    print("="*70)
    if pass_all:
        print("✅ PASS CRITERION MET: Condition B beats Condition A across ALL 3 seeds")
        print("   → TDCA credit wiring improves task reward when projection is disabled")
    else:
        print("❌ PASS CRITERION FAILED: Condition B did not beat Condition A on all seeds")
    print("="*70)

    # Print raw stdout for record
    print("\n--- UNEDITED STDOUT FOR RECORD ---")
    for seed in seeds:
        for cond in ['A_NoTDCA', 'B_TDCA']:
            key = f'seed{seed}_{cond}'
            r = results[key]
            print(f"Seed {seed} {cond}: lr={r['credit_lr']}, init_25={r['initial_25_mean']:.4f}, final_25={r['final_25_mean']:.4f}, cum={r['cum_reward']:.2f}, PAC_res={r['final_pac_residual']:.4f}, raw_viol={r['final_raw_violation']:.4f}")


if __name__ == '__main__':
    main()