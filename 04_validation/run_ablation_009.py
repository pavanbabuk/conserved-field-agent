#!/usr/bin/env python3
"""
1000-step 5-way flux ablation with TDCA baseline and REINFORCE baseline.

Run: /usr/bin/python3 04_validation/run_ablation_009.py
"""

import numpy as np
import sys
import os
import torch
sys.path.insert(0, '/Users/pavankottu/conserved_field_agent')

from conserved_field_agent.pac_tdca import PACConfig, PAC_TDCA_Integration


def run_condition(cfg, credit_lr, n_steps, seed, name):
    """Run one condition (no TDCA, TDCA wired, or REINFORCE) for n_steps.

    CRITICAL FIX: Set cfg.credit_lr = credit_lr so that agent.step() uses
    the passed credit_lr value instead of the default 0.01. Without this,
    the credit_lr parameter is accepted but ignored, and both No TDCA and
    TDCA Wired conditions use the default credit_lr=0.01, making them
    identical.
    """
    np.random.seed(seed)
    torch.manual_seed(seed)

    # Set the credit_lr on the config so agent.step() uses the passed value
    cfg.credit_lr = credit_lr

    agent = PAC_TDCA_Integration(cfg)
    agent.config.conservation_mode = "flux"
    agent.pac_bus.project_routing_weights_flux()

    rewards = []
    flux_violations = []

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

        # Step (this applies TDCA credits if credit_lr > 0, or no update if credit_lr = 0)
        result = agent.step(inputs, np.zeros(cfg.n_modules))

        # Track flux violation after projection
        agent.pac_bus.project_routing_weights_flux()
        fw = agent.pac_bus.flux_violation()
        flux_violations.append(float(fw))

        # Compute task reward from module state distance
        a0 = agent.module_states[0]
        dist = np.linalg.norm(a0 - target)
        task_reward = -dist
        rewards.append(task_reward)

    # Compute metrics
    final_25_mean = np.mean(rewards[-25:])
    init_25_mean = np.mean(rewards[:25])
    cum_reward = np.sum(rewards)
    max_flux_violation = max(flux_violations)

    # Also compute mean rewards for early (1-50) and late (951-1000) periods
    early_50_mean = np.mean(rewards[:50])
    late_951_1000_mean = np.mean(rewards[950:1000]) if n_steps >= 1000 else np.nan

    return {
        'name': name,
        'seed': seed,
        'init_25_mean': init_25_mean,
        'final_25_mean': final_25_mean,
        'early_50_mean': early_50_mean,
        'late_951_1000_mean': late_951_1000_mean,
        'cum_reward': cum_reward,
        'max_flux_violation': max_flux_violation,
        'rewards': rewards,
    }


def run_tdca_condition(cfg, credit_lr, n_steps, seed):
    """Run TDCA wired condition."""
    return run_condition(cfg, credit_lr, n_steps, seed, "TDCA Wired")


def run_no_tdca_condition(cfg, n_steps, seed):
    """Run no-TDCA condition."""
    return run_condition(cfg, 0.0, n_steps, seed, "No TDCA")


def run_reinforce_condition(cfg, n_steps, seed):
    """Run REINFORCE baseline.

    CRITICAL FIX: After each step's credit update, we MUST write the updated
    logits back to agent.pac_bus.routing_logits so that subsequent agent.step() 
    calls use the REINFORCE-updated logits. Without this, the REINFORCE updates
    are discarded and the condition is identical to No TDCA.
    """
    np.random.seed(seed)
    torch.manual_seed(seed)

    agent = PAC_TDCA_Integration(cfg)
    agent.config.conservation_mode = "flux"
    agent.pac_bus.project_routing_weights_flux()

    # Initialize EMA and logits tracking
    reward_ema = 0.0
    reward_decay = 0.99
    reinforce_lr = -0.01  # Learning rate for logits update (negative sign per sign check)

    rewards = []
    flux_violations = []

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

        # Step
        result = agent.step(inputs, np.zeros(cfg.n_modules))

        # Track flux violation
        agent.pac_bus.project_routing_weights_flux()
        fw = agent.pac_bus.flux_violation()
        flux_violations.append(float(fw))

        # Compute reward
        a0 = agent.module_states[0]
        target_norm = np.linalg.norm(target)
        dist = np.linalg.norm(a0 - target)
        task_reward = -dist

        # Update EMA
        reward_ema = reward_decay * reward_ema + (1 - reward_decay) * task_reward

        # REINFORCE update: modify routing logits based on (reward - EMA) * activity_trace
        # CRITICAL: Write updated logits back to agent.pac_bus.routing_logits
        # so that subsequent agent.step() calls use the REINFORCE-updated logits.
        with torch.no_grad():
            # Get current logits from the agent
            current_logits = agent.pac_bus.routing_logits.copy()

            # Compute credit: (reward - EMA)
            credit = task_reward - reward_ema

            # Update logits: credit * activity_trace modulated by lr
            # AXIS FIX: logits shape is [dest, src, dim] = [n_modules, n_modules, module_dim]
            # Credit update: logits[i, j, dim] += credit_lr * 10.0 * credit * module_state[j, dim]
            # But we use a simpler approach: credit * activity_trace modulated
            for j in range(cfg.n_modules):
                for dim in range(cfg.module_dim):
                    # Activity: module state magnitude at dimension dim
                    activity = abs(a0[dim]) if dim < len(a0) else 0.0
                    logits_update = credit * activity * reinforce_lr
                    current_logits[0, j, dim] += logits_update  # logits[dst=0, src=j, dim]

            # Write updated logits back to the agent
            agent.pac_bus.routing_logits[:] = current_logits

            # Renormalize via project_routing_weights_flux to maintain column-stochastic property
            # This will apply softmax and post-renormalization, producing new routing_weights
            agent.pac_bus.project_routing_weights_flux()

        rewards.append(task_reward)

    final_25_mean = np.mean(rewards[-25:])
    init_25_mean = np.mean(rewards[:25])
    cum_reward = np.sum(rewards)
    max_flux_violation = max(flux_violations)

    # Also compute mean rewards for early (1-50) and late (951-1000) periods
    early_50_mean = np.mean(rewards[:50])
    late_951_1000_mean = np.mean(rewards[950:1000]) if n_steps >= 1000 else np.nan

    return {
        'name': "REINFORCE Baseline",
        'seed': seed,
        'init_25_mean': init_25_mean,
        'final_25_mean': final_25_mean,
        'early_50_mean': early_50_mean,
        'late_951_1000_mean': late_951_1000_mean,
        'cum_reward': cum_reward,
        'max_flux_violation': max_flux_violation,
        'rewards': rewards,
    }


def main():
    cfg = PACConfig(
        n_modules=4,
        module_dim=64,
        enforce_projection=False,
        conservation_mode="flux"
    )

    seeds = [42, 123, 999, 7, 2026]
    n_steps = 1000

    print("=" * 70)
    print("1000-STEP 5-WAY FLUX ABLATION")
    print("Conditions: No TDCA | TDCA Wired (credit_lr=0.01) | REINFORCE Baseline")
    print("Seeds: 42, 123, 999, 7, 2026")
    print("=" * 70)

    all_results = []

    for seed in seeds:
        print(f"\n--- Seed {seed} ---")

        # Condition A: No TDCA
        res_a = run_condition(cfg, 0.0, n_steps, seed, "No TDCA")
        all_results.append(('No TDCA', res_a))
        print(f"  No TDCA: init_25={res_a['init_25_mean']:.4f}, final_25={res_a['final_25_mean']:.4f}, "
              f"cum={res_a['cum_reward']:.1f}, max_flux={res_a['max_flux_violation']:.0e}")

        # Condition B: TDCA Wired
        res_b = run_condition(cfg, 0.01, n_steps, seed, "TDCA Wired")
        all_results.append(('TDCA Wired', res_b))
        print(f"  TDCA Wired: init_25={res_b['init_25_mean']:.4f}, final_25={res_b['final_25_mean']:.4f}, "
              f"cum={res_b['cum_reward']:.1f}, max_flux={res_b['max_flux_violation']:.0e}")

        # Condition C: REINFORCE Baseline
        res_c = run_reinforce_condition(cfg, n_steps, seed)
        all_results.append(('REINFORCE Baseline', res_c))
        print(f"  REINFORCE: init_25={res_c['init_25_mean']:.4f}, final_25={res_c['final_25_mean']:.4f}, "
              f"cum={res_c['cum_reward']:.1f}, max_flux={res_c['max_flux_violation']:.0e}")

    # Print summary table
    print("=" * 70)
    print("SUMMARY TABLE (mean ± std across 5 seeds)")
    print("=" * 70)

    conditions = ["No TDCA", "TDCA Wired", "REINFORCE Baseline"]
    metrics = ['init_25_mean', 'final_25_mean', 'early_50_mean', 'late_951_1000_mean', 'cum_reward', 'max_flux_violation']

    for cond_name in conditions:
        cond_results = [r for name, r in all_results if name == cond_name]
        print(f"\n{cond_name}:")
        for metric in metrics:
            values = [r[metric] for r in cond_results]
            mean = np.mean(values)
            std = np.std(values)
            print(f"  {metric}: {mean:.4f} ± {std:.4f}")

    # Win counts (paired seeds, out of 5)
    # Extract per-condition cum_rewards in seed order
    # all_results = [('No TDCA', res_a), ('TDCA Wired', res_b), ('REINFORCE Baseline', res_c), ...]
    # for each seed, the 3 results are at indices seed*3, seed*3+1, seed*3+2
    no_tdca_cum = [r[1]['cum_reward'] for r in all_results if r[0] == 'No TDCA']
    tdca_cum = [r[1]['cum_reward'] for r in all_results if r[0] == 'TDCA Wired']
    rf_cum = [r[1]['cum_reward'] for r in all_results if r[0] == 'REINFORCE Baseline']

    # Paired seed comparison (1-to-1, out of 5)
    b_beats_a = sum(1 for i in range(5) if tdca_cum[i] > no_tdca_cum[i])
    c_beats_a = sum(1 for i in range(5) if rf_cum[i] > no_tdca_cum[i])
    b_beats_c = sum(1 for i in range(5) if tdca_cum[i] > rf_cum[i])

    print(f"\nWin counts (paired seeds, out of 5):")
    print(f"  B > A (TDCA beats no-TDCA): {b_beats_a}/5 seeds")
    print(f"  C > A (REINFORCE beats no-TDCA): {c_beats_a}/5 seeds")
    print(f"  B > C (TDCA beats REINFORCE): {b_beats_c}/5 seeds")

    # Decision rule
    print("\nDecision rule:")
    if b_beats_a >= 4 and abs(tdca_cum[0] - no_tdca_cum[0]) > 0.1:
        print("  → TDCA works once warmed up; proceed to package/paper updates")
    elif c_beats_a >= 4 and abs(rf_cum[0] - no_tdca_cum[0]) > 1.0:
        print("  → Flux conservation works, but TDCA should be replaced")
    else:
        print("  → Inconclusive; further analysis needed")


if __name__ == '__main__':
    main()
