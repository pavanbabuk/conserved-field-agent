#!/usr/bin/env python3
"""
record_014: 5-seed checkpoint-resume verification (v0.3.0 Track 1).

For each seed: run continuous 1000 steps (Agent A) vs 500 steps -> save ->
load -> 500 more (Agent B), feeding BOTH from an identically-seeded input
stream that is continued across the save/load boundary.

Reports max_state_diff, max_logit_diff, max_flux_violation, and reward equality.

Run: /usr/bin/python3 04_validation/run_checkpoint_verify_014.py
"""

import tempfile
import numpy as np
import sys
from pathlib import Path
sys.path.insert(0, '/Users/pavankottu/conserved_field_agent')

from conserved_field_agent.pac_tdca import PACConfig, PAC_TDCA_Integration

SEEDS = [42, 123, 999, 7, 2026]
N_TOTAL = 1000
N_HALF = 500
NMOD, DIM = 4, 64


def drive(agent, n_steps, rng):
    flux = 0.0
    rewards = []
    for _ in range(n_steps):
        inputs = [rng.standard_normal(agent.config.module_dim) for _ in range(NMOD)]
        r = -float(np.linalg.norm(agent.module_states[0]))
        agent.step(inputs, np.full(NMOD, r))
        flux = max(flux, agent.pac_bus.flux_violation())
        rewards.append(r)
    return flux, rewards


def make(seed):
    return PAC_TDCA_Integration(PACConfig(n_modules=NMOD, module_dim=DIM, seed=seed))


def main():
    print("=" * 88)
    print("record_014 CHECKPOINT RESUME VERIFICATION (5 seeds, 1000 steps)")
    print(f"continuous 1000  vs  500 -> save -> load -> 500 | n_modules={NMOD} dim={DIM}")
    print("=" * 88)

    all_ok = True
    with tempfile.TemporaryDirectory() as td:
        print(f"{'seed':>6} {'state_diff':>12} {'logit_diff':>12} "
              f"{'flux_A':>9} {'flux_B':>9} {'reward_eq':>10} {'steps':>11} {'ok':>4}")
        print("-" * 88)

        for seed in SEEDS:
            # A: continuous
            a = make(seed)
            rng_a = np.random.default_rng(1000 + seed)
            flux_a, rew_a = drive(a, N_TOTAL, rng_a)

            # B: split at 500, checkpoint, resume
            b = make(seed)
            rng_b = np.random.default_rng(1000 + seed)
            _, rew_b1 = drive(b, N_HALF, rng_b)
            ckpt = b.save(Path(td) / f"ck_{seed}.npz")
            b2 = PAC_TDCA_Integration.load(ckpt)
            flux_b2, rew_b2 = drive(b2, N_HALF, rng_b)

            state_diff = float(np.max(np.abs(a.module_states - b2.module_states)))
            logit_diff = float(np.max(np.abs(a.pac_bus.routing_logits - b2.pac_bus.routing_logits)))
            flux_b = max(flux_b2, 0.0)
            reward_eq = bool(np.array_equal(np.asarray(rew_a[N_HALF:]),
                                            np.asarray(rew_b2)))
            steps_ok = (a.step_count == b2.step_count == N_TOTAL)
            ok = (state_diff <= 1e-15 and logit_diff <= 1e-15
                  and flux_a <= 1e-12 and flux_b <= 1e-12
                  and reward_eq and steps_ok)
            all_ok &= ok
            print(f"{seed:>6} {state_diff:>12.3e} {logit_diff:>12.3e} "
                  f"{flux_a:>9.2e} {flux_b:>9.2e} {str(reward_eq):>10} "
                  f"{a.step_count:>5}/{b2.step_count:<5} {'Y' if ok else 'n':>4}")

        print("-" * 88)
        print(f"checkpoints written under a temp dir (auto-removed): {len(SEEDS)}")
        print(f"ALL_SEEDS_PASS={all_ok}")
        print("=" * 88)

    # Determinism cross-check: same seed twice, independent instances
    print("\nDeterminism: seed=42 twice, 200 steps, independent input streams")
    d1, d2 = make(42), make(42)
    r1 = np.random.default_rng(777)
    r2 = np.random.default_rng(777)
    drive(d1, 200, r1)
    drive(d2, 200, r2)
    dd = float(np.max(np.abs(d1.module_states - d2.module_states)))
    print(f"  same-seed max_state_diff = {dd:.3e} (must be 0.0)")

    d3 = make(43)
    drive(d3, 200, np.random.default_rng(777))
    dd3 = float(np.max(np.abs(d1.module_states - d3.module_states)))
    print(f"  seed42-vs-43 max_state_diff = {dd3:.3e} (must be > 1e-6)")
    print("=" * 88)
    return 0 if all_ok and dd == 0.0 and dd3 > 1e-6 else 1


if __name__ == '__main__':
    sys.exit(main())
