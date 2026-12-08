#!/usr/bin/env python3
"""
record_015 section 3 (reproducible): measure step() latency vs step count.

Before the PACTree fix, step() cost grew with accumulated delta history because
PACTreeNode.get_state() replayed every retained delta (O(T)) and put_delta()
never evicted. This script measures the same thing so the table in
record_015.md is backed by a committed script.

Run: /usr/bin/python3 04_validation/measure_step_scaling.py
"""

import time
import numpy as np
import sys
sys.path.insert(0, '/Users/pavankottu/conserved_field_agent')

from conserved_field_agent.pac_tdca import PACConfig, PAC_TDCA_Integration

N_STEPS = 5000
CHECKPOINTS = [1, 50, 100, 200, 400, 800, 1200, 2000, 3000, 5000]
DIM = 32
NMOD = 4


def main():
    cfg = PACConfig(n_modules=NMOD, module_dim=DIM, seed=0,
                    conservation_mode="flux", routing_mode="none")
    agent = PAC_TDCA_Integration(cfg)
    rng = np.random.default_rng(0)

    print("=" * 74)
    print(f"step() scaling | {N_STEPS} steps | n_modules={NMOD} dim={DIM}")
    print("=" * 74)
    print(f"{'step':>6} {'step_ms':>10} {'retained_deltas':>16} {'total_deltas':>13}")
    print("-" * 74)

    samples = {}
    for i in range(1, N_STEPS + 1):
        inputs = [rng.standard_normal(DIM) for _ in range(NMOD)]
        t0 = time.perf_counter()
        agent.step(inputs, np.full(NMOD, -0.5))
        dt_ms = (time.perf_counter() - t0) * 1000.0
        if i in CHECKPOINTS:
            samples[i] = dt_ms
            print(f"{i:>6} {dt_ms:>10.3f} {len(agent.pactree.deltas):>16} "
                  f"{agent.pactree.total_deltas:>13}")

    print("-" * 74)
    print(f"retained deltas after {N_STEPS} steps: {len(agent.pactree.deltas)} "
          f"(bounded by max_history={agent.pactree.max_history})")
    print(f"total deltas applied: {agent.pactree.total_deltas} (unbounded counter, O(1) memory)")

    first = samples.get(100, float('nan'))
    last = samples.get(N_STEPS, float('nan'))
    if first and last and first == first and last == last:
        print(f"\nstep100={first:.3f}ms  step{N_STEPS}={last:.3f}ms  "
              f"ratio={last/first:.2f}x")
        print("EXPECTATION: ratio should be ~O(1) (< 3x), not growing with step count.")
    print("=" * 74)


if __name__ == '__main__':
    main()
