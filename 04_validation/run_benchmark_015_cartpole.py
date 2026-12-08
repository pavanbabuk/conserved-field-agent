#!/usr/bin/env python3
"""
record_015 Benchmark B: CartPole-v1 control benchmark.

Maps the 4D CartPole observation into PAC_TDCA_Integration module inputs,
reads a module output to pick action 0/1, and feeds the env reward into
agent.step(..., rewards=...).

Paired routing_mode="reinforce" vs routing_mode="none", 10 seeds.
Reports mean episode return +/- std, 95% CI, paired wins, max flux violation.

Requires `gymnasium` (dev/benchmark only -- NOT a core dependency).

Run: /usr/bin/python3 04_validation/run_benchmark_015_cartpole.py
"""

import warnings
import numpy as np
import torch
import sys
sys.path.insert(0, '/Users/pavankottu/conserved_field_agent')

from conserved_field_agent.pac_tdca import PACConfig, PAC_TDCA_Integration

try:
    import gymnasium as gym
except ImportError:
    print("gymnasium is not installed. Install with: pip install gymnasium")
    raise SystemExit(1)

SEEDS = [42, 123, 999, 7, 2026, 101, 202, 303, 404, 505]
# NOTE: a fixed step budget is used instead of the full 200x500 episodes.
# `PAC_TDCA_Integration.step()` cost grows with accumulated PACTree deltas
# (~0.8ms at step 1 -> ~2.8ms at step 1200; see record_015 sec 3), so long
# episodes make a 10-seed x 200-episode sweep intractable on CPU.
# 200 episodes x max 120 steps keeps the total step budget comparable
# (<=24k steps/mode) while staying inside a reasonable wall-clock.
N_EPISODES = 200
MAX_STEPS = 120
NMOD, DIM = 4, 32


def make_agent(seed, routing_mode):
    cfg = PACConfig(n_modules=NMOD, module_dim=DIM, conservation_mode="flux",
                    routing_mode=routing_mode, seed=seed,
                    reinforce_lr=-0.05, reinforce_reward_decay=0.99)
    agent = PAC_TDCA_Integration(cfg)
    agent.pac_bus.project_routing_weights_flux()
    return agent


def obs_to_inputs(obs, cfg):
    """Broadcast the 4D observation into each module, tagging each module so the
    routing has something to discriminate. Signal lives in module 0."""
    obs = np.asarray(obs, dtype=float)
    inputs = []
    for mi in range(cfg.n_modules):
        v = np.zeros(cfg.module_dim)
        v[:4] = obs
        if mi != 0:
            v *= 0.1                       # non-signal modules get weakened copy
        inputs.append(v)
    return inputs


def choose_action(agent):
    """Read a scalar from module 0's state and threshold it.

    No training of a policy head exists; this is a fixed readout. The router can
    only influence the action through the routing weights that shape
    module_states[0], so this measures routing leverage, not policy learning.
    """
    s = agent.module_states[0]
    return int(np.tanh(s[:4].mean()) > 0.0)


def run_seed(seed, routing_mode):
    agent = make_agent(seed, routing_mode)
    returns = []
    ep_steps = []
    worst_flux = 0.0
    for ep in range(N_EPISODES):
        env = gym.make("CartPole-v1")
        obs, _ = env.reset(seed=seed * 1000 + ep)
        prev_reward = None
        total = 0.0
        steps = 0
        for _ in range(MAX_STEPS):
            steps += 1
            inputs = obs_to_inputs(obs, agent.config)
            agent.step(inputs, prev_reward)
            worst_flux = max(worst_flux, agent.pac_bus.flux_violation())
            action = choose_action(agent)
            obs, reward, terminated, truncated, _ = env.step(action)
            prev_reward = np.full(NMOD, float(reward))
            total += float(reward)
            if terminated or truncated:
                break
        env.close()
        returns.append(total)
        ep_steps.append(steps)
    return {"returns": returns, "mean": float(np.mean(returns)),
            "mean_steps": float(np.mean(ep_steps)), "flux": worst_flux}


def ci95(x):
    from scipy import stats
    x = np.asarray(x, float)
    m = x.mean()
    se = x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0
    t = stats.t.ppf(0.975, df=len(x) - 1)
    return m, x.std(ddof=1), m - t * se, m + t * se


def main():
    warnings.filterwarnings("ignore")
    print("=" * 88)
    print(f"Benchmark B: CartPole-v1 | {len(SEEDS)} seeds x {N_EPISODES} episodes "
          f"(max {MAX_STEPS} steps)")
    print("=" * 88)

    off, on = {}, {}
    flux = 0.0
    for s in SEEDS:
        off[s] = run_seed(s, "none")
        on[s] = run_seed(s, "reinforce")
        flux = max(flux, off[s]["flux"], on[s]["flux"])
        print(f"seed {s:>4}: off={off[s]['mean']:8.2f}  on={on[s]['mean']:8.2f}  "
              f"d={on[s]['mean']-off[s]['mean']:+8.2f}  "
              f"ep_steps off/on={off[s]['mean_steps']:.0f}/{on[s]['mean_steps']:.0f}")

    d = [on[s]["mean"] - off[s]["mean"] for s in SEEDS]
    m, sd, lo, hi = ci95(d)
    wins = sum(1 for s in SEEDS if on[s]["mean"] > off[s]["mean"])
    print("-" * 88)
    print(f"mean return off={np.mean([off[s]['mean'] for s in SEEDS]):.2f}  "
          f"on={np.mean([on[s]['mean'] for s in SEEDS]):.2f}")
    print(f"paired delta: mean={m:+.4f} std={sd:.4f} 95%CI=[{lo:+.4f}, {hi:+.4f}] "
          f"wins={wins}/10")
    print(f"mean episode length off={np.mean([off[s]['mean_steps'] for s in SEEDS]):.1f} "
          f"on={np.mean([on[s]['mean_steps'] for s in SEEDS]):.1f} "
          f"(cap={MAX_STEPS}; episodes hitting the cap are truncated)")
    print(f"max_flux_violation = {flux:.2e} (must be <= 1e-12)")
    print(f"flux_ok={flux <= 1e-12}")
    # A negative result is a legitimate outcome here.
    if hi < 0 or wins <= 5:
        print("VERDICT: NO IMPROVEMENT (REINFORCE does not beat router-off on CartPole)")
    else:
        print("VERDICT: improvement indicated")
    print("=" * 88)


if __name__ == "__main__":
    main()
