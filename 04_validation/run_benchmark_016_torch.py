#!/usr/bin/env python3
"""
record_016: NumPy vs PyTorch FluxConservedRouter parity and throughput.

Compares the core NumPy router (column-softmax flux projection) against the
optional PyTorch FluxConservedRouter on CPU (and MPS if available) at:
  - (num_modules=4,  state_dim=8)    -- tiny, overhead-dominated
  - (num_modules=32, state_dim=64)   -- larger, throughput-dominated

For 1,000 steps each. Reports numerical parity of the routing weights and
flux_violation, plus per-step latency and steps/sec.

Run: /usr/bin/python3 04_validation/run_benchmark_016_torch.py
"""

import time
import numpy as np
import torch
import sys
sys.path.insert(0, '/Users/pavankottu/conserved_field_agent')

from conserved_field_agent.pac_tdca import PACConfig, PACConservationBus
from conserved_field_agent.torch_router import FluxConservedRouter

N_STEPS = 1000
CONFIGS = [(4, 8), (32, 64)]


# ----------------------------------------------------------------- numpy side

def numpy_step(bus, states, lr=-0.05):
    """One NumPy router step: credit update in logit space + flux projection."""
    logits = bus.routing_logits
    a0 = np.abs(states[0])
    credit = -1.0  # fixed synthetic reward for a deterministic benchmark
    for j in range(bus.n_modules):
        for dim in range(bus.module_dim):
            logits[0, j, dim] += lr * credit * a0[dim]
    bus.project_routing_weights_flux()          # softmax over dst + renormalise
    w = bus.routing_weights
    return np.einsum("ijd,jd->id", w, states)


def bench_numpy(M, D, n_steps):
    cfg = PACConfig(n_modules=M, module_dim=D, conservation_mode="flux")
    bus = PACConservationBus(cfg)
    bus.project_routing_weights_flux()
    # match initial logits to the torch router for a fair parity check
    states = np.random.default_rng(0).standard_normal((M, D))

    t0 = time.perf_counter()
    out = None
    for _ in range(n_steps):
        out = numpy_step(bus, states)
    dt = time.perf_counter() - t0

    return {
        "weights": bus.routing_weights.copy(),
        "flux": bus.flux_violation(),
        "out": out,
        "total_s": dt,
        "per_step_ms": dt / n_steps * 1000.0,
        "steps_per_s": n_steps / dt,
    }


# ---------------------------------------------------------------- torch side

def bench_torch(M, D, n_steps, device="cpu", dtype=torch.float64):
    router = FluxConservedRouter(M, D, dtype=dtype, seed=0).to(device)
    # Seed the torch logits the same way as numpy's initial weights so the
    # parity comparison is meaningful: use numpy-generated logits.
    np_rng = np.random.default_rng(0)
    init = np_rng.standard_normal((M, M, D)) * 0.1
    with torch.no_grad():
        router.routing_logits.copy_(torch.tensor(init, dtype=dtype, device=device))

    states = torch.tensor(np.random.default_rng(0).standard_normal((M, D)),
                          dtype=dtype, device=device)

    t0 = time.perf_counter()
    out = None
    for _ in range(n_steps):
        with torch.no_grad():
            router.reinforce_step(-1.0, lr=-0.05)
            out = router(states)
    if device == "mps":
        torch.mps.synchronize()
    dt = time.perf_counter() - t0

    return {
        "weights": router.routing_weights().detach().cpu().numpy(),
        "flux": float(router.flux_violation().detach().cpu()),
        "out": out.detach().cpu().numpy(),
        "total_s": dt,
        "per_step_ms": dt / n_steps * 1000.0,
        "steps_per_s": n_steps / dt,
    }


def bench_torch_seeded(M, D, n_steps):
    """Torch run whose initial logits match the NumPy initial logits exactly."""
    cfg = PACConfig(n_modules=M, module_dim=D, conservation_mode="flux")
    bus = PACConservationBus(cfg)
    bus.project_routing_weights_flux()
    init_logits = bus.routing_logits.copy()

    router = FluxConservedRouter(M, D, dtype=torch.float64, seed=0)
    with torch.no_grad():
        router.routing_logits.copy_(torch.tensor(init_logits, dtype=torch.float64))

    states_np = np.random.default_rng(0).standard_normal((M, D))
    states = torch.tensor(states_np, dtype=torch.float64)

    t0 = time.perf_counter()
    out = None
    for _ in range(n_steps):
        with torch.no_grad():
            router.reinforce_step(-1.0, lr=-0.05)
            out = router(states)
    dt = time.perf_counter() - t0
    return router, bus, states_np, dt


def main():
    print("=" * 88)
    print(f"NumPy vs PyTorch FluxConservedRouter | {N_STEPS} steps | torch {torch.__version__}")
    print(f"MPS available: {torch.backends.mps.is_available()}")
    print("=" * 88)

    for M, D in CONFIGS:
        print(f"\n--- num_modules={M}, state_dim={D} ---")

        # Parity: identical initial logits + states, 1 forward pass each
        cfg = PACConfig(n_modules=M, module_dim=D, conservation_mode="flux")
        bus = PACConservationBus(cfg)
        bus.project_routing_weights_flux()
        init_logits = bus.routing_logits.copy()

        router = FluxConservedRouter(M, D, dtype=torch.float64, seed=0)
        with torch.no_grad():
            router.routing_logits.copy_(torch.tensor(init_logits, dtype=torch.float64))

        states = np.random.default_rng(0).standard_normal((M, D))
        np_out = np.einsum("ijd,jd->id", bus.routing_weights, states)
        t_out = router(torch.tensor(states)).detach().numpy()
        w_parity = float(np.abs(bus.routing_weights -
                                router.routing_weights().detach().numpy()).max())
        out_parity = float(np.abs(np_out - t_out).max())
        print(f"  weight parity max|diff| : {w_parity:.3e}")
        print(f"  forward parity max|diff|: {out_parity:.3e}")
        print(f"  numpy flux_violation     : {bus.flux_violation():.3e}")
        print(f"  torch flux_violation     : {float(router.flux_violation().detach()):.3e}")

        # Throughput
        rn = bench_numpy(M, D, N_STEPS)
        rt = bench_torch(M, D, N_STEPS, "cpu")
        rows = [("numpy", rn), ("torch/cpu", rt)]
        if torch.backends.mps.is_available():
            # MPS does not support float64; fall back to float32 and label it,
            # so the conservation number is read in the right precision context.
            try:
                rm = bench_torch(M, D, N_STEPS, "mps", dtype=torch.float32)
                rm["dtype"] = "float32"
                rows.append(("torch/mps(f32)", rm))
            except Exception as exc:  # noqa: BLE001
                print(f"  MPS run failed: {exc}")

        print(f"\n  {'backend':>14} {'per_step_ms':>12} {'steps/s':>12} {'flux':>10} {'dtype':>8}")
        for name, r in rows:
            print(f"  {name:>14} {r['per_step_ms']:>12.4f} {r['steps_per_s']:>12.1f} "
                  f"{r['flux']:>10.2e} {r.get('dtype','float64'):>8}")

        base = rows[0][1]["per_step_ms"]
        for name, r in rows[1:]:
            print(f"  {name} speedup vs numpy: {base / r['per_step_ms']:.2f}x")

    print("\n" + "=" * 88)


if __name__ == "__main__":
    main()
