"""Command-line interface for conserved-field-agent."""

import argparse
import sys
import time
import numpy as np
from pathlib import Path


def validate(args: argparse.Namespace) -> int:
    """Run validation tests for the CFA architecture."""
    from conserved_field_agent import (
        PACConfig, PAC_TDCA_Integration,
        CFAConfig, ConservedFieldAgent,
        KuramotoConfig, KuramotoOscillatorNet,
    )
    
    print("=" * 60)
    print("CONSERVED-FIELD AGENT VALIDATION")
    print("=" * 60)
    
    # Test 1: PAC + TDCA
    print("\n[1/3] PAC Conservation + TDCA")
    cfg = PACConfig(n_modules=4, module_dim=64)
    agent = PAC_TDCA_Integration(cfg)
    
    for step in range(20):
        inputs = [np.random.randn(cfg.module_dim) for _ in range(cfg.n_modules)]
        rewards = np.random.randn(cfg.n_modules)
        result = agent.step(inputs, rewards)
    
    final_pac = agent.pac_bus.total_pac_residual()
    print(f"    PAC residual: {final_pac:.2e} {'PASS' if final_pac < 1e-10 else 'FAIL'}")
    
    # Test 2: Full CFA
    print("\n[2/3] Full CFA Agent")
    cfa_cfg = CFAConfig(n_states=10, n_actions=4)
    cfa_agent = ConservedFieldAgent(cfa_cfg)
    
    input_seq = list(range(10)) * 2
    goals = [i % 4 for i in range(20)]
    result = cfa_agent.run_episode(input_seq, goals)
    print(f"    Success rate: {result['success_rate']:.1%}")
    print(f"    Mean PAC: {result['avg_pac_residual']:.2e}")
    
    # Test 3: Kuramoto
    print("\n[3/3] Kuramoto Substrate")
    k_cfg = KuramotoConfig(n_oscillators=64, n_input=32, n_hidden=20, n_output=10)
    osc = KuramotoOscillatorNet(k_cfg)
    phases = osc.settle(0, nudge=False)
    print(f"    Output phases shape: {phases.shape}")
    
    print("\n" + "=" * 60)
    print("VALIDATION COMPLETE")
    print("=" * 60)
    return 0


def benchmark(args: argparse.Namespace) -> int:
    """Run performance benchmarks."""
    import torch
    from conserved_field_agent import PACConfig, PAC_TDCA_Integration
    
    print("=" * 60)
    print("CONSERVED-FIELD AGENT BENCHMARK")
    print("=" * 60)
    
    cfg = PACConfig(n_modules=8, module_dim=512)
    agent = PAC_TDCA_Integration(cfg)
    
    n_steps = args.steps
    inputs = [np.random.randn(cfg.module_dim) for _ in range(cfg.n_modules)]
    rewards = np.random.randn(cfg.n_modules)
    
    # Warmup
    for _ in range(5):
        agent.step(inputs, rewards)
    
    # Benchmark
    start = time.time()
    for _ in range(n_steps):
        agent.step(inputs, rewards)
    elapsed = time.time() - start
    
    steps_per_sec = n_steps / elapsed
    pac = agent.pac_bus.total_pac_residual()
    
    print(f"\nSteps: {n_steps}")
    print(f"Time: {elapsed:.2f}s")
    print(f"Throughput: {steps_per_sec:.1f} steps/s")
    print(f"PAC residual: {pac:.2e}")
    print(f"Device: {'CUDA' if torch.cuda.is_available() else 'CPU'}")
    
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="cfa",
        description="Conserved-Field Agent CLI"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    
    # validate command
    val_parser = subparsers.add_parser("validate", help="Run validation tests")
    val_parser.set_defaults(func=validate)
    
    # benchmark command
    bench_parser = subparsers.add_parser("benchmark", help="Run performance benchmarks")
    bench_parser.add_argument("--steps", type=int, default=100, help="Number of benchmark steps")
    bench_parser.set_defaults(func=benchmark)
    
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())