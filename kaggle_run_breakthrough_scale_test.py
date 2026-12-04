#!/usr/bin/env python3
"""
Scale test for the BREAKTHROUGH ConservedFieldAgent (PAC 3.92e-4, success 1.0).
Varies latent_dim while keeping the proven architecture intact.
Runs on Kaggle CPU (4.5x faster than local).
"""
import sys, time, json, os, math
import numpy as np
import torch

# ─── Torch setup ────────────────────────────────────────────────────────────
def setup_torch():
    try:
        if torch.cuda.is_available():
            print(f"CUDA available: {torch.cuda.get_device_name(0)}")
            return torch.device('cuda')
        print("Using CPU PyTorch")
        return torch.device('cpu')
    except Exception as e:
        print(f"Torch not available: {e}")
        return None

device = setup_torch()

# ─── Import CFA components ──────────────────────────────────────────────────
# Add project root to path - Kaggle runs from /kaggle/working
sys.path.insert(0, '/kaggle/working')
sys.path.insert(0, '/kaggle/working/conserved_field_agent')

try:
    from simulation.full_cfa import CFAConfig, ConservedFieldAgent
    from simulation.kuramoto_hdc_ep import KuramotoOscillatorNet, KuramotoConfig
except ImportError as e:
    print(f"Import error: {e}")
    # Try local paths
    sys.path.insert(0, '.')
    from simulation.full_cfa import CFAConfig, ConservedFieldAgent
    from simulation.kuramoto_hdc_ep import KuramotoOscillatorNet, KuramotoConfig

# ─── Breakthrough config (from paper/results.json) ──────────────────────────
BASE_CONFIG = CFAConfig(
    n_oscillators=224,
    n_input_osc=64,
    n_hidden_osc=150,
    n_output_osc=10,
    hdc_dim=224,
    n_modules=4,
    module_dim=224,
    latent_dim=2000,   # WILL BE OVERRIDDEN per scale test
    sparsity=0.05,
    n_states=50,
    n_actions=20,
    ep_beta=0.1,
    pgt_delta=0.01,
    hebb_lr=0.1
)

# ─── Scale configurations ───────────────────────────────────────────────────
SCALE_CONFIGS = [
    {"name": "base_2000",   "latent_dim": 2000,   "episodes": 20},
    {"name": "mid_5000",    "latent_dim": 5000,   "episodes": 15},
    {"name": "large_10000", "latent_dim": 10000,  "episodes": 10},
    {"name": "xlarge_20000","latent_dim": 20000,  "episodes": 5},
    {"name": "xxlarge_50000","latent_dim": 50000, "episodes": 3},
]

def run_scale_test(config_name, latent_dim, n_episodes):
    """Run CFA at given scale, return metrics."""
    print(f"\n{'='*60}")
    print(f"SCALE TEST: {config_name} (latent_dim={latent_dim}, episodes={n_episodes})")
    print(f"{'='*60}")
    
    # Create config with scaled latent_dim
    config = CFAConfig(
        n_oscillators=BASE_CONFIG.n_oscillators,
        n_input_osc=BASE_CONFIG.n_input_osc,
        n_hidden_osc=BASE_CONFIG.n_hidden_osc,
        n_output_osc=BASE_CONFIG.n_output_osc,
        hdc_dim=BASE_CONFIG.hdc_dim,
        n_modules=BASE_CONFIG.n_modules,
        module_dim=BASE_CONFIG.module_dim,
        latent_dim=latent_dim,
        sparsity=BASE_CONFIG.sparsity,
        n_states=BASE_CONFIG.n_states,
        n_actions=BASE_CONFIG.n_actions,
        ep_beta=BASE_CONFIG.ep_beta,
        pgt_delta=BASE_CONFIG.pgt_delta,
        hebb_lr=BASE_CONFIG.hebb_lr
    )
    
    start = time.time()
    agent = ConservedFieldAgent(config)
    init_time = time.time() - start
    print(f"  Init time: {init_time:.2f}s")
    
    # Test sequence (10 classes, repeat)
    input_sequence = list(range(10)) * 2  # 20 steps
    goals = [i % 4 for i in range(len(input_sequence))]
    
    episode_results = []
    for ep in range(n_episodes):
        ep_start = time.time()
        result = agent.run_episode(input_sequence, goals)
        ep_time = time.time() - ep_start
        
        episode_results.append({
            "episode": ep,
            "time": ep_time,
            "total_reward": result['total_reward'],
            "avg_pac_residual": result['avg_pac_residual'],
            "avg_sparsity": result['avg_sparsity'],
            "success_rate": result['success_rate']
        })
        print(f"  Ep {ep}: {ep_time:.2f}s | reward={result['total_reward']:.1f} | PAC={result['avg_pac_residual']:.4f} | sparse={result['avg_sparsity']:.3f} | succ={result['success_rate']:.2f}")
    
    total_time = time.time() - start
    
    # Aggregate
    avg_time = np.mean([r['time'] for r in episode_results])
    avg_reward = np.mean([r['total_reward'] for r in episode_results])
    avg_pac = np.mean([r['avg_pac_residual'] for r in episode_results])
    avg_sparse = np.mean([r['avg_sparsity'] for r in episode_results])
    avg_success = np.mean([r['success_rate'] for r in episode_results])
    
    print(f"  AVG: {avg_time:.2f}s/ep | reward={avg_reward:.2f} | PAC={avg_pac:.4e} | sparse={avg_sparse:.3f} | succ={avg_success:.2f}")
    
    return {
        "config": config_name,
        "latent_dim": latent_dim,
        "episodes": n_episodes,
        "init_time": init_time,
        "total_time": total_time,
        "avg_time_per_episode": avg_time,
        "avg_reward": avg_reward,
        "avg_pac_residual": avg_pac,
        "avg_sparsity": avg_sparse,
        "avg_success_rate": avg_success,
        "episodes_detail": episode_results
    }

def main():
    print("="*60)
    print("BREAKTHROUGH CFA SCALE TEST")
    print(f"Device: {'CUDA' if device and device.type=='cuda' else 'CPU'}")
    print(f"PyTorch: {torch.__version__}")
    print("="*60)
    
    output_dir = os.environ.get('CFA_OUTPUT_DIR', '/kaggle/working/cfa_breakthrough_scale')
    os.makedirs(output_dir, exist_ok=True)
    print(f"Output dir: {output_dir}")
    
    all_results = []
    
    for sc in SCALE_CONFIGS:
        try:
            result = run_scale_test(sc["name"], sc["latent_dim"], sc["episodes"])
            all_results.append(result)
        except Exception as e:
            print(f"  FAILED: {e}")
            import traceback
            traceback.print_exc()
            all_results.append({
                "config": sc["name"],
                "latent_dim": sc["latent_dim"],
                "error": str(e)
            })
            # Continue to next scale
    
    # Save results
    results_file = os.path.join(output_dir, 'breakthrough_scale_results.json')
    with open(results_file, 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved: {results_file}")
    
    # Summary table
    print("\n" + "="*80)
    print("SCALING SUMMARY")
    print("="*80)
    print(f"{'Config':<15} {'Latent':>8} {'Ep':>3} {'Time/ep':>8} {'PAC':>12} {'Sparse':>7} {'Success':>7}")
    print("-"*80)
    for r in all_results:
        if 'error' not in r:
            print(f"{r['config']:<15} {r['latent_dim']:>8} {r['episodes']:>3} "
                  f"{r['avg_time_per_episode']:>7.2f}s {r['avg_pac_residual']:>12.4e} "
                  f"{r['avg_sparsity']:>7.3f} {r['avg_success_rate']:>7.2f}")
        else:
            print(f"{r['config']:<15} {r['latent_dim']:>8} {'ERR':>3} {'-':>8} {'-':>12} {'-':>7} {'-':>7}")
    
    # CSV
    csv_file = os.path.join(output_dir, 'breakthrough_scaling_table.csv')
    with open(csv_file, 'w') as f:
        f.write("config,latent_dim,episodes,init_time,total_time,avg_time_per_episode,avg_reward,avg_pac_residual,avg_sparsity,avg_success_rate\n")
        for r in all_results:
            if 'error' not in r:
                f.write(f"{r['config']},{r['latent_dim']},{r['episodes']},{r['init_time']:.2f},"
                        f"{r['total_time']:.2f},{r['avg_time_per_episode']:.2f},"
                        f"{r['avg_reward']:.4f},{r['avg_pac_residual']:.6e},"
                        f"{r['avg_sparsity']:.4f},{r['avg_success_rate']:.4f}\n")
    print(f"Saved: {csv_file}")

if __name__ == "__main__":
    main()