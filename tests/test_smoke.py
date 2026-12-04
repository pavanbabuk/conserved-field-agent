#!/usr/bin/env python3
"""
Minimal 1x10 step CFA smoke test
Run 10 steps of the full CFA architecture with module_dim=224, n_modules=4
"""
import sys
import pytest
import numpy as np
sys.path.insert(0, '/Users/pavankottu/conserved_field_agent')

# Skip if torch not available (e.g., in minimal CI)
try:
    import torch
    from simulation.full_cfa import ConservedFieldAgent, CFAConfig
except ImportError:
    ConservedFieldAgent = None
    CFAConfig = None

pytestmark = pytest.mark.skipif(
    ConservedFieldAgent is None,
    reason="torch not available, skipping full CFA smoke test"
)

def run_smoke_test():
    print("=" * 60)
    print("CFA SMOKE TEST - 1x10 steps")
    print("=" * 60)
    
    # Config as requested: module_dim=224, n_modules=4
    config = CFAConfig(
        n_oscillators=224,
        n_input_osc=64,
        n_hidden_osc=150,
        n_output_osc=10,
        hdc_dim=224,
        n_modules=4,
        module_dim=224,
        latent_dim=1000,
        sparsity=0.05,
        n_states=20,
        n_actions=10
    )
    
    agent = ConservedFieldAgent(config)
    
    # 10-step sequence
    input_sequence = list(range(10))
    goals = [i % 4 for i in range(10)]
    
    print(f"Running {len(input_sequence)} steps...")
    
    try:
        result = agent.run_episode(input_sequence, goals)
        metrics = agent.get_metrics_summary()
        
        print(f"\nEpisode result:")
        print(f"  total_reward: {result['total_reward']:.1f}")
        print(f"  avg_pac_residual: {result['avg_pac_residual']:.4f}")
        print(f"  avg_sparsity: {result['avg_sparsity']:.3f}")
        print(f"  success_rate: {result['success_rate']:.2f}")
        
        print(f"\nFinal metrics:")
        for k, v in metrics.items():
            if isinstance(v, float):
                print(f"  {k}: {v:.4f}")
            else:
                print(f"  {k}: {v}")
        
        final_mean_pac_residual = metrics['mean_pac_residual']
        print(f"\n✓ SUCCESS: Smoke test completed without shape errors")
        print(f"Final mean_pac_residual: {final_mean_pac_residual:.4f}")
        
        return final_mean_pac_residual, True
        
    except Exception as e:
        print(f"✗ FAILED: {e}")
        import traceback
        traceback.print_exc()
        return None, False

if __name__ == "__main__":
    residual, success = run_smoke_test()
    sys.exit(0 if success else 1)