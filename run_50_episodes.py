import sys
sys.path.insert(0, '/Users/pavankottu/conserved_field_agent')

import time
import json
import numpy as np

from simulation.full_cfa import CFAConfig, ConservedFieldAgent

# Create config with the specified best parameters
config = CFAConfig(
    n_oscillators=224,
    n_input_osc=64,
    n_hidden_osc=150,
    n_output_osc=10,
    hdc_dim=224,
    n_modules=4,
    module_dim=224,
    latent_dim=2000,
    sparsity=0.05,
    n_states=50,
    n_actions=20
)

# Create agent
agent = ConservedFieldAgent(config)

# Test sequence: 10 input classes repeated 5 times = 50 steps per episode
input_sequence = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9] * 5
goals = [i % 4 for i in range(len(input_sequence))]  # goals cycle through 0-3

print("Running 50-episode CFA test...")
print(f"Config: module_dim={config.module_dim}, n_modules={config.n_modules}, n_oscillators={config.n_oscillators}, hdc_dim={config.hdc_dim}, latent_dim={config.latent_dim}, sparsity={config.sparsity}, n_states={config.n_states}, n_actions={config.n_actions}")
print(f"Steps per episode: {len(input_sequence)}")

start_time = time.time()

episode_rewards = []
episode_pac_residuals = []
episode_success_rates = []

for episode in range(50):
    result = agent.run_episode(input_sequence, goals)
    episode_rewards.append(result['total_reward'])
    episode_pac_residuals.append(result['avg_pac_residual'])
    episode_success_rates.append(result['success_rate'])
    
    if (episode + 1) % 10 == 0:
        print(f"Episode {episode + 1}: reward={result['total_reward']:.1f}, PAC_res={result['avg_pac_residual']:.4f}, success={result['success_rate']:.2f}")

elapsed = time.time() - start_time

# Compute final metrics
mean_reward = np.mean(episode_rewards)
pac_residual = np.mean(episode_pac_residuals)
success_rate = np.mean(episode_success_rates)
episodes_completed = len(episode_rewards)

print(f"\nTotal time: {elapsed:.2f}s")
print(f"Mean reward: {mean_reward:.4f}")
print(f"PAC residual: {pac_residual:.4f}")
print(f"Success rate: {success_rate:.4f}")
print(f"Episodes completed: {episodes_completed}")

# Prepare result JSON
result = {
    "pac_residual": float(pac_residual),
    "mean_reward": float(mean_reward),
    "success_rate": float(success_rate),
    "training_time_seconds": float(elapsed),
    "episodes_completed": int(episodes_completed),
    "status": "completed"
}

# Save to file
output_path = '/Users/pavankottu/conserved_field_agent/.runs/20261204_150800_engineer_result.json'
with open(output_path, 'w') as f:
    json.dump(result, f, indent=2)

print(f"\nResults saved to {output_path}")
print(json.dumps(result, indent=2))