"""
Conserved-Field Agent (CFA) - Full 5-Layer Integration
=======================================================
Layer 0: Physical Substrate (Kuramoto Oscillators / Photonic)
Layer 1: HDC Phase Encoding (Binding/Bundling on Phases)
Layer 2: PAC Conservation Bus + TDCA Credit Assignment
Layer 3: Sparse Latent Reasoning + Active Inference
Layer 4: FEP World Model (Generative Model of Environment)

This is the complete merged architecture from the five research threads.
"""

import numpy as np
import torch
import torch.nn as nn
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass, field
import time
import json


@dataclass
class CFAConfig:
    # Layer 0: Kuramoto
    n_oscillators: int = 224     # Changed from 256 to match n_input+n_hidden+n_output
    n_input_osc: int = 64
    n_hidden_osc: int = 150
    n_output_osc: int = 10
    
    # Layer 1: HDC
    hdc_dim: int = 224           # Changed from 10000 to match CFA module dim
    
    # Layer 2: PAC + TDCA
    n_modules: int = 4
    module_dim: int = 224        # Changed from 256 to match oscillator count
    
    # Layer 3: Sparse Reasoning + AI
    latent_dim: int = 2000
    sparsity: float = 0.05
    n_states: int = 50
    n_actions: int = 20
    
    # Learning
    ep_beta: float = 0.1
    pgt_delta: float = 0.01
    hebb_lr: float = 0.1


class Layer0_KuramotoSubstrate:
    """Layer 0: Physical oscillator substrate (Kuramoto)"""
    
    def __init__(self, config: CFAConfig):
        self.config = config
        try:
            from kuramoto_hdc_ep import KuramotoOscillatorNet, KuramotoConfig
        except ImportError:
            from .kuramoto_hdc_ep import KuramotoOscillatorNet, KuramotoConfig
        
        kconfig = KuramotoConfig(
            n_oscillators=config.n_oscillators,
            n_input=config.n_input_osc,
            n_hidden=config.n_hidden_osc,
            n_output=config.n_output_osc,
            spectral_seeding=True,
            beta_nudge=config.ep_beta
        )
        self.osc_net = KuramotoOscillatorNet(kconfig)
        
    def forward(self, input_class: int, nudge: bool = False) -> np.ndarray:
        return self.osc_net.settle(input_class, nudge=nudge)
    
    def ep_gradient(self, input_class: int) -> np.ndarray:
        return self.osc_net.ep_gradient(input_class)
    
    def update_frequencies(self, grad: np.ndarray, lr: float):
        self.osc_net.update_omega(grad, lr)
    
    def get_phases(self) -> np.ndarray:
        return self.osc_net.phi.copy()


class Layer1_HDCPhaseEncoder:
    """Layer 1: HDC operations on oscillator phases"""
    
    def __init__(self, config: CFAConfig):
        self.config = config
        from .kuramoto_hdc_ep import HDCEncoder  # package-relative: works in the installed wheel
        # Use actual number of oscillators from Layer 0 (input + hidden + output)
        n_actual_osc = config.n_input_osc + config.n_hidden_osc + config.n_output_osc
        self.hdc = HDCEncoder(config.hdc_dim, n_actual_osc)
        
    def phases_to_hdc(self, phases: np.ndarray) -> np.ndarray:
        return self.hdc.kuramoto_to_hdc(phases)
    
    def hdc_to_phases(self, hv: np.ndarray) -> np.ndarray:
        return self.hdc.hdc_to_kuramoto(hv, self.config.n_oscillators)
    
    def bind(self, hv1: np.ndarray, hv2: np.ndarray) -> np.ndarray:
        return self.hdc.bind(hv1, hv2)
    
    def bundle(self, hvs: List[np.ndarray]) -> np.ndarray:
        return self.hdc.bundle(hvs)
    
    def similarity(self, hv1: np.ndarray, hv2: np.ndarray) -> float:
        return self.hdc.similarity(hv1, hv2)


class Layer2_PAC_TDCA:
    """Layer 2: PAC Conservation Bus + TDCA Credit Assignment"""
    
    def __init__(self, config: CFAConfig):
        self.config = config
        try:
            from pac_tdca import PACConfig as PACConfig2, PAC_TDCA_Integration
        except ImportError:
            from .pac_tdca import PACConfig as PACConfig2, PAC_TDCA_Integration
        
        pac_config = PACConfig2(
            n_modules=config.n_modules,
            module_dim=config.n_input_osc + config.n_hidden_osc + config.n_output_osc,
            pac_tol=1e-4
        )
        self.integration = PAC_TDCA_Integration(pac_config)
        
    def step(self, module_inputs: List[np.ndarray], rewards: np.ndarray = None) -> Dict:
        return self.integration.step(module_inputs, rewards)
    
    def get_memory_savings(self) -> float:
        return self.integration.pactree.memory_savings(self.config.module_dim * self.config.n_modules)


class Layer3_SparseReasoningAI:
    """Layer 3: Sparse Latent Reasoning + Active Inference"""
    
    def __init__(self, config: CFAConfig):
        self.config = config
        try:
            from sparse_reasoning_ai import BDHConfig, ActiveInferenceConfig, SparseReasoningActiveInference
        except ImportError:
            from .sparse_reasoning_ai import BDHConfig, ActiveInferenceConfig, SparseReasoningActiveInference
        
        bdh_config = BDHConfig(
            latent_dim=config.latent_dim,
            sparsity=config.sparsity,
            n_concepts=200,
            hebb_lr=config.hebb_lr
        )
        ai_config = ActiveInferenceConfig(
            n_states=config.n_states,
            n_observations=config.module_dim,  # Map from module dim
            n_actions=config.n_actions
        )
        self.system = SparseReasoningActiveInference(bdh_config, ai_config)
        
    def reason_and_act(self, input_pattern: np.ndarray, goal_obs: int = None) -> Dict:
        return self.system.reason_and_act(input_pattern, goal_obs)
    
    def learn(self, input_pattern: np.ndarray, action: int, outcome: np.ndarray, reward: float):
        self.system.learn_from_experience(input_pattern, action, outcome, reward)
    
    def get_sparsity(self) -> float:
        return self.system.sparse_memory.sparsity


class Layer4_FEPWorldModel:
    """Layer 4: Free Energy Principle World Model (Generative Model)"""
    
    def __init__(self, config: CFAConfig):
        self.config = config
        self.n_states = config.n_states
        self.n_obs = config.module_dim
        self.n_actions = config.n_actions
        
        # Generative model: P(o,s|π) = P(o|s)P(s|π)
        self.A = np.random.dirichlet(np.ones(self.n_states), size=self.n_obs).T  # [S, O]
        self.B = self._init_transitions()
        self.C = np.zeros(self.n_obs)  # Preferences
        self.D = np.ones(self.n_states) / self.n_states  # Prior
        
        # Belief state
        self.belief = self.D.copy()
        
        # Model learning rates
        self.lr_A = 0.01
        self.lr_B = 0.01
        
    def _init_transitions(self) -> np.ndarray:
        B = np.zeros((self.n_states, self.n_states, self.n_actions))
        for a in range(self.n_actions):
            for s in range(self.n_states):
                # Deterministic-ish transitions with noise
                next_s = (s + a) % self.n_states
                B[next_s, s, a] = 0.8
                # Add noise
                noise_states = np.random.choice(self.n_states, 3, replace=False)
                for ns in noise_states:
                    if ns != next_s:
                        B[ns, s, a] += 0.2 / 3
        return B
    
    def update_belief(self, observation: int):
        likelihood = self.A[:, observation]
        self.belief = likelihood * self.belief
        self.belief /= self.belief.sum() + 1e-10
    
    def predict_next_belief(self, action: int) -> np.ndarray:
        return self.B[:, :, action] @ self.belief
    
    def expected_free_energy(self, policy: List[int]) -> float:
        """Compute G(π) for policy"""
        beliefs = [self.belief.copy()]
        for a in policy:
            beliefs.append(self.B[:, :, a] @ beliefs[-1])
        
        G = 0.0
        pref_dist = np.exp(self.C) / np.sum(np.exp(self.C))
        
        for b in beliefs[1:]:
            # A is [S, O]; A.T @ b converts belief (S) to prediction over observations (O)
            pred_obs = self.A.T @ b
            # Epistemic
            G += np.sum(b * (np.log(b + 1e-10) - np.log(self.D + 1e-10)))
            # Instrumental
            G += np.sum(pred_obs * (np.log(pred_obs + 1e-10) - np.log(pref_dist + 1e-10)))
        
        return G
    
    def plan(self, horizon: int = 5, n_samples: int = 20) -> List[int]:
        best_policy = None
        best_G = float('inf')
        for _ in range(n_samples):
            policy = np.random.randint(0, self.n_actions, horizon).tolist()
            G = self.expected_free_energy(policy)
            if G < best_G:
                best_G = G
                best_policy = policy
        return best_policy or [0] * horizon
    
    def learn(self, prev_obs: int, action: int, obs: int):
        """Update generative model"""
        # Update A
        self.A[:, obs] += self.lr_A * (self.belief - self.A[:, obs])
        self.A[:, obs] = np.clip(self.A[:, obs], 1e-5, 1.0)
        self.A[:, obs] /= self.A[:, obs].sum()
        
        # Update B
        self.B[:, :, action] += self.lr_B * (np.outer(self.belief, self.belief) - self.B[:, :, action])
        for s in range(self.n_states):
            col = self.B[:, s, action]
            if col.sum() > 0:
                self.B[:, s, action] = col / col.sum()


class ConservedFieldAgent:
    """
    Full CFA: 5-Layer Conserved-Field Agent
    Unifies all five research threads into single architecture
    """
    
    def __init__(self, config: CFAConfig = None):
        self.config = config or CFAConfig()
        
        # Initialize all layers
        self.layer0 = Layer0_KuramotoSubstrate(self.config)
        self.layer1 = Layer1_HDCPhaseEncoder(self.config)
        self.layer2 = Layer2_PAC_TDCA(self.config)
        self.layer3 = Layer3_SparseReasoningAI(self.config)
        self.layer4 = Layer4_FEPWorldModel(self.config)
        
        # Cross-layer bridges
        self._init_bridges()
        
        # Metrics
        self.metrics = {
            'pac_residuals': [],
            'ep_losses': [],
            'sparsity': [],
            'free_energy': [],
            'task_success': []
        }
        
    def _init_bridges(self):
        """Initialize cross-layer mappings"""
        # L0 phases -> L1 HDC -> L2 module inputs
        # Use actual oscillator count (input + hidden + output)
        n_actual_osc = self.config.n_input_osc + self.config.n_hidden_osc + self.config.n_output_osc
        self.phase_to_module = np.random.randn(
            self.config.n_modules, self.config.module_dim, n_actual_osc
        ) / np.sqrt(n_actual_osc)
        
        # L2 module outputs -> L3 sparse memory
        self.module_to_latent = np.random.randn(
            self.config.latent_dim, self.config.module_dim
        ) / np.sqrt(self.config.module_dim)
        
        # L3 actions -> L4 world model
        self.action_map = np.eye(self.config.n_actions)
        
    def perceive(self, input_class: int) -> Dict:
        """
        Perception phase:
        L0: Oscillator settling
        L1: HDC encoding
        L2: PAC potential computation
        """
        # L0: Free phase settling
        phases = self.layer0.forward(input_class, nudge=False)
        
        # L1: HDC encoding
        hdc_hv = self.layer1.phases_to_hdc(phases)
        
        # L2: Prepare module inputs (project HDC to module space)
        module_inputs = []
        for i in range(self.config.n_modules):
            proj = self.phase_to_module[i] @ np.exp(1j * phases)
            module_inputs.append(np.real(proj))
        
        return {
            'phases': phases,
            'hdc_hypervector': hdc_hv,
            'module_inputs': module_inputs,
            'input_class': input_class
        }
    
    def reason(self, perception: Dict, goal: int = None) -> Dict:
        """
        Reasoning phase:
        L2: PAC conservation + TDCA credits
        L3: Sparse reasoning + Active Inference
        L4: World model planning
        """
        module_inputs = perception['module_inputs']
        
        # L2: PAC + TDCA step
        rewards = np.zeros(self.config.n_modules)
        if goal is not None:
            rewards[goal % self.config.n_modules] = 1.0
        
        l2_result = self.layer2.step(module_inputs, rewards)
        
        # L3: Sparse reasoning on module states
        # Aggregate module states to latent input
        module_states = l2_result['module_states']
        latent_input = self.module_to_latent @ module_states.mean(axis=0)
        
        l3_result = self.layer3.reason_and_act(latent_input, goal_obs=goal)
        
        # L4: World model planning
        action = l3_result['action']
        l4_policy = self.layer4.plan(horizon=5)
        
        return {
            'l2_result': l2_result,
            'l3_result': l3_result,
            'l4_policy': l4_policy,
            'action': action,
            'pac_residual': l2_result['pac_residual'],
            'sparsity': l3_result['sparsity']
        }
    
    def act(self, reasoning: Dict) -> int:
        """Execute action (return action index)"""
        return reasoning['action']
    
    def learn(self, perception: Dict, reasoning: Dict, reward: float, next_input_class: int):
        """
        Learning phase:
        L0: EP gradient update on frequencies
        L2: PGT update on TDCA (handled in step)
        L3: Hebbian + AI model update
        L4: World model update
        """
        input_class = perception['input_class']
        
        # L0: EP learning
        ep_grad = self.layer0.ep_gradient(input_class)
        self.layer0.update_frequencies(ep_grad, lr=0.01)
        
        # L3: Joint learning
        latent_input = self.module_to_latent @ reasoning['l2_result']['module_states'].mean(axis=0)
        # Simulate outcome
        next_perception = self.perceive(next_input_class)
        next_latent = self.module_to_latent @ np.array(next_perception['module_inputs']).mean(axis=0)
        
        self.layer3.learn(latent_input, reasoning['action'], next_latent, reward)
        
        # L4: World model update
        obs = reasoning['action'] % self.config.module_dim
        next_obs = next_input_class % self.config.module_dim
        self.layer4.learn(obs, reasoning['action'], next_obs)
        self.layer4.update_belief(next_obs)
        
        # Record metrics
        self.metrics['pac_residuals'].append(reasoning['pac_residual'])
        self.metrics['sparsity'].append(reasoning['sparsity'])
        self.metrics['free_energy'].append(self.layer4.expected_free_energy(reasoning['l4_policy']))
        self.metrics['task_success'].append(reward > 0)
        
    def run_episode(self, input_sequence: List[int], goals: List[int] = None) -> Dict:
        """Run full episode"""
        if goals is None:
            goals = [None] * len(input_sequence)
            
        total_reward = 0
        for t, (inp, goal) in enumerate(zip(input_sequence, goals)):
            # Perceive
            perception = self.perceive(inp)
            
            # Reason
            reasoning = self.reason(perception, goal)
            
            # Act
            action = self.act(reasoning)
            
            # Simulate reward (task-dependent)
            reward = 1.0 if action == (goal % self.config.n_actions if goal else inp) else 0.0
            total_reward += reward
            
            # Learn
            next_inp = input_sequence[(t + 1) % len(input_sequence)]
            self.learn(perception, reasoning, reward, next_inp)
            
        return {
            'total_reward': total_reward,
            'avg_pac_residual': np.mean(self.metrics['pac_residuals'][-len(input_sequence):]),
            'avg_sparsity': np.mean(self.metrics['sparsity'][-len(input_sequence):]),
            'success_rate': np.mean(self.metrics['task_success'][-len(input_sequence):])
        }
    
    def get_metrics_summary(self) -> Dict:
        return {
            'mean_pac_residual': np.mean(self.metrics['pac_residuals']) if self.metrics['pac_residuals'] else 0,
            'mean_sparsity': np.mean(self.metrics['sparsity']) if self.metrics['sparsity'] else 0,
            'mean_free_energy': np.mean(self.metrics['free_energy']) if self.metrics['free_energy'] else 0,
            'success_rate': np.mean(self.metrics['task_success']) if self.metrics['task_success'] else 0,
            'pac_memory_savings': self.layer2.get_memory_savings(),
            'l0_frequencies_learned': np.std(self.layer0.osc_net.omega[self.layer0.osc_net.idx_hidden])
        }


def run_full_cfa_test():
    """End-to-end test of full CFA architecture"""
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
    
    print("=" * 60)
    print("CONSERVED-FIELD AGENT (CFA) - FULL INTEGRATION TEST")
    print("=" * 60)
    
    # Test sequence
    input_sequence = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9] * 5
    goals = [i % 4 for i in range(len(input_sequence))]
    
    print(f"\nRunning {len(input_sequence)} steps...")
    start = time.time()
    
    for episode in range(3):
        result = agent.run_episode(input_sequence, goals)
        print(f"Episode {episode}: reward={result['total_reward']:.1f}, "
              f"PAC_res={result['avg_pac_residual']:.4f}, "
              f"sparsity={result['avg_sparsity']:.3f}, "
              f"success={result['success_rate']:.2f}")
    
    elapsed = time.time() - start
    print(f"\nTotal time: {elapsed:.2f}s")
    
    metrics = agent.get_metrics_summary()
    print("\nFinal Metrics:")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")
    
    return agent


if __name__ == "__main__":
    run_full_cfa_test()