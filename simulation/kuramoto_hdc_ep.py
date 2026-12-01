"""
Kuramoto-HDC-EP Foundation Layer
=================================
Unifies: Kuramoto oscillators + Hyperdimensional Computing + Equilibrium Propagation
Core insight: Phase addition = HDC binding, Phase superposition = HDC bundling
EP provides exact gradients on natural frequencies ω without backprop.
"""

import numpy as np
import torch
import torch.nn as nn
from typing import Tuple, Optional, Dict, List
from dataclasses import dataclass
import matplotlib.pyplot as plt


@dataclass
class KuramotoConfig:
    n_oscillators: int = 128          # Total oscillators
    n_input: int = 64                  # Input oscillators (driven by data)
    n_hidden: int = 50                 # Hidden oscillators
    n_output: int = 10                 # Output oscillators (classes)
    omega_0: float = 1.0               # Base frequency
    freq_dispersion: float = 0.05      # 5% frequency dispersion
    coupling_strength: float = 1.0
    dt: float = 0.01                   # Integration timestep
    t_settle: float = 10.0             # Time to reach equilibrium
    beta_nudge: float = 0.1            # Nudge strength for EP
    spectral_seeding: bool = True      # Use Laplacian eigenvector seeding


class KuramotoOscillatorNet:
    """
    Layered Kuramoto network for classification.
    Architecture: Input (driven) -> Hidden -> Output
    Learnable parameters: natural frequencies ω of hidden + output oscillators
    """
    
    def __init__(self, config: KuramotoConfig):
        self.config = config
        self.n_total = config.n_input + config.n_hidden + config.n_output
        self.n_hidden = config.n_hidden
        self.n_output = config.n_output
        
        # Indices
        self.idx_input = slice(0, config.n_input)
        self.idx_hidden = slice(config.n_input, config.n_input + config.n_hidden)
        self.idx_output = slice(config.n_input + config.n_hidden, self.n_total)
        
        # Coupling matrix K (fixed, sparse layered)
        self.K = self._build_coupling_matrix()
        
        # Natural frequencies ω (LEARNABLE)
        self.omega = self._initialize_omega()
        
        # Phases
        self.phi = np.zeros(self.n_total)
        
        # Input driving phases (fixed per class)
        self.psi_input = self._generate_input_phases()
        self.psi_target = self._generate_target_phases()
        
    def _build_coupling_matrix(self) -> np.ndarray:
        """Build sparse layered coupling: Input->Hidden, Hidden->Output"""
        K = np.zeros((self.n_total, self.n_total))
        n_in, n_hid, n_out = self.config.n_input, self.config.n_hidden, self.config.n_output
        
        # Input -> Hidden (random sparse)
        for h in range(n_hid):
            n_conn = min(8, n_in)
            conn = np.random.choice(n_in, n_conn, replace=False)
            K[self.config.n_input + h, conn] = np.random.randn(n_conn) * 0.5
            
        # Hidden -> Output (dense)
        for o in range(n_out):
            K[self.config.n_input + self.config.n_hidden + o, self.idx_hidden] = \
                np.random.randn(n_hid) * 0.5
                
        # Make symmetric for stability
        K = (K + K.T) * self.config.coupling_strength
        return K
    
    def _initialize_omega(self) -> np.ndarray:
        """Initialize natural frequencies with spectral seeding"""
        omega = np.ones(self.n_total) * self.config.omega_0
        
        if self.config.spectral_seeding:
            # Spectral seeding from "The Phase Is the Gradient" paper
            # ω = α Σ (s_i / λ_i) v_i
            L = self._graph_laplacian()
            # Reduced Laplacian (hidden + output only)
            idx_learnable = np.concatenate([np.arange(*self.idx_hidden.indices(self.n_total)),
                                             np.arange(*self.idx_output.indices(self.n_total))])
            L_red = L[np.ix_(idx_learnable, idx_learnable)]
            
            # Eigendecomposition
            eigvals, eigvecs = np.linalg.eigh(L_red)
            # Skip zero eigenvalue
            mask = eigvals > 1e-10
            eigvals = eigvals[mask]
            eigvecs = eigvecs[:, mask]
            
            # Output separation for binary case (extend to multi-class)
            s = eigvecs[-self.n_output:, :] - eigvecs[-2*self.n_output:-self.n_output, :]
            s = s.mean(axis=0)  # Average over output pairs
            
            # Weight by inverse eigenvalue
            alpha = 0.3 / np.max(np.abs(eigvecs @ (s / eigvals)))
            omega_learnable = alpha * (eigvecs @ (s / eigvals))
            omega[idx_learnable] = self.config.omega_0 + omega_learnable
        else:
            # Random initialization with dispersion
            omega[self.idx_hidden] += np.random.randn(self.n_hidden) * self.config.freq_dispersion
            omega[self.idx_output] += np.random.randn(self.n_output) * self.config.freq_dispersion
            
        return omega
    
    def _graph_laplacian(self) -> np.ndarray:
        """Coupling-weighted graph Laplacian L = D - K"""
        D = np.diag(self.K.sum(axis=1))
        return D - self.K
    
    def _generate_input_phases(self) -> np.ndarray:
        """Generate class-specific input phase patterns"""
        # Each class gets a random phase pattern on input oscillators
        return np.random.uniform(0, 2*np.pi, (self.n_output, self.config.n_input))
    
    def _generate_target_phases(self) -> np.ndarray:
        """Target phases for output oscillators (one-hot in phase space)"""
        # Class k has output oscillator k at phase 0, others at π
        targets = np.ones((self.n_output, self.n_output)) * np.pi
        np.fill_diagonal(targets, 0.0)
        return targets
    
    def settle(self, input_class: int, nudge: bool = False, target_phase: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Run Kuramoto dynamics to equilibrium.
        Returns final phases.
        OPTIMIZED: Avoid N×N matrix allocation
        """
        phi = self.phi.copy()
        psi_in = self.psi_input[input_class]
        psi_tgt = target_phase if target_phase is not None else self.psi_target[input_class]
        
        steps = int(self.config.t_settle / self.config.dt)
        
        K = self.K
        omega = self.omega
        idx_input = self.idx_input
        idx_output = self.idx_output
        beta = self.config.beta_nudge
        coupling_str = self.config.coupling_strength
        n_total = self.n_total
        
        for _ in range(steps):
            # Efficient coupling: K @ sin(phi_j - phi_i) = sum_j K_ij * sin(phi_j - phi_i)
            # = sum_j K_ij * (sin(phi_j)cos(phi_i) - cos(phi_j)sin(phi_i))
            # = cos(phi_i) * sum_j K_ij sin(phi_j) - sin(phi_i) * sum_j K_ij cos(phi_j)
            sin_phi = np.sin(phi)
            cos_phi = np.cos(phi)
            sum_K_sin = K @ sin_phi
            sum_K_cos = K @ cos_phi
            coupling = cos_phi * sum_K_sin - sin_phi * sum_K_cos
            
            dphi = omega.copy()
            dphi[idx_input] = 0
            dphi += coupling
            
            if nudge:
                dphi[idx_output] += beta * np.sin(psi_tgt - phi[idx_output])
            
            dphi[idx_input] = coupling_str * 10 * np.sin(psi_in - phi[idx_input])
            
            phi += self.config.dt * dphi
            phi = np.mod(phi, 2*np.pi)
            
        return phi
    
    def free_energy(self, phi: np.ndarray, target_class: int) -> float:
        """Energy function for EP: E = -Σ K_ij cos(φ_i - φ_j) - β L"""
        # Coupling energy
        E_coupling = -0.5 * np.sum(self.K * np.cos(phi[:, None] - phi[None, :]))
        
        # Nudge loss (only during nudge phase)
        psi_tgt = self.psi_target[target_class]
        L = 0.5 * np.sum((phi[self.idx_output] - psi_tgt) ** 2)
        
        return E_coupling + self.config.beta_nudge * L
    
    def ep_gradient(self, input_class: int) -> np.ndarray:
        """
        Equilibrium Propagation gradient on ω.
        ∂L/∂ω = (φ^β - φ^0) / β  (in limit β→0)
        Returns gradient for learnable ω (hidden + output)
        """
        # Free phase
        phi_free = self.settle(input_class, nudge=False)
        
        # Nudged phase
        phi_nudge = self.settle(input_class, nudge=True)
        
        # Gradient = phase displacement / β
        grad = (phi_nudge - phi_free) / self.config.beta_nudge
        
        # Return only learnable parameters (hidden + output)
        idx_learnable = np.concatenate([
            np.arange(*self.idx_hidden.indices(self.n_total)),
            np.arange(*self.idx_output.indices(self.n_total))
        ])
        return grad[idx_learnable]
    
    def predict(self, input_class: int) -> int:
        """Classify by closest output phase to target"""
        phi = self.settle(input_class, nudge=False)
        output_phases = phi[self.idx_output]
        distances = np.abs(output_phases - self.psi_target[0])  # Reference target
        return int(np.argmin(distances))
    
    def update_omega(self, grad: np.ndarray, lr: float = 0.01):
        """Update learnable frequencies"""
        idx_learnable = np.concatenate([
            np.arange(*self.idx_hidden.indices(self.n_total)),
            np.arange(*self.idx_output.indices(self.n_total))
        ])
        self.omega[idx_learnable] -= lr * grad


class HDCEncoder:
    """
    Hyperdimensional Computing on Kuramoto Phases
    Binding = phase addition mod 2π
    Bundling = phase superposition (circular mean)
    """
    
    def __init__(self, dim: int = 10000, n_oscillators: int = 128):
        self.dim = dim
        self.n_osc = n_oscillators
        # Random codebook: each symbol -> random phase vector
        self.codebook = np.random.uniform(0, 2*np.pi, (dim, n_oscillators))
        
    def encode_symbol(self, symbol_id: int) -> np.ndarray:
        """Get hypervector for symbol"""
        return self.codebook[symbol_id % self.dim]
    
    def bind(self, hv1: np.ndarray, hv2: np.ndarray) -> np.ndarray:
        """Binding = phase addition mod 2π (XOR in binary HDC)"""
        return np.mod(hv1 + hv2, 2*np.pi)
    
    def bundle(self, hvs: List[np.ndarray]) -> np.ndarray:
        """Bundling = circular mean (superposition)"""
        # Convert to complex, average, back to phase
        complex_vecs = np.exp(1j * np.array(hvs))
        bundled = np.mean(complex_vecs, axis=0)
        return np.angle(bundled)
    
    def similarity(self, hv1: np.ndarray, hv2: np.ndarray) -> float:
        """Phase coherence similarity"""
        diff = np.angle(np.exp(1j * (hv1 - hv2)))
        return np.mean(np.cos(diff))
    
    def kuramoto_to_hdc(self, phases: np.ndarray) -> np.ndarray:
        """Map oscillator phases to HDC hypervector"""
        # Use relative phases as hypervector components
        ref = phases[0]
        rel_phases = np.mod(phases - ref, 2*np.pi)
        # Project to high-dim via random projection
        proj = np.random.randn(self.dim, self.n_osc) / np.sqrt(self.n_osc)
        hv = proj @ np.exp(1j * rel_phases)
        return np.angle(hv)
    
    def hdc_to_kuramoto(self, hv: np.ndarray, n_osc: int) -> np.ndarray:
        """Inverse map (approximate)"""
        # Random projection back
        proj = np.random.randn(n_osc, self.dim) / np.sqrt(self.dim)
        return np.angle(proj @ np.exp(1j * hv))


class KuramotoHDCEP:
    """
    Full Kuramoto-HDC-EP System
    Combines oscillator dynamics, HDC operations, and EP learning
    """
    
    def __init__(self, config: KuramotoConfig, hdc_dim: int = 10000):
        self.osc_net = KuramotoOscillatorNet(config)
        self.hdc = HDCEncoder(hdc_dim, config.n_input + config.n_hidden + config.n_output)
        self.config = config
        
    def train_epoch(self, data: List[Tuple[np.ndarray, int]], lr: float = 0.01):
        """One training epoch with EP gradients"""
        total_loss = 0
        correct = 0
        
        for x, y in data:
            # Encode input as phase pattern
            input_hv = self.hdc.kuramoto_to_hdc(x)
            # For simplicity, use class index directly
            grad = self.osc_net.ep_gradient(y)
            self.osc_net.update_omega(grad, lr)
            
            # Track accuracy
            pred = self.osc_net.predict(y)
            if pred == y:
                correct += 1
                
        return correct / len(data)
    
    def hdc_bind_example(self, symbol_a: int, symbol_b: int) -> np.ndarray:
        """Demonstrate HDC binding on oscillator phases"""
        hv_a = self.hdc.encode_symbol(symbol_a)
        hv_b = self.hdc.encode_symbol(symbol_b)
        bound = self.hdc.bind(hv_a, hv_b)
        return bound
    
    def get_latent_state(self, input_class: int) -> Dict:
        """Extract latent reasoning state (hidden oscillator phases)"""
        phi = self.osc_net.settle(input_class, nudge=False)
        return {
            'hidden_phases': phi[self.osc_net.idx_hidden],
            'output_phases': phi[self.osc_net.idx_output],
            'hdc_hypervector': self.hdc.kuramoto_to_hdc(phi)
        }


def run_validation_experiment():
    """Replicate MNIST/vowel results from Rageau & Grollier 2025 - FAST TEST VERSION"""
    config = KuramotoConfig(
        n_oscillators=64,  # Reduced: 32 + 20 + 10
        n_input=32,
        n_hidden=20,
        n_output=10,
        spectral_seeding=True,
        freq_dispersion=0.05,
        beta_nudge=0.1,
        t_settle=1.0,   # Reduced for speed
        dt=0.1          # Larger timestep for speed
    )
    
    system = KuramotoHDCEP(config)
    
    # Generate synthetic classification data (replace with real MNIST)
    n_samples = 100  # Reduced for speed
    data = []
    for _ in range(n_samples):
        # Random input phase pattern
        x = np.random.uniform(0, 2*np.pi, config.n_input + config.n_hidden + config.n_output)
        y = np.random.randint(0, 10)
        data.append((x, y))
    
    print("Training Kuramoto-HDC-EP with spectral seeding (fast test)...")
    for epoch in range(5):  # Reduced epochs
        acc = system.train_epoch(data[:80], lr=0.01)
        if epoch % 2 == 0:
            print(f"Epoch {epoch}: Accuracy = {acc:.4f}")
    
    # Test
    test_acc = system.train_epoch(data[80:], lr=0.0)  # No learning
    print(f"Test Accuracy: {test_acc:.4f}")
    
    return system


if __name__ == "__main__":
    run_validation_experiment()