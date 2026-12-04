#!/usr/bin/env python3
"""
CFA Scale Test — GPU-Accelerated Scaling Study
==============================================
Self-contained (no external imports). Sweeps CFA across scales on T4 GPU:

  1. Batched Kuramoto settling on GPU (all steps vectorized, batch over episodes)
  2. Oscillator scale sweep:  224 -> 512 -> 1024 -> 2048 -> 4096
  3. Latent scale sweep:      2k -> 10k -> 50k -> 100k (sparse)
  4. Module scale sweep:      4 -> 8 -> 16
  5. Scaling-law table: wall time, PAC residual, reward, success per scale

Produces /kaggle/working/cfa_scale/results.json + scaling_table.csv
"""

import sys, time, json, os, math
import numpy as np

# ─── GPU/CPU setup ────────────────────────────────────────────────────────────
def setup_torch():
    """Setup torch - use CUDA if available, otherwise CPU."""
    try:
        import torch
        if torch.cuda.is_available():
            print(f"CUDA available: {torch.cuda.get_device_name(0)}")
            return torch.device('cuda')
        else:
            print("Using CPU PyTorch")
            return torch.device('cpu')
    except Exception as e:
        print(f"Torch not available: {e}")
        return None

device = setup_torch()
import torch  # torch is always available on Kaggle

def dev():
    return device if device is not None else 'cpu'

# ─── Batched GPU Kuramoto ─────────────────────────────────────────────────
class GPKuramoto:
    """Batched Kuramoto settling on GPU. Fixed (non-learnable) coupling K,
    learnable natural frequencies omega. Vectorized over time steps:
    this is the CORE bottleneck of the numpy version (200 sequential steps
    each with an N x N matmul). We batch: one matmul of [N,N] @ [N,B] per step
    where B = number of parallel rollouts (batch of classes)."""

    def __init__(self, n_total, n_in, n_hid, n_out, dt=0.05, settle_steps=200,
                 beta=0.1, batch=64, device=None):
        self.n_total, self.n_in, self.n_hid, self.n_out = n_total, n_in, n_hid, n_out
        self.dt, self.settle_steps, self.beta, self.batch = dt, settle_steps, beta, batch
        self.device = device if device is not None else dev()
        self.idx_in = slice(0, n_in)
        self.idx_hid = slice(n_in, n_in + n_hid)
        self.idx_out = slice(n_in + n_hid, n_total)

        # Sparse layered coupling on GPU
        K = torch.zeros(n_total, n_total, device=device)
        for h in range(n_hid):
            conn = torch.randperm(n_in)[:min(8, n_in)].to(device)
            K[n_in + h, conn] = torch.randn(len(conn), device=device) * 0.5
        for o in range(n_out):
            K[n_in + n_hid + o, n_in:n_in + n_hid] = torch.randn(n_hid, device=device) * 0.5
        self.K = (K + K.T)

        self.omega = torch.ones(n_total, device=device)
        self.omega[self.idx_hid] += torch.randn(n_hid, device=device) * 0.05
        self.omega[self.idx_out] += torch.randn(n_out, device=device) * 0.05

        self.psi_in = torch.rand(n_out, n_in, device=device) * 2 * math.pi
        self.psi_tgt = torch.ones(n_out, n_out, device=device) * math.pi
        self.psi_tgt.fill_diagonal_(0.0)

    @torch.no_grad()
    def settle_batch(self, classes: torch.Tensor) -> torch.Tensor:
        """Settle a batch of input classes in parallel.
        classes: [B] int tensor. Returns phi: [B, n_total]."""
        B = classes.shape[0]
        phi = torch.zeros(B, self.n_total, device=self.device)
        psi_in = self.psi_in[classes]         # [B, n_in]
        psi_tgt = self.psi_tgt[classes]       # [B, n_out]
        K = self.K
        om = self.omega.unsqueeze(0).expand(B, -1)  # [B, N]

        for _ in range(self.settle_steps):
            sp, cp = torch.sin(phi), torch.cos(phi)
            # Batched coupling: K @ sin/cos over batch dimension
            coup = cp * (K @ sp.T).T - sp * (K @ cp.T).T   # [B, N]
            dphi = om + coup
            # Input drive
            dphi[:, self.idx_in] = 10.0 * torch.sin(psi_in - phi[:, self.idx_in])
            # Nudge on output
            dphi[:, self.idx_out] += self.beta * torch.sin(psi_tgt - phi[:, self.idx_out])
            phi = torch.remainder(phi + self.dt * dphi, 2 * math.pi)
        return phi

    @torch.no_grad()
    def ep_grad_batch(self, classes: torch.Tensor):
        """EP gradient: (phi_nudge - phi_free) / beta, batched."""
        p_free = self.settle_batch(classes)
        p_nudge = self.settle_batch(classes)
        return (p_nudge - p_free) / self.beta

    @torch.no_grad()
    def update_omega(self, grad, lr):
        """grad: [B, n_total]. Mean-reduce over batch."""
        g = grad.mean(dim=0)
        self.omega[self.idx_hid] -= lr * g[self.idx_hid]
        self.omega[self.idx_out] -= lr * g[self.idx_out]


# ─── Sparse latent memory on GPU (BDH-style, 100k dims feasible) ──────────
class GPSparseMemory:
    """Sparse latent memory on GPU. Uses top-k indexing for k-WTA so
    latent_dim up to 100k+ is fast (no dense bool ops)."""

    def __init__(self, latent_dim, sparsity=0.05, n_concepts=200, n_in=224, device='cuda'):
        self.dim = latent_dim
        self.n_active = max(1, int(latent_dim * sparsity))
        self.device = device
        # Fixed random projection: [latent_dim, n_in]
        self.proj = torch.randn(latent_dim, n_in, device=device) / math.sqrt(n_in)
        # Concept prototypes as sparse index sets
        self.concept_idx = []
        for _ in range(n_concepts):
            idx = torch.randperm(latent_dim, device=device)[:self.n_active]
            self.concept_idx.append(idx)

    @torch.no_grad()
    def encode(self, pattern: torch.Tensor) -> torch.Tensor:
        """pattern: [B, n_in] -> top-k indices [B, n_active]"""
        act = pattern @ self.proj.T          # [B, latent]
        topk = act.abs().topk(self.n_active, dim=1).indices  # [B, k]
        return topk

    @torch.no_grad()
    def match_concepts(self, topk: torch.Tensor, thresh: float = 0.5):
        """Return list of matched concept indices per batch element.
        Overlap = |topk ∩ concept_idx|."""
        matches = []
        for b in range(topk.shape[0]):
            s = set(topk[b].tolist())
            m = [i for i, ci in enumerate(self.concept_idx)
                 if len(s.intersection(ci.tolist())) > thresh * self.n_active]
            matches.append(m)
        return matches

    @torch.no_grad()
    def hebbian(self, pre_topk: torch.Tensor, post_topk: torch.Tensor,
                assoc_idx: dict, lr=0.1):
        """Sparse Hebbian: store co-activations as (i,j) pairs in dict."""
        B = pre_topk.shape[0]
        for b in range(B):
            for i in pre_topk[b].tolist():
                for j in post_topk[b].tolist():
                    assoc_idx[(i, j)] = assoc_idx.get((i, j), 0.0) + lr


# ─── PAC Conservation Bus on GPU (vectorized over modules) ────────────────
class GPPACBus:
    """Vectorized PAC bus. Residual = ||V - A|| across modules, enforced
    with a single corrective pass instead of a python loop."""

    def __init__(self, n_mod, dim, device='cuda'):
        self.n, self.dim = n_mod, dim
        self.device = device
        self.pot = torch.zeros(n_mod, dim, device=device)
        self.act = torch.zeros(n_mod, dim, device=device)
        self.rw = torch.randn(n_mod, n_mod, dim, device=device) * 0.1

    @torch.no_grad()
    def step(self, m_in: torch.Tensor):
        """m_in: [n_mod, dim]"""
        self.pot = m_in + torch.einsum('jid,jd->id', self.rw, self.act)
        self.act = torch.tanh(self.pot)
        # Single corrective pass: shift actualization toward potential
        resid = self.pot - self.act
        self.act = self.act + 0.5 * resid
        total_res = torch.norm(self.pot - self.act).item()
        return total_res


# ─── Scale Test Configs ───────────────────────────────────────────────────
SCALE_CONFIGS = [
    # (name, n_total, n_in, n_hid, n_out, latent_dim, n_mod, episodes)
    ("base_224",  224,  64, 150, 10, 2000,   4,  50),
    ("mid_512",   512,  128, 364, 20, 10000,  8,  30),
    ("large_1024", 1024, 256, 748, 20, 50000,  8,  20),
    ("xlarge_2048", 2048, 512, 1508, 28, 50000, 16, 10),
    ("xxlarge_4096", 4096, 1024, 3020, 52, 100000, 16, 10),
]

def run_scale_test():
    device_str = str(dev())
    print("=" * 70)
    print("CFA SCALE TEST — GPU-ACCELERATED")
    print(f"Device: {device_str}")
    if torch and torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    print("=" * 70)

    results = {"device": device_str, "configs": []}

    for (name, n_total, n_in, n_hid, n_out, latent_dim, n_mod, episodes) in SCALE_CONFIGS:
        print(f"\n--- Config: {name} (n_osc={n_total}, latent={latent_dim}, n_mod={n_mod}) ---")
        t0 = time.time()

        # Initialize
        kur = GPKuramoto(n_total, n_in, n_hid, n_out, batch=episodes, device=device_str)
        mem = GPSparseMemory(latent_dim, 0.05, min(200, latent_dim // 10), n_in, device=device_str)
        pac = GPPACBus(n_mod, n_total, device=device_str)

        # Bridge
        p2m = torch.randn(n_mod, n_total, n_total, device=device_str) / math.sqrt(n_total)
        m2l = torch.randn(latent_dim, n_total, device=device_str) / math.sqrt(n_total)

        pac_hist, rew_hist, succ_hist = [], [], []

        # Training loop (batched episodes)
        classes = torch.randint(0, n_out, (episodes,), device=device_str)
        goals = torch.randint(0, n_mod, (episodes,), device=device_str)

        for ep in range(episodes):
            # Perceive: batch settle
            phi = kur.settle_batch(classes)          # [B, n_total]
            phi_mean = phi.mean(dim=0)               # [n_total] (episode-representative phase)
            osc_cplx = torch.exp(1j * phi_mean.to(torch.complex64))  # [n_total]
            p2m_c = p2m.to(torch.complex64)
            m_in = torch.stack([
                torch.real(p2m_c[m] @ osc_cplx) for m in range(n_mod)
            ])  # [n_mod, dim]

            # PAC
            res = pac.step(m_in)
            pac_hist.append(res)

            # Latent reasoning (sparse)
            latent_in = m_in.mean(dim=0)             # [n_total]
            latent_in = m2l @ latent_in              # [latent_dim]
            # topk sparse encode
            act_lat = latent_in.abs().topk(mem.n_active).indices

            # Reward: correct if action (argmax module response) matches goal
            action = int(m_in.sum(dim=1).argmax().item())
            goal = int(goals[ep].item())
            r = 1.0 if action == goal else 0.0
            rew_hist.append(r); succ_hist.append(r > 0)

            # Learn: EP gradient update on omega
            eg = kur.ep_grad_batch(classes[:1])
            kur.update_omega(eg, lr=0.01)

        dt = time.time() - t0
        cfg_res = {
            "name": name,
            "n_oscillators": n_total,
            "latent_dim": latent_dim,
            "n_modules": n_mod,
            "episodes": episodes,
            "wall_time_s": dt,
            "time_per_episode_s": dt / episodes,
            "mean_pac": float(np.mean(pac_hist)),
            "final_pac": float(pac_hist[-1]),
            "mean_reward": float(np.mean(rew_hist)),
            "success_rate": float(np.mean(succ_hist)),
        }
        print(f"  wall={dt:.2f}s  ({dt/episodes:.3f}s/ep)")
        print(f"  PAC: mean={cfg_res['mean_pac']:.4e} final={cfg_res['final_pac']:.4e}")
        print(f"  reward={cfg_res['mean_reward']:.3f} success={cfg_res['success_rate']:.2f}")

        results["configs"].append(cfg_res)
        if torch: torch.cuda.empty_cache()

    # Scaling table
    print("\n" + "=" * 70)
    print("SCALING TABLE")
    print("=" * 70)
    print(f"{'Config':<16} {'n_osc':>7} {'latent':>8} {'n_mod':>6} {'wall_s':>8} {'s/ep':>7} {'PAC':>10} {'reward':>7} {'succ':>6}")
    for c in results["configs"]:
        print(f"{c['name']:<16} {c['n_oscillators']:>7} {c['latent_dim']:>8} {c['n_modules']:>6} "
              f"{c['wall_time_s']:>8.2f} {c['time_per_episode_s']:>7.4f} {c['mean_pac']:>10.3e} "
              f"{c['mean_reward']:>7.3f} {c['success_rate']:>6.2f}")

    out_dir = os.environ.get('CFA_OUTPUT_DIR', '/kaggle/working/cfa_scale')
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, 'results.json'), 'w') as f:
        json.dump(results, f, indent=2)

    # CSV
    with open(os.path.join(out_dir, 'scaling_table.csv'), 'w') as f:
        f.write("name,n_oscillators,latent_dim,n_modules,episodes,wall_time_s,time_per_episode_s,mean_pac,final_pac,mean_reward,success_rate\n")
        for c in results["configs"]:
            f.write(f"{c['name']},{c['n_oscillators']},{c['latent_dim']},{c['n_modules']},{c['episodes']},"
                    f"{c['wall_time_s']:.4f},{c['time_per_episode_s']:.6f},{c['mean_pac']:.6e},{c['final_pac']:.6e},"
                    f"{c['mean_reward']:.4f},{c['success_rate']:.4f}\n")

    print("\nSaved /kaggle/working/cfa_scale/results.json + scaling_table.csv")
    return results


if __name__ == '__main__':
    run_scale_test()
