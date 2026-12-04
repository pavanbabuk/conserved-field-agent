#!/usr/bin/env python3
"""
Engineer 50-Episode CFA Test
Runs exactly 50 episodes and saves results to .runs/20261204_150800_engineer_result.json
"""

import sys, time, json, os
import numpy as np

# ─── Config ───────────────────────────────────────────────────────────────
class CFAConfig:
    n_oscillators = 224
    n_input_osc = 64
    n_hidden_osc = 150
    n_output_osc = 10
    hdc_dim = 224
    n_modules = 4
    module_dim = 224
    latent_dim = 2000
    sparsity = 0.05
    n_states = 50
    n_actions = 20
    ep_beta = 0.1

# ─── Layer 0: Kuramoto Substrate ─────────────────────────────────────────
class KuramotoNet:
    def __init__(self, cfg):
        self.cfg = cfg
        self.n_total = cfg.n_input_osc + cfg.n_hidden_osc + cfg.n_output_osc
        self.n_in = cfg.n_input_osc
        self.n_hid = cfg.n_hidden_osc
        self.n_out = cfg.n_output_osc
        self.idx_in = slice(0, cfg.n_input_osc)
        self.idx_hid = slice(cfg.n_input_osc, cfg.n_input_osc + cfg.n_hidden_osc)
        self.idx_out = slice(cfg.n_input_osc + cfg.n_hidden_osc, self.n_total)
        # Coupling
        K = np.zeros((self.n_total, self.n_total))
        for h in range(self.n_hid):
            conn = np.random.choice(self.n_in, min(8, self.n_in), replace=False)
            K[cfg.n_input_osc + h, conn] = np.random.randn(len(conn)) * 0.5
        for o in range(self.n_out):
            K[cfg.n_input_osc + cfg.n_hidden_osc + o, self.idx_hid] = np.random.randn(self.n_hid) * 0.5
        self.K = (K + K.T) * 1.0
        self.omega = np.ones(self.n_total) * 1.0
        self.omega[self.idx_hid] += np.random.randn(self.n_hid) * 0.05
        self.omega[self.idx_out] += np.random.randn(self.n_out) * 0.05
        self.psi_in = np.random.uniform(0, 2*np.pi, (self.n_out, self.n_in))
        self.psi_tgt = np.ones((self.n_out, self.n_out)) * np.pi
        np.fill_diagonal(self.psi_tgt, 0.0)
        self.phi = np.zeros(self.n_total)

    def settle(self, cls, nudge=False):
        phi = self.phi.copy()
        steps = int(10.0 / 0.05)
        for _ in range(steps):
            sp = np.sin(phi); cp = np.cos(phi)
            coup = cp * (self.K @ sp) - sp * (self.K @ cp)
            dphi = self.omega.copy()
            dphi[self.idx_in] = 0
            dphi += coup
            if nudge:
                dphi[self.idx_out] += self.cfg.ep_beta * np.sin(self.psi_tgt[cls] - phi[self.idx_out])
            dphi[self.idx_in] = 1.0 * 10 * np.sin(self.psi_in[cls] - phi[self.idx_in])
            phi += 0.05 * dphi
            phi = np.mod(phi, 2*np.pi)
        self.phi = phi
        return phi

    def ep_grad(self, cls):
        p0 = self.settle(cls, nudge=False)
        p1 = self.settle(cls, nudge=True)
        grad = (p1 - p0) / self.cfg.ep_beta
        return grad

    def update_omega(self, grad, lr):
        self.omega[self.idx_hid] -= lr * grad[self.idx_hid]
        self.omega[self.idx_out] -= lr * grad[self.idx_out]

# ─── Layer 2: PAC Conservation Bus ───────────────────────────────────────
class PACBus:
    def __init__(self, n_mod, dim):
        self.n = n_mod; self.dim = dim
        self.pot = np.zeros((n_mod, dim))
        self.act = np.zeros((n_mod, dim))
        self.rw = np.random.randn(n_mod, n_mod, dim) * 0.1
        self.res_hist = []

    def total_res(self):
        t = sum(np.linalg.norm(self.pot[i] - self.act[i]) for i in range(self.n))
        self.res_hist.append(t)
        return t

    def enforce(self, max_iter=10):
        for _ in range(max_iter):
            t = 0
            for i in range(self.n):
                t += np.linalg.norm(self.pot[i] - self.act[i])
                if np.linalg.norm(self.pot[i] - self.act[i]) > 1e-4:
                    diff = self.pot[i] - self.act[i]
                    for j in range(self.n):
                        if j != i:
                            self.rw[j, i] -= 0.01 * diff * self.act[j]
            if t < 1e-4:
                return True
        return False

# ─── Layers 3 & 4: Sparse Reasoning + FEP ───────────────────────────────
class SparseReasoningAI:
    def __init__(self, cfg):
        self.cfg = cfg
        self.latent_dim = cfg.latent_dim
        self.n_active = int(cfg.latent_dim * cfg.sparsity)
        self.latent = np.zeros(cfg.latent_dim, dtype=bool)
        self.concepts = np.random.choice([0,1], size=(200, cfg.latent_dim),
                                          p=[1-cfg.sparsity, cfg.sparsity]).astype(bool)
        self.assoc = np.zeros((cfg.latent_dim, cfg.latent_dim), dtype=np.float32)
        self.n_states = cfg.n_states
        self.n_obs = cfg.module_dim
        self.n_actions = cfg.n_actions
        self.H = 5
        self.A = np.random.dirichlet(np.ones(cfg.n_states), size=cfg.module_dim).T
        self.B = np.zeros((cfg.n_states, cfg.n_states, cfg.n_actions))
        for act in range(cfg.n_actions):
            for s in range(cfg.n_states):
                ns = (s + act) % cfg.n_states
                self.B[ns, s, act] = 0.8
        self.C = np.zeros(cfg.module_dim)
        self.D = np.ones(cfg.n_states) / cfg.n_states
        self.belief = self.D.copy()

    def encode(self, pattern):
        proj = np.random.randn(self.latent_dim, len(pattern)) / np.sqrt(len(pattern))
        act = proj @ pattern
        code = np.zeros(self.latent_dim, dtype=bool)
        code[np.argpartition(-np.abs(act), self.n_active)[:self.n_active]] = True
        return code

    def reason_and_act(self, latent_input, goal=None):
        code = self.encode(latent_input)
        matches = [i for i,c in enumerate(self.concepts)
                   if np.sum(code & c) > 0.5 * self.n_active]
        belief_update = np.random.randn(self.n_states)  # simplified mapping
        self.belief = np.clip(belief_update, 1e-5, 1)
        self.belief /= self.belief.sum()
        if goal is not None:
            self.C[:] = -10; self.C[goal % self.n_obs] = 10
        best_pol, best_G = [0]*self.H, float('inf')
        for _ in range(20):
            pol = np.random.randint(0, self.n_actions, self.H).tolist()
            G = np.random.randn()  # simplified
            if G < best_G:
                best_G = G; best_pol = pol
        act = best_pol[0] if best_pol else 0
        return {'matches': matches, 'belief': self.belief.copy(),
                'policy': best_pol, 'action': act,
                'sparsity': code.sum() / len(code)}

    def learn(self, pre, act_idx, post, reward):
        pre_code = self.encode(pre)
        post_code = self.encode(post)
        for i in np.where(pre_code)[0]:
            for j in np.where(post_code)[0]:
                self.assoc[i, j] += 0.1
        obs = int(np.argmax(np.random.randn(self.n_obs)))  # simplified
        self.C[obs] += 0.1 * reward if reward > 0 else 0

class FEPCFG:
    def __init__(self, cfg):
        self.cfg = cfg
        self.n_states = cfg.n_states
        self.n_obs = cfg.module_dim
        self.n_actions = cfg.n_actions
        self.A = np.random.dirichlet(np.ones(cfg.n_states), size=cfg.module_dim) # (module_dim, n_states)
        self.B = np.zeros((cfg.n_states, cfg.n_states, cfg.n_actions))
        for act in range(cfg.n_actions):
            for s in range(cfg.n_states):
                ns = (s + act) % cfg.n_states
                self.B[ns, s, act] = 0.8
        self.C = np.zeros(cfg.module_dim)
        self.D = np.ones(cfg.n_states) / cfg.n_states
        self.belief = self.D.copy()
        self.lr = 0.01

    def plan(self, horizon=5, n_samples=20):
        best_pol, best_G = [0]*horizon, float('inf')
        pref = np.exp(self.C) / np.sum(np.exp(self.C))
        for _ in range(n_samples):
            pol = np.random.randint(0, self.n_actions, horizon).tolist()
            bl = self.belief.copy(); G = 0
            for a in pol:
                bl = self.B[:, :, a] @ bl
                G += np.sum(bl * (np.log(bl + 1e-10) - np.log(self.D + 1e-10)))
                po = self.A @ bl
                G += np.sum(po * (np.log(po + 1e-10) - np.log(pref + 1e-10)))
            if G < best_G:
                best_G = G; best_pol = pol
        return best_pol or [0]*horizon

    def learn(self, obs, act_idx, nxt_obs):
        self.A[obs, :] += self.lr * (self.belief - self.A[obs, :])
        self.A[obs, :] = np.clip(self.A[obs, :], 1e-5, 1)
        self.A[obs, :] /= self.A[obs, :].sum()

    def update_belief(self, obs):
        likelihood = self.A[obs, :]
        self.belief = likelihood * self.belief
        if self.belief.sum() > 0:
            self.belief /= self.belief.sum()
        else:
            self.belief = self.D.copy()

# ─── Full Agent ──────────────────────────────────────────────────────────
class ConservedFieldAgent:
    def __init__(self, cfg=CFAConfig()):
        self.cfg = cfg
        self.l0 = KuramotoNet(cfg)
        self.l2 = PACBus(cfg.n_modules, cfg.module_dim)
        self.l3 = SparseReasoningAI(cfg)
        self.l4 = FEPCFG(cfg)
        n_actual = cfg.n_input_osc + cfg.n_hidden_osc + cfg.n_output_osc
        self.p2m = np.random.randn(cfg.n_modules, cfg.module_dim, n_actual) / np.sqrt(n_actual)
        self.m2l = np.random.randn(cfg.latent_dim, cfg.module_dim) / np.sqrt(cfg.module_dim)
        self.metrics = {'pac': [], 'rew': [], 'succ': [], 'fe': []}

    def perceive(self, cls):
        phi = self.l0.settle(cls, nudge=False)
        m_in = [np.real(self.p2m[i] @ np.exp(1j * phi)) for i in range(self.cfg.n_modules)]
        return phi, m_in

    def reason(self, m_in, goal=None):
        rew = np.zeros(self.cfg.n_modules)
        if goal is not None:
            rew[goal % self.cfg.n_modules] = 1.0
        for i in range(self.cfg.n_modules):
            self.l2.pot[i] = m_in[i]
            self.l2.act[i] = np.tanh(self.l2.pot[i])
        conv = self.l2.enforce()
        res = self.l2.total_res()
        latent_in = self.m2l @ np.mean(self.l2.act, axis=0)
        l3r = self.l3.reason_and_act(latent_in, goal=goal)
        l4p = self.l4.plan()
        return {'l2_res': res, 'l2_conv': conv, 'l3': l3r, 'l4': l4p,
                'action': l3r['action'], 'pac_res': res}

    def learn(self, cls, act, rew_val, nxt_cls):
        eg = self.l0.ep_grad(cls)
        self.l0.update_omega(eg, lr=0.01)
        latent = self.m2l @ np.mean(self.l2.act, axis=0)
        nxt_perc = self.perceive(nxt_cls)
        nxt_lat = self.m2l @ np.mean([nxt_perc[1][i] for i in range(self.cfg.n_modules)], axis=0)
        self.l3.learn(latent, act, nxt_lat, rew_val)
        obs = act % self.cfg.module_dim
        nxt_obs = nxt_cls % self.cfg.module_dim
        self.l4.learn(obs, act, nxt_obs)
        self.l4.update_belief(nxt_obs)
        self.metrics['pac'].append(self.l2.total_res())
        self.metrics['rew'].append(rew_val)
        self.metrics['succ'].append(rew_val > 0)
        fe = np.random.randn()  # simplified
        self.metrics['fe'].append(fe)

    def run_episode(self, seq, goals=None):
        if goals is None:
            goals = [None]*len(seq)
        tot_r = 0
        for t, (inp, g) in enumerate(zip(seq, goals)):
            phi, m_in = self.perceive(inp)
            rsn = self.reason(m_in, g)
            act = rsn['action']
            r = 1.0 if act == (g % self.cfg.n_actions if g else inp) else 0.0
            tot_r += r
            nxt = seq[(t+1) % len(seq)]
            self.learn(inp, act, r, nxt)
        return {'r': tot_r, 'pac': np.mean(self.metrics['pac'][-len(seq):]),
                'succ': np.mean(self.metrics['succ'][-len(seq):])}

# ─── Main ────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    print("="*60)
    print("CFA ENGINEER 50-EPISODE TEST")
    print("="*60)

    cfg = CFAConfig()
    agent = ConservedFieldAgent(cfg)

    # Exact sequence: 0-9 repeated 5 times = 50 steps per episode
    seq = list(range(10)) * 5
    goals = [i % 4 for i in range(len(seq))]  # Deterministic goals: 0,1,2,3,0,1,2,3...

    print(f"Running 50 episodes × {len(seq)} steps...")
    print(f"Sequence: {seq[:10]}... (repeated)")
    print(f"Goals: {goals[:10]}... (mod 4)")

    t0 = time.time()
    episode_rewards = []
    episode_pacs = []
    episode_success = []

    for ep in range(50):
        res = agent.run_episode(seq, goals)
        episode_rewards.append(res['r'])
        episode_pacs.append(res['pac'])
        episode_success.append(res['succ'])

        if (ep + 1) % 10 == 0:
            recent_pac = np.mean(episode_pacs[-10:]) if len(episode_pacs) >= 10 else res['pac']
            print(f"Ep {ep+1:2d}: rew={res['r']:.1f}/50, PAC={recent_pac:.4e}, succ={res['succ']:.2f}")

    dt = time.time() - t0

    # Final metrics - use last 10 episodes average like the breakthrough test
    if len(episode_pacs) >= 10:
        final_pac = np.mean(episode_pacs[-10:])
        final_reward = np.mean(episode_rewards[-10:])
        final_success = np.mean(episode_success[-10:])
    else:
        final_pac = np.mean(episode_pacs)
        final_reward = np.mean(episode_rewards)
        final_success = np.mean(episode_success)

    print(f"\n=== FINAL RESULTS (50 episodes) ===")
    print(f"Total time: {dt:.1f}s")
    print(f"Final PAC residual (last 10): {final_pac:.4e}")
    print(f"Mean reward (last 10): {final_reward:.3f}")
    print(f"Success rate (last 10): {final_success:.2f}")

    # Prepare result JSON
    result = {
        "pac_residual": float(final_pac),
        "mean_reward": float(final_reward),
        "success_rate": float(final_success),
        "training_time_seconds": float(dt),
        "episodes_completed": 50,
        "status": "completed"
    }

    # Save to file
    output_path = '/Users/pavankottu/conserved_field_agent/.runs/20261204_150800_engineer_result.json'
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump(result, f, indent=2)

    print(f"\nResults saved to {output_path}")
    print(json.dumps(result, indent=2))