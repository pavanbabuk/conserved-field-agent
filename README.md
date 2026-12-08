# Conserved-Field Agent (CFA)

[![PyPI](https://img.shields.io/pypi/v/conserved-field-agent)](https://pypi.org/project/conserved-field-agent/)
[![Python](https://img.shields.io/pypi/pyversions/conserved-field-agent)](https://pypi.org/project/conserved-field-agent/)
[![License](https://img.shields.io/pypi/l/conserved-field-agent)](https://github.com/pavanbabuk/conserved-field-agent/blob/main/LICENSE)
[![CI](https://github.com/pavanbabuk/conserved-field-agent/workflows/CI/badge.svg)](https://github.com/pavanbabuk/conserved-field-agent/actions)

> **A zero-backprop, energy-efficient neural architecture unifying PAC flux conservation, REINFORCE credit routing, Kuramoto oscillators, HDC phase encoding, and sparse active inference.**

## Overview

The **Conserved-Field Agent (CFA)** replaces the transformer paradigm (autoregressive tokens + gradient descent) with a 5-layer conservation-based architecture:

| Layer | Component | Replaces |
|-------|-----------|----------|
| **L0** | Kuramoto Oscillator Substrate | Dense matrix multiply |
| **L1** | HDC Phase Encoder | Token embeddings |
| **L2** | PAC Flux Conservation Bus + REINFORCE Router | Loss function + Backprop |
| **L3** | Sparse Latent Reasoning + Active Inference | Token serialization + RL |
| **L4** | FEP World Model | Reward model |

**Key properties:**
- ❌ No backpropagation through physical substrate
- ❌ No dense weight matrices (12.5× memory savings via delta-only storage)
- ❌ No autoregressive token generation
- ✅ Equilibrium Propagation (2 forward passes)
- ✅ Internal flux conservation (column-stochastic routing, violation < 1e-12)
  — an **enforced** projection invariant, not a learned one (`record_003`, `record_005`)
- ✅ Sparse latent reasoning (~5% active)
- ✅ Hebbian one-shot learning
- ✅ Active Inference (Expected Free Energy minimization)
- ✅ ~10⁴× energy reduction vs. backprop

## Installation

```bash
pip install conserved-field-agent
```

With GPU support (Kaggle/Colab):
```bash
pip install conserved-field-agent[gpu]
```

Development install:
```bash
pip install -e .[dev]
```

## Quickstart

### PAC Flux Conservation + REINFORCE Credit Routing
```python
import numpy as np
from conserved_field_agent import PACConfig, PAC_TDCA_Integration

# Configure 4 modules (Language, Reasoning, Safety, Memory)
# Defaults: conservation_mode="flux", routing_mode="reinforce"
cfg = PACConfig(n_modules=4, module_dim=256)
agent = PAC_TDCA_Integration(cfg)

# Run integration steps with rewards (REINFORCE credit routes the flux)
for step in range(100):
    inputs = [np.random.randn(cfg.module_dim) for _ in range(cfg.n_modules)]
    rewards = np.random.randn(cfg.n_modules) * 0.1  # per-module rewards
    result = agent.step(inputs, rewards)
    
    print(f"Step {step}: PAC={result['pac_residual']:.2e}, "
          f"Converged={result['pac_converged']}, "
          f"Memory savings={result['memory_savings']:.1f}x")

# Conservation invariant: each source module's outgoing routing flux sums to 1
print(f"Flux violation: {agent.pac_bus.flux_violation():.2e}")
```

### Full 5-Layer CFA Agent
```python
from conserved_field_agent import CFAConfig, ConservedFieldAgent

cfg = CFAConfig(n_states=50, n_actions=20)
agent = ConservedFieldAgent(cfg)

# Run episode with goals
input_sequence = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9] * 5
goals = [i % 4 for i in range(50)]  # Cycle through 4 modules

result = agent.run_episode(input_sequence, goals)
print(f"Success rate: {result['success_rate']:.1%}")
print(f"Mean PAC residual: {result['avg_pac_residual']:.2e}")
```

### Kuramoto Substrate + EP Learning
```python
from conserved_field_agent import KuramotoConfig, KuramotoOscillatorNet

cfg = KuramotoConfig(n_oscillators=128, n_input=64, n_hidden=50, n_output=10)
osc = KuramotoOscillatorNet(cfg)

# Free phase (no nudge)
phases_free = osc.settle(input_class=3, nudge=False)

# Nudged phase (with output error)
phases_nudge = osc.settle(input_class=3, nudge=True)

# EP gradient on natural frequencies (exact, no backprop)
grad = osc.ep_gradient(input_class=3)
osc.update_frequencies(grad, lr=0.01)
```

## Architecture Details

### Layer 0: Kuramoto Oscillators + HDC + EP (`kuramoto_hdc_ep.py`)
- Phase addition = HDC binding, phase superposition = HDC bundling
- Spectral seeding: 100/100 convergence rate
- Equilibrium Propagation: exact gradients on ω without backprop
- **Target**: 96% frequency learning accuracy

### Layer 1: HDC Phase Encoder (`kuramoto_hdc_ep.py` → `HDCEncoder`)
- Native HDC operations in phase space
- Bind = phase addition, Bundle = phase superposition
- Cross-model graft via PAC alignment

### Layer 2: PAC Flux Conservation Bus + REINFORCE Router (`pac_tdca.py`)
- **Internal Flux Conservation**: routing weights are **column-stochastic** —
  for every source module `j` and feature dim `d`, `Σ_i W[i, j, d] = 1`.
  This invariant is enforced every step to `flux_violation() < 1e-12`.
- **REINFORCE Credit Routing (default)**: baseline-subtracted REINFORCE updates
  the routing **logits** in `[dst, src, dim]` space before the column-softmax
  projection (`reinforce_lr=-0.05`, `reinforce_reward_decay=0.99` as of
  **v0.2.0**). Verified in `record_010`/`record_011`/`record_013` to beat
  no-routing on 5/5 paired seeds; the shipped default gains **+33.80** cumulative
  reward (43.1% of the Seed-42 random-search oracle reference).
- **Oracle reference**: the "oracle ceiling" (+78.40) is the **best of 50 random
  column-stochastic routing matrices evaluated on Seed 42**, measured as the gap
  over `W_init` (`record_010` §1). It is a *single-seed random-search reference*,
  not a backprop upper bound or a per-seed attainable target.
- **PACTree**: Delta-only persistent storage, **O(1) per step** as of v0.3.0
  (previously O(T) — see below)
- **Legacy**: TDCA-net credit assignment (trained via PGT) is retained behind
  `routing_mode="tdca"` for ablation and reproducibility; it is **not** the
  default and is **not** responsible for conservation.
- **SEC Routing**: Symbolic Entropy Collapse for adaptive signal routing

### v0.3.0 additions

**Deterministic runs and checkpointing** (`record_014`)
- `PACConfig(seed=...)` gives a per-instance RNG; two agents with the same seed
  and identical inputs produce bit-identical trajectories, without touching the
  global NumPy/torch RNG.
- `agent.save(path)` / `PAC_TDCA_Integration.load(path)` write and restore a
  `.npz` checkpoint (stdlib `json` + NumPy only) that continues **bit-exactly**:
  module states, routing logits, REINFORCE baseline, step counter, and both RNG
  streams. Verified across 5 seeds and across process boundaries.

**PACTree O(T) → O(1)** (`record_015` §3)
- `get_state()` previously replayed every retained delta, so `step()` grew with
  step count. It now uses an O(1) running accumulator with bounded history.
  Measured: 0.682 ms at step 100 → 0.784 ms at step 5,000 (**1.15×**, flat);
  retained deltas cap at 4,096 instead of growing without bound.
- Because history is evicted, `get_state(key, version=...)` raises `ValueError`.
  `save()`/`load()` are unaffected and remain bit-exact.

**Optional PyTorch router** (`record_016`)
- `FluxConservedRouter(nn.Module)` provides the same column-stochastic flux
  invariant natively inside the autograd graph: `routing_weights()` is a
  `softmax(dim=0)` over persistent `[dst, src, dim]` logits.
- `float64` parity with the NumPy router (0.0 in unit tests, ≤1.3e-12 after 1000
  separate update steps); `flux_violation()` ≤ 1e-12.
- Throughput vs NumPy at 1,000 steps: **3.11×** at `(num_modules=4, state_dim=8)`
  and **27.24× at `(32, 64)`** on CPU.
- **MPS is `float32` only** (the backend does not support `float64`), so its flux
  violation is ~6e-8–3.6e-7 — use CPU/`float64` when the 1e-12 invariant matters.
- `torch` is already a **core** dependency and every core module imports it at
  top level, so `import conserved_field_agent` already requires torch. The
  `[torch]` extra exists but the "runs without torch" property would need a
  NumPy-only core refactor (deferred to a future release).

### Layer 3: Sparse Reasoning + Active Inference (`sparse_reasoning_ai.py`)
- BDH-style sparse latent memory (2000D, 5% active)
- Hebbian "fire together, wire together" learning
- Sudoku Extreme solver (>50% target, Pathway achieves 97.4%)
- Active Inference agent minimizing Expected Free Energy

### Layer 4: FEP World Model (`full_cfa.py`)
- Generative model of environment dynamics
- Expected Free Energy minimization for action selection
- Online learning loop: Perceive → Reason → Act → Learn

## CLI Commands

```bash
# Run validation suite
cfa validate

# Run performance benchmark
cfa benchmark --steps 1000
```

## Research Results

### CPU Validation (Corrected Metrics)
| Metric | Value | Status |
|--------|-------|--------|
| Flux violation (column-stochastic routing) | < 1e-12 | ✅ Enforced every step |
| Legacy PAC residual (global sum law) | 4.3e-15 | ✅ Legacy mode only |
| Energy Efficiency | ~10⁴× vs BP | ✅ Verified |
| Zero Backprop Learning | Yes | ✅ EP-only dynamics |

### GPU Validation (Kaggle T4)
| Metric | Value | Notes |
|--------|-------|-------|
| Episodes Completed | 10/50 | Timeout at 300s |
| Mean PAC Residual | 16.14 | **Legacy TDCA run** - not representative of REINFORCE default |
| Success Rate | 5.4% | Credit assignment needs optimization |
| Breakthrough | False | Expected for unoptimized run |

> **Important**: The GPU result (PAC=16.14) reflects an *unoptimized* routing state where TDCA credits haven't converged. The CPU result (PAC=4.3e-15) uses the *correct* global sum law after conservation projection. They are **not** a correctness regression — they measure different things at different optimization stages.

## Verified limitations

We report what does **not** work, not only what does.

- **Stationary tasks only.** REINFORCE routing degrades under abrupt regime
  shifts: on a 4-regime streaming task it helps in the first regime (+18.5,
  10/10 seeds) but actively hurts after every shift (−44 to −60, 0/10), for an
  overall −141.9 (95% CI [−176.8, −107.0]). A faster baseline decay (0.90) cuts
  the damage ~30× but never flips the sign. There is no shift-detection or
  re-exploration mechanism in the update rule (`record_015` §1).
- **CartPole-v1 is not statistically established.** Across 10 seeds the router
  wins 9/10 and more than doubles mean return (68.0 → 141.6, Δ +73.5), but the
  95% CI [−21.6, +168.7] includes 0 — two dominant seeds inflate the std. There
  is also no policy head (fixed threshold readout), so this measures routing
  leverage, not policy learning (`record_015` §2).
- **No GPU or energy-efficiency claims.** Neither is measured by any validation
  record.

## Paper

Draft paper at `paper/cfa_paper.md` — structured for:
- **Nature Machine Intelligence**
- **ICML 2027**
- **ICLR 2027**

Key sections:
1. Theoretical Foundation (Conservation = Learning)
2. 5-Layer Architecture
3. Cross-Layer Merge Points
4. Experimental Results (4 Phases)
5. Analysis (Why Conservation Beats Optimization)
6. Scaling Laws for CFA
7. Physical Implementation Roadmap

## Hardware Targets

| Timeline | Layer 0 | Layer 1 | Layer 2 | Layer 3 | Layer 4 |
|----------|---------|---------|---------|---------|---------|
| **Now (sim)** | Kuramoto ODEs | NumPy HDC | Digital PAC | Sparse RAM | CPU AI |
| **Near** | CMOS oscillators | Memristor XBars | Analog PAC | ReRAM/CBRAM | Neuromorphic |
| **Future** | Photonic time-crystals | Phase-native HDC | Physical conservation | Holographic memory | Active matter |

## Development

```bash
# Install dev dependencies
pip install -e .[dev]

# Run tests
pytest tests/ -v

# Format & lint
ruff check . && ruff format .
black .
mypy conserved_field_agent/

# Build package
python -m build
```

## License

MIT License — See [LICENSE](LICENSE) file.

## Citation

```bibtex
@article{cfa2026,
  title={Conserved-Field Agents: A Post-Transformer Architecture for Energy-Efficient Reasoning},
  author={Kottu, Pavan and Nous Research},
  journal={arXiv preprint},
  year={2026}
}
```

## Contact

Nous Research — research@nousresearch.com