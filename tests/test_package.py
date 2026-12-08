"""Tests for conserved-field-agent package.

Defaults under test (post record_010):
  - conservation_mode = "flux"      (column-stochastic routing invariant)
  - routing_mode      = "reinforce" (baseline-subtracted REINFORCE on logits)
"""

import numpy as np
import pytest


def test_import():
    """Test that main package imports work."""
    import conserved_field_agent as cfa
    assert cfa.__version__ == "0.2.0"


def test_pac_config():
    """Test PACConfig instantiation and verified defaults."""
    from conserved_field_agent import PACConfig
    cfg = PACConfig(n_modules=4, module_dim=256)
    assert cfg.n_modules == 4
    assert cfg.module_dim == 256
    # Verified default router / conservation law
    assert cfg.conservation_mode == "flux"
    assert cfg.routing_mode == "reinforce"
    assert cfg.reinforce_lr == -0.05


def test_pac_integration_step():
    """Test PAC_TDCA_Integration step() with various reward shapes (default modes)."""
    from conserved_field_agent import PACConfig, PAC_TDCA_Integration

    cfg = PACConfig(n_modules=4, module_dim=32)
    agent = PAC_TDCA_Integration(cfg)

    inputs = [np.random.randn(cfg.module_dim) for _ in range(cfg.n_modules)]

    for rewards in (np.random.randn(cfg.n_modules), np.random.randn(2),
                    np.random.randn(10), None):
        result = agent.step(inputs, rewards)
        assert 'pac_residual' in result
        # In flux mode pac_residual is the column-stochastic violation
        assert result['pac_residual'] < 1e-12


def test_flux_conservation_invariant():
    """routing weights stay column-stochastic (<1e-12) while learning proceeds."""
    from conserved_field_agent import PACConfig, PAC_TDCA_Integration

    cfg = PACConfig(n_modules=4, module_dim=64)  # defaults: flux + reinforce
    agent = PAC_TDCA_Integration(cfg)

    worst = 0.0
    for _ in range(50):
        inputs = [np.random.randn(cfg.module_dim) for _ in range(cfg.n_modules)]
        rewards = np.full(cfg.n_modules, -np.random.rand())
        agent.step(inputs, rewards)
        worst = max(worst, agent.pac_bus.flux_violation())

    assert worst < 1e-12, f"flux violation {worst} exceeded 1e-12"
    # Column sums must be exactly 1
    col_sums = agent.pac_bus.routing_weights.sum(axis=0)
    assert np.allclose(col_sums, 1.0, atol=1e-12)


def test_reinforce_router_updates_on_reward():
    """routing_logits AND routing_weights genuinely change when reward is supplied."""
    from conserved_field_agent import PACConfig, PAC_TDCA_Integration

    cfg = PACConfig(n_modules=4, module_dim=64)
    agent = PAC_TDCA_Integration(cfg)
    agent.pac_bus.project_routing_weights_flux()
    L0 = agent.pac_bus.routing_logits.copy()
    W0 = agent.pac_bus.routing_weights.copy()

    for k in range(30):
        inputs = [np.random.randn(cfg.module_dim) for _ in range(cfg.n_modules)]
        # Non-constant reward so the baseline-subtracted credit is non-zero
        rewards = np.full(cfg.n_modules, -(0.5 + 0.1 * k))
        agent.step(inputs, rewards)

    dL = np.max(np.abs(agent.pac_bus.routing_logits - L0))
    dW = np.max(np.abs(agent.pac_bus.routing_weights - W0))
    assert dL > 0.0, "routing_logits did not update on reward"
    assert dW > 0.0, "routing_weights did not update on reward"
    assert agent.pac_bus.flux_violation() < 1e-12


def test_reinforce_router_inactive_without_reward():
    """With no reward signal, the REINFORCE router leaves routing untouched."""
    from conserved_field_agent import PACConfig, PAC_TDCA_Integration

    cfg = PACConfig(n_modules=4, module_dim=32)
    agent = PAC_TDCA_Integration(cfg)
    agent.pac_bus.project_routing_weights_flux()
    L0 = agent.pac_bus.routing_logits.copy()

    for _ in range(10):
        inputs = [np.random.randn(cfg.module_dim) for _ in range(cfg.n_modules)]
        agent.step(inputs, None)

    dL = np.max(np.abs(agent.pac_bus.routing_logits - L0))
    assert dL == 0.0, "router updated despite no reward"
    assert agent.pac_bus.flux_violation() < 1e-12


def test_legacy_unprojected_raw_violation():
    """legacy + enforce_projection=False must keep raw violation large (~5), not ~0.

    Regression guard: in legacy mode with projection off, the state must NOT be
    silently clamped to the conservation manifold (that was the record_004/
    record_005 failure mode: projection erases learning).
    """
    from conserved_field_agent import PACConfig, PAC_TDCA_Integration

    cfg = PACConfig(n_modules=4, module_dim=64,
                    conservation_mode="legacy", enforce_projection=False,
                    routing_mode="none")
    np.random.seed(42)
    agent = PAC_TDCA_Integration(cfg)
    raws = []
    for _ in range(50):
        inputs = [np.random.randn(cfg.module_dim) * 1.0 for _ in range(cfg.n_modules)]
        agent.step(inputs, None)
        raws.append(agent.pac_bus.raw_violation())
    final_raw = raws[-1]
    assert final_raw > 1.0, f"raw violation {final_raw} looks silently projected"
    assert np.isfinite(final_raw)


@pytest.mark.parametrize("routing_mode,conservation_mode", [
    ("tdca", "flux"),        # legacy router, new conservation
    ("reinforce", "legacy"),  # new router, legacy conservation
    ("tdca", "legacy"),      # fully legacy
])
def test_legacy_modes_initialize(routing_mode, conservation_mode):
    """Legacy routing/conservation modes still initialize and step cleanly."""
    from conserved_field_agent import PACConfig, PAC_TDCA_Integration

    cfg = PACConfig(n_modules=4, module_dim=32,
                    routing_mode=routing_mode,
                    conservation_mode=conservation_mode)
    agent = PAC_TDCA_Integration(cfg)
    inputs = [np.random.randn(cfg.module_dim) for _ in range(cfg.n_modules)]
    result = agent.step(inputs, np.zeros(cfg.n_modules))
    assert 'pac_residual' in result
    assert np.isfinite(result['pac_residual'])


def test_cfa_config():
    """Test CFAConfig instantiation."""
    from conserved_field_agent import CFAConfig
    cfg = CFAConfig()
    assert cfg.n_oscillators == 224
    assert cfg.n_modules == 4
    assert cfg.module_dim == 224


def test_full_cfa_agent():
    """Test ConservedFieldAgent basic instantiation."""
    from conserved_field_agent import CFAConfig, ConservedFieldAgent
    cfg = CFAConfig(n_states=10, n_actions=4)  # Smaller for faster test
    agent = ConservedFieldAgent(cfg)
    assert agent is not None


def test_kuramoto_config():
    """Test KuramotoConfig instantiation."""
    from conserved_field_agent import KuramotoConfig
    cfg = KuramotoConfig(n_oscillators=128)
    assert cfg.n_oscillators == 128


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
