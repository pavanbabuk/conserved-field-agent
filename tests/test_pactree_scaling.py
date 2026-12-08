"""Regression tests for PACTree O(1) step scaling (record_015 sec 3).

Before the fix, PACTreeNode.get_state() replayed every retained delta (O(T)) and
put_delta() never evicted, so step() cost grew without bound with step count.
These tests lock in the bounded-history / running-accumulator behaviour.
"""

import time
import numpy as np
import pytest

from conserved_field_agent import PACConfig, PAC_TDCA_Integration
from conserved_field_agent.pac_tdca import PACTreeNode

DIM, NMOD = 32, 4


def _make():
    return PAC_TDCA_Integration(
        PACConfig(n_modules=NMOD, module_dim=DIM, conservation_mode="flux",
                  routing_mode="none")
    )


def _step_n(agent, n, rng=None):
    rng = rng or np.random.default_rng(0)
    for _ in range(n):
        agent.step([rng.standard_normal(DIM) for _ in range(NMOD)],
                   np.full(NMOD, -0.5))


# ---------------------------------------------------------------- PACTreeNode

def test_pactree_state_is_exact_accumulator():
    """get_state must equal the exact sum of all deltas ever applied."""
    tree = PACTreeNode(module_dim=8)
    expected = np.zeros(8)
    for i in range(50):
        d = np.full(8, float(i + 1))
        tree.put_delta("k", d)
        expected += d
    assert np.allclose(tree.get_state("k"), expected)


def test_pactree_history_is_bounded():
    """Retained deltas must stay bounded regardless of how many are applied."""
    tree = PACTreeNode(module_dim=8, max_history=10)
    for i in range(500):
        tree.put_delta("k", np.ones(8))
    assert len(tree.deltas) <= 10, f"retained {len(tree.deltas)} deltas (> max_history)"
    assert tree.total_deltas == 500
    # Accumulator still exact even though old deltas were evicted
    assert np.allclose(tree.get_state("k"), np.full(8, 500.0))


def test_get_state_rejects_historical_version():
    """Historical version lookup must raise ValueError, not silently return current state."""
    tree = PACTreeNode(module_dim=8, max_history=4)
    for _ in range(10):
        tree.put_delta("k", np.ones(8))
    # version=None still works (current state)
    assert np.allclose(tree.get_state("k"), np.full(8, 10.0))
    with pytest.raises(ValueError, match="Historical version lookup"):
        tree.get_state("k", version=2)


def test_pactree_get_state_does_not_scan_history():
    """get_state must be O(1): cost must not depend on total_deltas."""
    tree = PACTreeNode(module_dim=32, max_history=16)
    for _ in range(20):
        tree.put_delta("k", np.ones(32))

    def timed(n):
        t0 = time.perf_counter()
        for _ in range(n):
            tree.get_state("k")
        return time.perf_counter() - t0

    early = timed(2000)
    for _ in range(2000):
        tree.put_delta("k", np.ones(32))
    late = timed(2000)
    # Allow generous noise; the point is no linear growth.
    assert late < early * 5 + 0.05, (
        f"get_state slowed from {early:.6f}s to {late:.6f}s "
        "after growing history -> looks O(T)"
    )


# ----------------------------------------------------------- agent-level O(1)

def test_step_latency_stable_at_5000_vs_100():
    """step() at step 5000 must not blow up relative to step 100 (O(1) claim)."""
    agent = _make()
    rng = np.random.default_rng(0)

    # warm up to step 100, then sample a window
    _step_n(agent, 100, rng)
    n_probe = 50
    t0 = time.perf_counter()
    _step_n(agent, n_probe, rng)
    early_per_step = (time.perf_counter() - t0) / n_probe

    # advance to 5000
    _step_n(agent, 5000 - 100 - n_probe, rng)
    assert agent.step_count == 5000

    t0 = time.perf_counter()
    _step_n(agent, n_probe, rng)
    late_per_step = (time.perf_counter() - t0) / n_probe

    ratio = late_per_step / early_per_step if early_per_step > 0 else float('inf')
    assert ratio < 3.0, (
        f"step latency grew {ratio:.2f}x from step~100 to step~5000 "
        f"({early_per_step*1000:.3f}ms -> {late_per_step*1000:.3f}ms) -> not O(1)"
    )


def test_bounded_memory_after_many_steps():
    """Retained delta count must not grow with step count."""
    agent = _make()
    _step_n(agent, 3000)
    retained = len(agent.pactree.deltas)
    assert retained <= agent.pactree.max_history * NMOD, (
        f"retained {retained} deltas after 3000 steps (expected <= "
        f"{agent.pactree.max_history * NMOD})"
    )


# -------------------------------------------------------- flux + checkpointing

def test_flux_and_checkpointing_still_exact():
    """The O(1) fix must not break flux conservation or bit-exact save/load."""
    import tempfile
    from pathlib import Path

    a = PAC_TDCA_Integration(
        PACConfig(n_modules=NMOD, module_dim=DIM, conservation_mode="flux",
                  routing_mode="reinforce", seed=42, reinforce_lr=-0.05)
    )
    rng = np.random.default_rng(7)
    for _ in range(200):
        ins = [rng.standard_normal(DIM) for _ in range(NMOD)]
        r = -float(np.linalg.norm(a.module_states[0]))
        a.step(ins, np.full(NMOD, r))

    assert a.pac_bus.flux_violation() <= 1e-12

    with tempfile.TemporaryDirectory() as td:
        ck = a.save(Path(td) / "ck.npz")
        b = PAC_TDCA_Integration.load(ck)
    assert np.array_equal(a.module_states, b.module_states)
    assert np.array_equal(a.pac_bus.routing_logits, b.pac_bus.routing_logits)
    assert a.step_count == b.step_count


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
