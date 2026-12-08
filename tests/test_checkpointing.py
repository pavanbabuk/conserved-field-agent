"""Tests for deterministic RNG seeding and bit-exact checkpointing (v0.3.0 Track 1)."""

import numpy as np
import pytest

from conserved_field_agent import PACConfig, PAC_TDCA_Integration

DIM = 32
NMOD = 4


def _drive(agent, n_steps, input_seed=1000, rng=None):
    """Feed identical external inputs/rewards to an agent for n_steps.

    Inputs come from a *separate* numpy Generator so the test does not consume
    the agent's internal RNG stream. Rewards are derived from the environment
    (agent state), not from RNG, keeping the comparison fair.

    Pass an existing ``rng`` to continue the same input stream across a
    save/load boundary (required for an apples-to-apples resume comparison).
    """
    if rng is None:
        rng = np.random.default_rng(input_seed)
    flux = 0.0
    rewards = []
    for _ in range(n_steps):
        inputs = [rng.standard_normal(agent.config.module_dim) for _ in range(NMOD)]
        r = -float(np.linalg.norm(agent.module_states[0]))
        agent.step(inputs, np.full(NMOD, r))
        flux = max(flux, agent.pac_bus.flux_violation())
        rewards.append(r)
    return flux, rewards


def _make(seed):
    return PAC_TDCA_Integration(PACConfig(n_modules=NMOD, module_dim=DIM, seed=seed))


# ---------------------------------------------------------------- determinism

def test_same_seed_identical_trajectory():
    """Two agents with the same seed must match exactly over 200 steps."""
    a, b = _make(42), _make(42)
    flux_a, _ = _drive(a, 200)
    flux_b, _ = _drive(b, 200)
    diff = float(np.max(np.abs(a.module_states - b.module_states)))
    assert diff == 0.0, f"same-seed trajectories diverged by {diff}"
    assert np.array_equal(a.pac_bus.routing_logits, b.pac_bus.routing_logits)
    assert flux_a <= 1e-12 and flux_b <= 1e-12


def test_different_seed_diverges():
    """Different seeds must produce different trajectories."""
    a, c = _make(42), _make(43)
    _drive(a, 200)
    _drive(c, 200)
    diff = float(np.max(np.abs(a.module_states - c.module_states)))
    assert diff > 1e-6, f"different seeds produced identical states (diff={diff})"


def test_seeding_does_not_touch_global_rng():
    """Per-instance seeding must not consume or reseed the global numpy RNG.

    NOTE: compare against the *legacy* RandomState stream (np.random.seed +
    np.random.standard_normal), not default_rng -- those are different
    algorithms and produce different values for the same seed.
    """
    np.random.seed(12345)
    expected = np.random.standard_normal(5)

    np.random.seed(12345)
    agent = _make(999)
    _drive(agent, 20)
    got = np.random.standard_normal(5)

    assert np.allclose(got, expected), "agent construction/stepping perturbed global RNG"
    assert isinstance(agent.pac_bus._rng, np.random.Generator)


# -------------------------------------------------------------- resume exact

def test_bit_exact_resume(tmp_path):
    """500 steps -> save -> load -> 500 steps must equal a continuous 1000-step run.

    Both runs draw their inputs from an identically-seeded stream that is
    *continued* across the save/load boundary, so the only difference between
    them is the checkpoint round-trip.
    """
    a = _make(42)
    flux_a, rewards_a = _drive(a, 1000, input_seed=1000)

    b = _make(42)
    shared = np.random.default_rng(1000)          # one stream, consumed in order
    _, rewards_b1 = _drive(b, 500, rng=shared)
    ckpt = b.save(tmp_path / "ckpt.npz")
    assert ckpt.exists()

    b2 = PAC_TDCA_Integration.load(ckpt)
    flux_b, rewards_b2 = _drive(b2, 500, rng=shared)   # continue the SAME stream

    # State / logits bit-identical
    state_diff = float(np.max(np.abs(a.module_states - b2.module_states)))
    logit_diff = float(np.max(np.abs(a.pac_bus.routing_logits - b2.pac_bus.routing_logits)))
    assert state_diff <= 1e-15, f"module_states differ by {state_diff}"
    assert logit_diff <= 1e-15, f"routing_logits differ by {logit_diff}"

    # Flux invariant preserved on both
    assert flux_a <= 1e-12
    assert flux_b <= 1e-12

    # Continuous second-half reward equals resumed second-half reward
    assert np.allclose(rewards_a[500:], rewards_b2, atol=0, rtol=0), \
        "cumulative reward over the resumed 500 steps differs"
    assert b2.step_count == a.step_count == 1000


# ------------------------------------------------------- config round-trip

def test_config_roundtrip(tmp_path):
    """Loaded config must match the original across all PACConfig fields."""
    from dataclasses import asdict

    cfg = PACConfig(n_modules=NMOD, module_dim=DIM, seed=7, reinforce_lr=-0.05)
    agent = PAC_TDCA_Integration(cfg)
    _drive(agent, 10)

    path = agent.save(tmp_path / "cfg.npz")
    loaded = PAC_TDCA_Integration.load(path)

    assert asdict(loaded.config) == asdict(cfg)
    assert loaded.config.seed == 7
    assert loaded.config.routing_mode == cfg.routing_mode
    assert loaded.reward_ema == agent.reward_ema


def test_save_returns_path_with_npz_suffix(tmp_path):
    agent = _make(1)
    p = agent.save(tmp_path / "noext")
    assert str(p).endswith(".npz")
    assert p.exists()


# ------------------------------------------------------------ error handling

def test_load_missing_file_raises(tmp_path):
    with pytest.raises(ValueError, match="not found"):
        PAC_TDCA_Integration.load(tmp_path / "does_not_exist.npz")


def test_load_missing_meta_raises(tmp_path):
    """A .npz without the __meta__ key is not a valid checkpoint."""
    p = tmp_path / "bad.npz"
    np.savez_compressed(p, module_states=np.zeros((NMOD, DIM)))
    with pytest.raises(ValueError, match="__meta__"):
        PAC_TDCA_Integration.load(p)


def test_load_bad_format_version_raises(tmp_path):
    import json

    p = tmp_path / "ver.npz"
    meta = {"format_version": "999", "config": {"n_modules": NMOD, "module_dim": DIM}}
    np.savez_compressed(
        p,
        __meta__=np.array(json.dumps(meta)),
        module_states=np.zeros((NMOD, DIM)),
        global_state=np.zeros(DIM),
        routing_weights=np.zeros((NMOD, NMOD, DIM)),
        potential=np.zeros((NMOD, DIM)),
        actualization=np.zeros((NMOD, DIM)),
    )
    with pytest.raises(ValueError, match="format_version"):
        PAC_TDCA_Integration.load(p)


def test_load_corrupt_config_raises(tmp_path):
    import json
    import warnings

    agent = _make(3)
    path = agent.save(tmp_path / "ok.npz")

    with np.load(path, allow_pickle=False) as d:
        arrays = {k: d[k] for k in d.files if k != "__meta__"}
        meta = json.loads(str(d["__meta__"].item()))
    meta["config"]["nonexistent_field"] = 1
    arrays["__meta__"] = np.array(json.dumps(meta))

    bad = tmp_path / "badcfg.npz"
    np.savez_compressed(bad, **arrays)
    with pytest.raises(ValueError, match="invalid config"):
        PAC_TDCA_Integration.load(bad)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
