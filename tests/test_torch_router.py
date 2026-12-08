"""Tests for the optional PyTorch FluxConservedRouter (record_016).

Skipped cleanly when torch is unavailable (pytest.importorskip).
"""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from conserved_field_agent.torch_router import (  # noqa: E402
    FluxConservedRouter,
    numpy_parity_weights,
)

M, D = 4, 8


def _router(**kw):
    kw.setdefault("num_modules", M)
    kw.setdefault("state_dim", D)
    kw.setdefault("dtype", torch.float64)
    kw.setdefault("seed", 42)
    return FluxConservedRouter(**kw)


# --------------------------------------------------------- flux conservation

def test_flux_violation_below_1e12_float64():
    r = _router()
    v = float(r.flux_violation().detach())
    assert v <= 1e-12, f"flux violation {v} exceeds 1e-12 in float64"


def test_weights_are_column_stochastic():
    r = _router()
    w = r.routing_weights().detach()
    col = w.sum(dim=0)                      # (M, D) sums over dst
    assert torch.allclose(col, torch.ones_like(col), atol=1e-12)
    assert (w >= 0).all(), "weights must be non-negative"


# ------------------------------------------------------------- numpy parity

def test_weight_parity_with_numpy():
    r = _router()
    np_w = numpy_parity_weights(r.routing_logits.detach().numpy())
    t_w = r.routing_weights().detach().numpy()
    assert np.allclose(np_w, t_w, atol=1e-15), \
        f"weight parity max diff {np.abs(np_w - t_w).max()}"


def test_forward_parity_with_numpy():
    """Forward pass must match the NumPy einsum with identical logits/states."""
    r = _router()
    x = torch.randn(M, D, dtype=torch.float64, generator=torch.Generator().manual_seed(7))
    np_w = numpy_parity_weights(r.routing_logits.detach().numpy())
    np_out = np.einsum("ijd,jd->id", np_w, x.numpy())
    t_out = r(x).detach().numpy()
    assert np.allclose(np_out, t_out, atol=1e-15), \
        f"forward parity max diff {np.abs(np_out - t_out).max()}"


def test_forward_parity_batched():
    r = _router()
    x = torch.randn(3, M, D, dtype=torch.float64,
                    generator=torch.Generator().manual_seed(11))
    np_w = numpy_parity_weights(r.routing_logits.detach().numpy())
    np_out = np.einsum("ijd,bjd->bid", np_w, x.numpy())
    t_out = r(x).detach().numpy()
    assert np.allclose(np_out, t_out, atol=1e-15)


# --------------------------------------------------------------- autograd

def test_backward_produces_finite_nonzero_grads():
    r = _router()
    r.zero_grad()
    x = torch.randn(M, D, dtype=torch.float64,
                    generator=torch.Generator().manual_seed(3))
    loss = (r(x) ** 2).sum()
    loss.backward()
    g = r.routing_logits.grad
    assert g is not None, "no gradient produced"
    assert torch.isfinite(g).all(), "gradient contains non-finite values"
    assert float(g.abs().sum()) > 0.0, "gradient is all zeros"


# ----------------------------------------------------------------- shapes

def test_unbatched_shape():
    r = _router()
    x = torch.zeros(M, D, dtype=torch.float64)
    assert tuple(r(x).shape) == (M, D)


def test_batched_shape():
    r = _router()
    x = torch.zeros(5, M, D, dtype=torch.float64)
    assert tuple(r(x).shape) == (5, M, D)


def test_wrong_shape_raises():
    r = _router()
    with pytest.raises(ValueError, match="must be"):
        r(torch.zeros(2, 3, 4, 5, dtype=torch.float64))


def test_wrong_module_count_raises():
    r = _router()
    with pytest.raises(ValueError, match="expected 4 modules"):
        r(torch.zeros(3, D, dtype=torch.float64))


# --------------------------------------------------------- reinforce_step

def test_reinforce_step_updates_logits_and_preserves_flux():
    r = _router()
    before = r.routing_logits.detach().clone()
    credit = r.reinforce_step(-1.0)
    assert float(credit) != 0.0
    assert not torch.equal(before, r.routing_logits), "logits did not change"
    assert float(r.flux_violation().detach()) <= 1e-12
    assert int(r.step_count.item()) == 1


def test_reinforce_step_respects_lr_and_decay():
    r = _router()
    r.reinforce_step(-1.0, lr=-0.05, decay=0.99)
    # EMA after one step: 0.99*0 + 0.01*(-1) = -0.01
    assert abs(float(r.reward_ema) - (-0.01)) < 1e-12


# ------------------------------------------------------------ import guard

def test_core_import_does_not_require_torch_router():
    """The package must expose FluxConservedRouter without breaking core import."""
    import conserved_field_agent as cfa
    assert hasattr(cfa, "PACConfig")
    assert "FluxConservedRouter" in cfa.__all__


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
