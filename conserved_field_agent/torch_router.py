"""Optional PyTorch implementation of the flux-conserved router.

This module is an *optional* accelerator/autograd-friendly counterpart to the
NumPy router in :mod:`conserved_field_agent.pac_tdca`. It does **not** replace
the NumPy path, which remains the core runtime and the default.

Flux conservation invariant (identical to the NumPy implementation):
    routing logits live in ``[dst, src, dim]`` space and weights are a softmax
    over the destination axis (0), so for every source module ``j`` and feature
    dim ``d``:

        sum_i W[i, j, d] == 1        (column-stochastic)

Because softmax over axis 0 is exactly normalised in floating point, the
deviation is at machine-epsilon level; ``flux_violation()`` reports the scalar
max column-sum deviation.

Requires ``torch``. Install with::

    pip install conserved-field-agent[torch]
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn

__all__ = ["FluxConservedRouter"]


class FluxConservedRouter(nn.Module):
    """Column-stochastic routing layer with a flux-conservation invariant.

    Parameters
    ----------
    num_modules:
        Number of modules ``M``.
    state_dim:
        Feature dimension ``D`` per module.
    dtype:
        Torch dtype for the parameters. Use ``torch.float64`` for exact
        conservation to ``1e-12``; ``float32`` gives ~1e-7.
    seed:
        Optional seed for the initial ``routing_logits``.
    """

    def __init__(
        self,
        num_modules: int,
        state_dim: int,
        dtype: torch.dtype = torch.float64,
        seed: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.num_modules = int(num_modules)
        self.state_dim = int(state_dim)
        self.dtype = dtype

        if seed is not None:
            g = torch.Generator().manual_seed(int(seed))
        else:
            g = None
        init = torch.randn(
            self.num_modules, self.num_modules, self.state_dim,
            dtype=dtype, generator=g,
        ) * 0.1
        # Persistent learnable logits: [dst, src, dim]
        self.routing_logits = nn.Parameter(init)

        # REINFORCE baseline state (EMA of task reward)
        self.register_buffer("reward_ema", torch.zeros((), dtype=dtype))
        self.register_buffer("step_count", torch.zeros((), dtype=torch.long))

    # ------------------------------------------------------------------ core

    def routing_weights(self) -> torch.Tensor:
        """Column-stochastic weights: softmax over the destination axis (0).

        Shape ``(M, M, D)`` = ``[dst, src, dim]``; ``sum over dst == 1``.
        """
        return torch.softmax(self.routing_logits, dim=0)

    def flux_violation(self) -> torch.Tensor:
        """Scalar max deviation of column sums from 1 (``|sum_dst W - 1|``)."""
        col_sums = self.routing_weights().sum(dim=0)          # (M, D)
        return (col_sums - 1.0).abs().max()

    def forward(self, module_states: torch.Tensor) -> torch.Tensor:
        """Conserved flux-routed state update.

        ``module_states`` shape ``(M, D)`` or ``(B, M, D)``. Returns the routed
        contribution with the same shape: for each destination ``i``,

            out[..., i, :] = sum_j W[i, j, :] * states[..., j, :]

        i.e. information flows from source ``j`` to destination ``i`` weighted by
        the column-stochastic routing weights.
        """
        if module_states.dim() == 2:
            states = module_states.unsqueeze(0)
            squeeze = True
        elif module_states.dim() == 3:
            states = module_states
            squeeze = False
        else:
            raise ValueError(
                "module_states must be (M, D) or (B, M, D); got shape "
                f"{tuple(module_states.shape)}"
            )

        m_state = states.shape[1]
        if m_state != self.num_modules:
            raise ValueError(
                f"expected {self.num_modules} modules, got {m_state}"
            )
        if states.shape[2] != self.state_dim:
            raise ValueError(
                f"expected state_dim {self.state_dim}, got {states.shape[2]}"
            )

        w = self.routing_weights().to(dtype=states.dtype)   # (M, M, D)
        # einsum: out[b, i, d] = sum_j w[i, j, d] * states[b, j, d]
        out = torch.einsum("ijd,bjd->bid", w, states)
        return out.squeeze(0) if squeeze else out

    # ------------------------------------------------------------- reinforce

    @torch.no_grad()
    def reinforce_step(
        self,
        reward,
        lr: float = -0.05,
        decay: float = 0.99,
        activity: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Baseline-subtracted REINFORCE update on the routing logits.

        Mirrors the NumPy router: ``credit = reward - reward_ema`` and
        ``logits[0, j, d] += lr * credit * |activity[j, d]|``. Flux conservation
        is preserved automatically because weights are always a softmax of the
        logits.

        ``activity`` defaults to ``|logits.detach()|`` when not supplied (a
        stand-in for module activity). Returns the scalar credit applied.
        """
        r = torch.as_tensor(reward, dtype=self.routing_logits.dtype)
        self.reward_ema.mul_(decay).add_(r, alpha=(1.0 - decay))
        credit = r - self.reward_ema

        act = self.routing_logits.detach().abs() if activity is None else activity
        delta = torch.zeros_like(self.routing_logits)
        delta[0] = lr * credit * act[0]
        self.routing_logits.add_(delta)
        self.step_count.add_(1)
        return credit.detach()

    # --------------------------------------------------------------- helpers

    def extra_repr(self) -> str:
        return (
            f"num_modules={self.num_modules}, state_dim={self.state_dim}, "
            f"dtype={self.dtype}"
        )

    @torch.no_grad()
    def flux_violation_python(self) -> float:
        """``flux_violation()`` as a Python float (avoids tensor sync ordering)."""
        return float(self.flux_violation().item())


def numpy_parity_weights(logits):
    """Reference NumPy softmax over axis 0, for parity tests.

    Kept here so tests compare against an independent implementation rather than
    importing the numpy router's internals.
    """
    import numpy as np

    z = np.asarray(logits, dtype=np.float64)
    z = z - z.max(axis=0, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=0, keepdims=True)
