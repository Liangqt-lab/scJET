"""Numerical solvers for scJET velocity-field sampling."""

from __future__ import annotations

try:  # pragma: no cover - exercised in full environments
    import torch
except Exception:  # pragma: no cover
    torch = None


def require_torch() -> None:
    if torch is None:
        raise ImportError("Diffusion solvers require PyTorch.")


def euler_step(
    x: "torch.Tensor",
    t: "torch.Tensor",
    dt: float,
    velocity: "torch.Tensor",
) -> "torch.Tensor":
    """Euler update for reverse integration."""
    require_torch()
    return x - dt * velocity


def heun_step(
    model,
    x: "torch.Tensor",
    t: "torch.Tensor",
    dt: float,
    labels: "torch.Tensor | None" = None,
) -> "torch.Tensor":
    """Second-order Heun update using the model velocity field."""
    require_torch()
    out1 = model(x, t, labels=labels)["velocity"]
    x_pred = x - dt * out1
    t_next = torch.clamp(t - dt, min=0.0)
    out2 = model(x_pred, t_next, labels=labels)["velocity"]
    return x - 0.5 * dt * (out1 + out2)
