"""Sampling utilities for unconditional, conditional, and trajectory modes."""

from __future__ import annotations

try:  # pragma: no cover - exercised in full environments
    import torch
except Exception:  # pragma: no cover
    torch = None

from .solver import euler_step, heun_step


def require_torch() -> None:
    if torch is None:
        raise ImportError("Sampling utilities require PyTorch.")


@torch.no_grad() if torch is not None else (lambda fn: fn)
def sample_reverse_process(
    model,
    shape: tuple[int, int],
    steps: int = 50,
    labels: "torch.Tensor | None" = None,
    solver: str = "heun",
    device: str | None = None,
) -> "torch.Tensor":
    """Generate full-gene expression vectors from Gaussian endpoints."""
    require_torch()
    if device is None:
        device = next(model.parameters()).device
    x = torch.randn(shape, device=device)
    times = torch.linspace(1.0, 0.0, steps + 1, device=device)
    for i in range(steps):
        t = torch.full((shape[0],), times[i], device=device)
        dt = float(times[i] - times[i + 1])
        if solver == "euler":
            velocity = model(x, t, labels=labels)["velocity"]
            x = euler_step(x, t, dt, velocity)
        elif solver == "heun":
            x = heun_step(model, x, t, dt, labels=labels)
        else:
            raise ValueError(f"unknown solver: {solver}")
    return x
