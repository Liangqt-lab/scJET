"""Corruption process for clean-target denoising and velocity training."""

from __future__ import annotations

try:  # pragma: no cover - exercised in full environments
    import torch
except Exception:  # pragma: no cover
    torch = None


def require_torch() -> None:
    if torch is None:
        raise ImportError("Diffusion corruption utilities require PyTorch.")


def corrupt_clean_target(
    x0: "torch.Tensor",
    t: "torch.Tensor",
    noise: "torch.Tensor | None" = None,
) -> tuple["torch.Tensor", "torch.Tensor", "torch.Tensor"]:
    """Linearly corrupt clean expression and return clean and velocity targets.

    The model is trained to predict the clean target x0 directly. A velocity
    field target is also exposed for flow-matching or deterministic solvers:
    x_t = (1 - t) * x0 + t * eps, so d x_t / d t = eps - x0.
    """
    require_torch()
    if noise is None:
        noise = torch.randn_like(x0)
    while t.ndim < x0.ndim:
        t = t[..., None]
    x_t = (1.0 - t) * x0 + t * noise
    v = noise - x0
    return x_t, x0, v


def velocity_target(x0: "torch.Tensor", noise: "torch.Tensor") -> "torch.Tensor":
    """Return the linear probability-flow velocity target."""
    require_torch()
    return noise - x0
