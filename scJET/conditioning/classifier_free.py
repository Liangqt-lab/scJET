"""Classifier-free conditioning utilities."""

from __future__ import annotations

try:  # pragma: no cover - exercised in full environments
    import torch
except Exception:  # pragma: no cover
    torch = None


def require_torch() -> None:
    if torch is None:
        raise ImportError("Classifier-free guidance utilities require PyTorch.")


def apply_classifier_free_dropout(
    labels: "torch.Tensor",
    drop_prob: float,
    null_label: int,
) -> "torch.Tensor":
    """Randomly replace labels with a null label during conditional training."""
    require_torch()
    if not 0.0 <= drop_prob <= 1.0:
        raise ValueError("drop_prob must be in [0, 1]")
    mask = torch.rand_like(labels.float()) < drop_prob
    return torch.where(mask, torch.full_like(labels, null_label), labels)


def classifier_free_guidance(
    conditional: dict[str, "torch.Tensor"],
    unconditional: dict[str, "torch.Tensor"],
    scale: float,
) -> dict[str, "torch.Tensor"]:
    """Combine conditional and unconditional model predictions."""
    require_torch()
    return {
        key: unconditional[key] + scale * (conditional[key] - unconditional[key])
        for key in conditional
    }
