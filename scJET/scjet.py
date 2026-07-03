"""Top-level scJET model wrapper."""

from __future__ import annotations

try:  # pragma: no cover - exercised in full environments
    import torch
    from torch import nn
except Exception:  # pragma: no cover
    torch = None
    nn = None

from .diffusion.corruption import corrupt_clean_target
from .model.transformer import ScJETTransformer


def require_torch() -> None:
    if torch is None or nn is None:
        raise ImportError("ScJET requires PyTorch for full model training.")


if torch is not None:

    class ScJET(nn.Module):
        """Full-gene clean-target denoising model with velocity-field head."""

        def __init__(self, **model_kwargs) -> None:
            super().__init__()
            self.denoiser = ScJETTransformer(**model_kwargs)

        def forward(
            self,
            x_t: "torch.Tensor",
            t: "torch.Tensor",
            labels: "torch.Tensor | None" = None,
        ) -> dict[str, "torch.Tensor"]:
            return self.denoiser(x_t, t, labels=labels)

        def training_losses(
            self,
            x0: "torch.Tensor",
            t: "torch.Tensor",
            labels: "torch.Tensor | None" = None,
            noise: "torch.Tensor | None" = None,
            clean_weight: float = 1.0,
            velocity_weight: float = 0.25,
        ) -> dict[str, "torch.Tensor"]:
            x_t, clean_target, velocity = corrupt_clean_target(x0, t, noise)
            pred = self(x_t, t, labels=labels)
            clean_loss = torch.mean((pred["clean"] - clean_target) ** 2)
            velocity_loss = torch.mean((pred["velocity"] - velocity) ** 2)
            return {
                "loss": clean_weight * clean_loss + velocity_weight * velocity_loss,
                "clean_loss": clean_loss,
                "velocity_loss": velocity_loss,
            }

else:

    class ScJET:  # type: ignore[no-redef]
        def __init__(self, *args, **kwargs) -> None:
            require_torch()
