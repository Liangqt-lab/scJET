"""Attention blocks used by the scJET transformer.

The implementation is PyTorch-backed when torch is available. Importing this
module does not require torch, so documentation and the lightweight demo
pipeline can run in minimal environments.
"""

from __future__ import annotations

try:  # pragma: no cover - exercised in full environments
    import torch
    from torch import nn
except Exception:  # pragma: no cover - keeps demo mode dependency-free
    torch = None
    nn = None


def require_torch() -> None:
    if torch is None or nn is None:
        raise ImportError(
            "scJET model modules require PyTorch. Install requirements.txt or "
            "use the lightweight demo pipeline."
        )


if torch is not None:

    class MultiHeadSelfAttention(nn.Module):
        """Pre-normalized multi-head self-attention for gene patch tokens."""

        def __init__(
            self,
            embed_dim: int,
            num_heads: int,
            dropout: float = 0.0,
        ) -> None:
            super().__init__()
            self.norm = nn.LayerNorm(embed_dim)
            self.attn = nn.MultiheadAttention(
                embed_dim=embed_dim,
                num_heads=num_heads,
                dropout=dropout,
                batch_first=True,
            )
            self.dropout = nn.Dropout(dropout)

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            h = self.norm(x)
            attended, _ = self.attn(h, h, h, need_weights=False)
            return x + self.dropout(attended)

else:

    class MultiHeadSelfAttention:  # type: ignore[no-redef]
        """Placeholder that raises a clear error without PyTorch."""

        def __init__(self, *args, **kwargs) -> None:
            require_torch()
