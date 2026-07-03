"""Transformer denoiser for scJET clean-target and velocity prediction."""

from __future__ import annotations

try:  # pragma: no cover - exercised in full environments
    import torch
    from torch import nn
except Exception:  # pragma: no cover
    torch = None
    nn = None

from .attention import MultiHeadSelfAttention, require_torch
from .patch_embed import GenePatchEmbed, GenePatchUnembed


if torch is not None:

    class FeedForward(nn.Module):
        def __init__(self, embed_dim: int, hidden_dim: int, dropout: float) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.LayerNorm(embed_dim),
                nn.Linear(embed_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, embed_dim),
                nn.Dropout(dropout),
            )

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            return x + self.net(x)


    class TransformerBlock(nn.Module):
        def __init__(
            self,
            embed_dim: int,
            num_heads: int,
            mlp_ratio: float,
            dropout: float,
        ) -> None:
            super().__init__()
            self.attn = MultiHeadSelfAttention(embed_dim, num_heads, dropout)
            self.ff = FeedForward(embed_dim, int(embed_dim * mlp_ratio), dropout)

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            return self.ff(self.attn(x))


    class ScJETTransformer(nn.Module):
        """Full-gene patch transformer with clean target and velocity heads."""

        def __init__(
            self,
            num_genes: int,
            patch_size: int = 64,
            embed_dim: int = 256,
            depth: int = 8,
            num_heads: int = 8,
            mlp_ratio: float = 4.0,
            dropout: float = 0.0,
            num_labels: int | None = None,
        ) -> None:
            super().__init__()
            self.num_genes = num_genes
            self.patch = GenePatchEmbed(num_genes, patch_size, embed_dim)
            self.unpatch_clean = GenePatchUnembed(num_genes, patch_size, embed_dim)
            self.unpatch_velocity = GenePatchUnembed(num_genes, patch_size, embed_dim)
            self.pos = nn.Parameter(torch.zeros(1, self.patch.num_patches, embed_dim))
            self.time_mlp = nn.Sequential(
                nn.Linear(1, embed_dim),
                nn.SiLU(),
                nn.Linear(embed_dim, embed_dim),
            )
            self.label_emb = (
                nn.Embedding(num_labels, embed_dim) if num_labels is not None else None
            )
            self.blocks = nn.ModuleList(
                [
                    TransformerBlock(embed_dim, num_heads, mlp_ratio, dropout)
                    for _ in range(depth)
                ]
            )
            self.norm = nn.LayerNorm(embed_dim)

        def forward(
            self,
            x_t: "torch.Tensor",
            t: "torch.Tensor",
            labels: "torch.Tensor | None" = None,
        ) -> dict[str, "torch.Tensor"]:
            tokens = self.patch(x_t) + self.pos
            if t.ndim == 1:
                t = t[:, None]
            cond = self.time_mlp(t.to(dtype=tokens.dtype))
            if self.label_emb is not None and labels is not None:
                cond = cond + self.label_emb(labels)
            tokens = tokens + cond[:, None, :]
            for block in self.blocks:
                tokens = block(tokens)
            tokens = self.norm(tokens)
            return {
                "clean": self.unpatch_clean(tokens),
                "velocity": self.unpatch_velocity(tokens),
            }

else:

    class ScJETTransformer:  # type: ignore[no-redef]
        def __init__(self, *args, **kwargs) -> None:
            require_torch()
