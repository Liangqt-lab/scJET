"""Patch tokenizer for full-gene expression vectors.

Gene segmentation here is purely computational. Patches are contiguous chunks
of the full gene vector and do not encode pathway, chromosome, or other
biological groupings. No HVG filtering is performed by this tokenizer.
"""

from __future__ import annotations

import math

try:  # pragma: no cover - exercised in full environments
    import torch
    from torch import nn
    import torch.nn.functional as F
except Exception:  # pragma: no cover
    torch = None
    nn = None
    F = None


def require_torch() -> None:
    if torch is None or nn is None or F is None:
        raise ImportError("GenePatchEmbed requires PyTorch.")


def make_gene_patches(num_genes: int, patch_size: int) -> list[tuple[int, int]]:
    """Return contiguous computational patch intervals over all genes."""
    if num_genes <= 0:
        raise ValueError("num_genes must be positive")
    if patch_size <= 0:
        raise ValueError("patch_size must be positive")
    return [
        (start, min(start + patch_size, num_genes))
        for start in range(0, num_genes, patch_size)
    ]


if torch is not None:

    class GenePatchEmbed(nn.Module):
        """Tokenize full-gene expression vectors into patch embeddings."""

        def __init__(
            self,
            num_genes: int,
            patch_size: int,
            embed_dim: int,
        ) -> None:
            super().__init__()
            self.num_genes = num_genes
            self.patch_size = patch_size
            self.embed_dim = embed_dim
            self.num_patches = math.ceil(num_genes / patch_size)
            self.padded_genes = self.num_patches * patch_size
            self.proj = nn.Linear(patch_size, embed_dim)
            self.patch_intervals = make_gene_patches(num_genes, patch_size)

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            if x.ndim != 2:
                raise ValueError("expected shape [batch, genes]")
            if x.shape[-1] != self.num_genes:
                raise ValueError(
                    f"expected {self.num_genes} genes, received {x.shape[-1]}"
                )
            pad = self.padded_genes - self.num_genes
            if pad:
                x = F.pad(x, (0, pad))
            patches = x.reshape(x.shape[0], self.num_patches, self.patch_size)
            return self.proj(patches)


    class GenePatchUnembed(nn.Module):
        """Map patch token embeddings back to full-gene expression space."""

        def __init__(
            self,
            num_genes: int,
            patch_size: int,
            embed_dim: int,
        ) -> None:
            super().__init__()
            self.num_genes = num_genes
            self.patch_size = patch_size
            self.num_patches = math.ceil(num_genes / patch_size)
            self.padded_genes = self.num_patches * patch_size
            self.proj = nn.Linear(embed_dim, patch_size)

        def forward(self, tokens: "torch.Tensor") -> "torch.Tensor":
            patches = self.proj(tokens)
            flat = patches.reshape(tokens.shape[0], self.padded_genes)
            return flat[:, : self.num_genes]

else:

    class GenePatchEmbed:  # type: ignore[no-redef]
        def __init__(self, *args, **kwargs) -> None:
            require_torch()


    class GenePatchUnembed:  # type: ignore[no-redef]
        def __init__(self, *args, **kwargs) -> None:
            require_torch()
