"""Wasserstein distance metrics."""

from __future__ import annotations

Matrix = list[list[float]]


def _column(matrix: Matrix, j: int) -> list[float]:
    return [row[j] for row in matrix]


def _wasserstein_1d(a: list[float], b: list[float]) -> float:
    n = min(len(a), len(b))
    if n == 0:
        return 0.0
    aa = sorted(a)[:n]
    bb = sorted(b)[:n]
    return sum(abs(x - y) for x, y in zip(aa, bb)) / n


def mean_gene_wasserstein(real: Matrix, generated: Matrix) -> float:
    """Average 1D Wasserstein distance across genes."""
    if not real or not generated:
        return float("nan")
    n_genes = min(len(real[0]), len(generated[0]))
    return sum(_wasserstein_1d(_column(real, j), _column(generated, j)) for j in range(n_genes)) / n_genes
