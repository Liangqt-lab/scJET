"""Maximum mean discrepancy metrics."""

from __future__ import annotations

import math

Matrix = list[list[float]]


def _sqdist(a: list[float], b: list[float]) -> float:
    return sum((x - y) ** 2 for x, y in zip(a, b))


def _kernel_mean(x: Matrix, y: Matrix, gamma: float) -> float:
    if not x or not y:
        return 0.0
    total = 0.0
    for a in x:
        for b in y:
            total += math.exp(-gamma * _sqdist(a, b))
    return total / (len(x) * len(y))


def rbf_mmd(real: Matrix, generated: Matrix, gamma: float | None = None) -> float:
    """Compute biased RBF-kernel MMD for small or subsampled matrices."""
    if not real or not generated:
        return float("nan")
    if gamma is None:
        gamma = 1.0 / max(1, len(real[0]))
    return (
        _kernel_mean(real, real, gamma)
        + _kernel_mean(generated, generated, gamma)
        - 2.0 * _kernel_mean(real, generated, gamma)
    )
