"""kNN-style real/generated separability evaluation."""

from __future__ import annotations

import math

Matrix = list[list[float]]


def _dist(a: list[float], b: list[float]) -> float:
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def knn_two_sample_score(real: Matrix, generated: Matrix, k: int = 5) -> float:
    """Return mean generated-neighbor fraction in local neighborhoods.

    Values near 0.5 indicate good mixing of real and generated samples.
    """
    combined = real + generated
    labels = [0] * len(real) + [1] * len(generated)
    if len(combined) <= 1:
        return float("nan")
    k = max(1, min(k, len(combined) - 1))
    fractions = []
    for i, row in enumerate(combined):
        neighbors = sorted(
            (( _dist(row, other), labels[j]) for j, other in enumerate(combined) if j != i),
            key=lambda item: item[0],
        )[:k]
        fractions.append(sum(label for _, label in neighbors) / k)
    return sum(fractions) / len(fractions)
