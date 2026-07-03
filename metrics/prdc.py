"""Precision, recall, density, and coverage approximations."""

from __future__ import annotations

import math

Matrix = list[list[float]]


def _dist(a: list[float], b: list[float]) -> float:
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def _nearest_distances(x: Matrix, y: Matrix) -> list[float]:
    return [min(_dist(a, b) for b in y) for a in x] if x and y else []


def prdc_scores(real: Matrix, generated: Matrix) -> dict[str, float]:
    """Compute lightweight PRDC-style distribution overlap scores."""
    if not real or not generated:
        return {"precision": float("nan"), "recall": float("nan"), "density": float("nan"), "coverage": float("nan")}
    real_self = []
    for i, row in enumerate(real):
        others = [r for j, r in enumerate(real) if j != i]
        real_self.append(min(_dist(row, other) for other in others) if others else 0.0)
    radius = sorted(real_self)[len(real_self) // 2] if real_self else 0.0
    gen_to_real = _nearest_distances(generated, real)
    real_to_gen = _nearest_distances(real, generated)
    precision = sum(d <= radius for d in gen_to_real) / len(gen_to_real)
    recall = sum(d <= radius for d in real_to_gen) / len(real_to_gen)
    density = sum(max(0.0, radius - d) for d in gen_to_real) / max(radius, 1.0e-6) / len(gen_to_real)
    coverage = sum(d <= radius for d in real_to_gen) / len(real_to_gen)
    return {
        "precision": precision,
        "recall": recall,
        "density": density,
        "coverage": coverage,
    }
