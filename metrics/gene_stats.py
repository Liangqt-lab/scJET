"""Gene-level statistics for real/generated comparisons."""

from __future__ import annotations

import math

Matrix = list[list[float]]


def _means(matrix: Matrix) -> list[float]:
    if not matrix:
        return []
    n = len(matrix)
    return [sum(row[j] for row in matrix) / n for j in range(len(matrix[0]))]


def _vars(matrix: Matrix, means: list[float]) -> list[float]:
    if not matrix:
        return []
    n = max(1, len(matrix) - 1)
    return [sum((row[j] - means[j]) ** 2 for row in matrix) / n for j in range(len(means))]


def _corr(a: list[float], b: list[float]) -> float:
    if not a or not b:
        return float("nan")
    ma = sum(a) / len(a)
    mb = sum(b) / len(b)
    num = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    da = math.sqrt(sum((x - ma) ** 2 for x in a))
    db = math.sqrt(sum((y - mb) ** 2 for y in b))
    return num / (da * db + 1.0e-12)


def gene_mean_variance_summary(real: Matrix, generated: Matrix) -> dict[str, float]:
    """Return correlations and absolute errors of gene-wise moments."""
    real_mean = _means(real)
    gen_mean = _means(generated)
    real_var = _vars(real, real_mean)
    gen_var = _vars(generated, gen_mean)
    mean_abs_error = sum(abs(a - b) for a, b in zip(real_mean, gen_mean)) / max(1, len(real_mean))
    var_abs_error = sum(abs(a - b) for a, b in zip(real_var, gen_var)) / max(1, len(real_var))
    return {
        "gene_mean_corr": _corr(real_mean, gen_mean),
        "gene_var_corr": _corr(real_var, gen_var),
        "gene_mean_abs_error": mean_abs_error,
        "gene_var_abs_error": var_abs_error,
    }
