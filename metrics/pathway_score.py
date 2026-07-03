"""Pathway-level score summaries."""

from __future__ import annotations

Matrix = list[list[float]]


def pathway_scores(
    matrix: Matrix,
    pathways: dict[str, list[int]],
) -> dict[str, float]:
    """Average scaled expression across provided gene-index pathways."""
    if not matrix:
        return {name: float("nan") for name in pathways}
    scores: dict[str, float] = {}
    for name, indices in pathways.items():
        if not indices:
            scores[name] = float("nan")
            continue
        values = []
        for row in matrix:
            valid = [idx for idx in indices if 0 <= idx < len(row)]
            values.append(sum(row[idx] for idx in valid) / max(1, len(valid)))
        scores[name] = sum(values) / len(values)
    return scores
