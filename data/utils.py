"""Dataset interface and standardized full-gene preprocessing.

No HVG filtering is performed here. Full-gene matrices are preserved, then
library-size normalized, log-transformed, and gene-wise scaled.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import csv
import json
import math
from pathlib import Path
import random
from typing import Any


Matrix = list[list[float]]


@dataclass
class Dataset:
    name: str
    matrix: Matrix
    labels: list[str]
    gene_names: list[str]
    metadata: dict[str, Any]


def generate_synthetic_dataset(
    name: str = "pbmc68k_demo",
    num_cells: int = 96,
    num_genes: int = 64,
    num_labels: int = 4,
    seed: int = 7,
) -> Dataset:
    """Generate a deterministic small full-gene dataset for smoke tests."""
    rng = random.Random(seed)
    labels = [f"type_{i % num_labels}" for i in range(num_cells)]
    gene_names = [f"gene_{j:04d}" for j in range(num_genes)]
    matrix: Matrix = []
    for i in range(num_cells):
        label_idx = i % num_labels
        row = []
        for j in range(num_genes):
            base = 1.0 + 0.08 * (j % 11) + 0.15 * label_idx
            periodic = 0.35 * math.sin((i + 1) * (j + 3) / 29.0)
            burst = 0.6 if (j + label_idx) % 17 == 0 else 0.0
            row.append(max(0.0, base + periodic + burst + rng.random() * 0.08))
        matrix.append(row)
    return Dataset(
        name=name,
        matrix=matrix,
        labels=labels,
        gene_names=gene_names,
        metadata={"synthetic": True, "seed": seed, "hvg_filtering": False},
    )


def read_csv_matrix(path: Path, name: str) -> Dataset:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader)
        has_label = header and header[0].lower() in {"label", "cell_type", "celltype"}
        gene_names = header[1:] if has_label else header
        matrix: Matrix = []
        labels: list[str] = []
        for idx, row in enumerate(reader):
            labels.append(row[0] if has_label else "unknown")
            values = row[1:] if has_label else row
            matrix.append([float(x) for x in values])
    return Dataset(
        name=name,
        matrix=matrix,
        labels=labels or ["unknown"] * len(matrix),
        gene_names=gene_names,
        metadata={"source": str(path), "hvg_filtering": False},
    )


def read_h5ad(path: Path, name: str, label_key: str = "cell_type") -> Dataset:
    try:
        import scanpy as sc  # type: ignore
    except Exception as exc:  # pragma: no cover - full dependency path
        raise ImportError("scanpy is required to read .h5ad files") from exc
    adata = sc.read_h5ad(path)
    x = adata.X.toarray() if hasattr(adata.X, "toarray") else adata.X
    matrix = [[float(v) for v in row] for row in x]
    labels = (
        [str(v) for v in adata.obs[label_key].tolist()]
        if label_key in adata.obs
        else ["unknown"] * len(matrix)
    )
    return Dataset(
        name=name,
        matrix=matrix,
        labels=labels,
        gene_names=[str(v) for v in adata.var_names.tolist()],
        metadata={"source": str(path), "label_key": label_key, "hvg_filtering": False},
    )


def load_dataset(config: dict[str, Any], *, demo: bool = False) -> Dataset:
    name = str(config.get("dataset", "pbmc68k"))
    input_path = str(config.get("input_path", "") or "")
    if demo or not input_path:
        return generate_synthetic_dataset(
            name=f"{name}_demo",
            num_cells=int(config.get("num_cells", 96)),
            num_genes=int(config.get("num_genes", 64)),
            num_labels=int(config.get("num_labels", 4)),
            seed=int(config.get("seed", 7)),
        )
    path = Path(input_path)
    if not path.exists():
        raise FileNotFoundError(f"dataset input not found: {path}")
    if path.suffix == ".csv":
        return read_csv_matrix(path, name)
    if path.suffix == ".h5ad":
        return read_h5ad(path, name, str(config.get("label_key", "cell_type")))
    if path.suffix == ".json":
        return read_dataset_json(path)
    raise ValueError(f"unsupported dataset format: {path.suffix}")


def library_size_normalize(matrix: Matrix, target_sum: float = 1.0e4) -> Matrix:
    normalized: Matrix = []
    for row in matrix:
        total = sum(max(0.0, x) for x in row) or 1.0
        normalized.append([max(0.0, x) / total * target_sum for x in row])
    return normalized


def log1p(matrix: Matrix) -> Matrix:
    return [[math.log1p(max(0.0, x)) for x in row] for row in matrix]


def genewise_scale(matrix: Matrix, eps: float = 1.0e-6) -> tuple[Matrix, list[float], list[float]]:
    if not matrix:
        return [], [], []
    n_cells = len(matrix)
    n_genes = len(matrix[0])
    means = [sum(row[j] for row in matrix) / n_cells for j in range(n_genes)]
    variances = [
        sum((row[j] - means[j]) ** 2 for row in matrix) / max(1, n_cells - 1)
        for j in range(n_genes)
    ]
    stds = [math.sqrt(v + eps) for v in variances]
    scaled = [[(row[j] - means[j]) / stds[j] for j in range(n_genes)] for row in matrix]
    return scaled, means, stds


def preprocess_dataset(dataset: Dataset) -> Dataset:
    normalized = library_size_normalize(dataset.matrix)
    logged = log1p(normalized)
    scaled, means, stds = genewise_scale(logged)
    metadata = dict(dataset.metadata)
    metadata.update(
        {
            "preprocessing": [
                "library_size_normalize_1e4",
                "log1p",
                "genewise_scale",
            ],
            "hvg_filtering": False,
            "gene_means": means,
            "gene_stds": stds,
        }
    )
    return Dataset(
        name=dataset.name,
        matrix=scaled,
        labels=dataset.labels,
        gene_names=dataset.gene_names,
        metadata=metadata,
    )


def write_dataset_json(dataset: Dataset, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(dataset), indent=2) + "\n", encoding="utf-8")


def read_dataset_json(path: Path) -> Dataset:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return Dataset(
        name=payload["name"],
        matrix=[[float(x) for x in row] for row in payload["matrix"]],
        labels=[str(x) for x in payload["labels"]],
        gene_names=[str(x) for x in payload["gene_names"]],
        metadata=dict(payload.get("metadata", {})),
    )
