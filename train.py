#!/usr/bin/env python3
"""Train scJET or a lightweight reproducibility checkpoint."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
from typing import Any

from data import load_dataset, preprocess_dataset, read_dataset_json, write_dataset_json
from preprocess import load_simple_yaml


def _mean(values: list[float]) -> float:
    return sum(values) / max(1, len(values))


def _column(matrix: list[list[float]], j: int) -> list[float]:
    return [row[j] for row in matrix]


def _batch_indices(n: int, batch_size: int, rng: random.Random) -> list[list[int]]:
    indices = list(range(n))
    rng.shuffle(indices)
    return [indices[i : i + batch_size] for i in range(0, n, batch_size)]


def train_lightweight(
    matrix: list[list[float]],
    labels: list[str],
    gene_names: list[str],
    config: dict[str, Any],
    output_dir: Path,
) -> Path:
    """Dependency-free clean-target training surrogate with EMA checkpoints."""
    rng = random.Random(int(config.get("seed", 7)))
    epochs = int(config.get("epochs", 3))
    batch_size = int(config.get("batch_size", 16))
    ema_decay = float(config.get("ema_decay", 0.95))
    n_genes = len(gene_names)
    running_mean = [0.0] * n_genes
    ema_mean = [0.0] * n_genes
    losses: list[dict[str, float]] = []
    ckpt_dir = output_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, epochs + 1):
        epoch_loss = 0.0
        batches = _batch_indices(len(matrix), batch_size, rng)
        for batch in batches:
            batch_matrix = [matrix[i] for i in batch]
            batch_mean = [_mean(_column(batch_matrix, j)) for j in range(n_genes)]
            lr = float(config.get("learning_rate", 0.001)) * 25.0
            running_mean = [
                (1.0 - lr) * old + lr * new
                for old, new in zip(running_mean, batch_mean)
            ]
            ema_mean = [
                ema_decay * old + (1.0 - ema_decay) * new
                for old, new in zip(ema_mean, running_mean)
            ]
            for row in batch_matrix:
                epoch_loss += sum((x - m) ** 2 for x, m in zip(row, running_mean)) / n_genes
        loss = epoch_loss / max(1, len(matrix))
        losses.append({"epoch": epoch, "clean_target_loss": loss, "velocity_loss": math.sqrt(loss)})
        checkpoint = {
            "format": "scjet_lightweight_checkpoint_v1",
            "epoch": epoch,
            "config": config,
            "gene_names": gene_names,
            "labels": sorted(set(labels)),
            "clean_target_mean": running_mean,
            "ema_clean_target_mean": ema_mean,
            "losses": losses,
            "notes": "Lightweight dependency-free checkpoint for reproducibility smoke tests.",
        }
        (ckpt_dir / f"epoch_{epoch:03d}.json").write_text(
            json.dumps(checkpoint, indent=2) + "\n",
            encoding="utf-8",
        )

    final_path = ckpt_dir / "scjet_demo_checkpoint.json"
    final_path.write_text(json.dumps(checkpoint, indent=2) + "\n", encoding="utf-8")
    return final_path


def train_torch(
    matrix: list[list[float]],
    labels: list[str],
    gene_names: list[str],
    config: dict[str, Any],
    output_dir: Path,
) -> Path:
    """Full PyTorch scJET training loop with EMA state saving."""
    try:
        import torch
        from scJET import ScJET
    except Exception as exc:
        raise ImportError("Full training requires PyTorch. Use --demo for the lightweight smoke run.") from exc

    device = "cuda" if torch.cuda.is_available() else "cpu"
    epochs = int(config.get("epochs", 3))
    batch_size = int(config.get("batch_size", 16))
    ema_decay = float(config.get("ema_decay", 0.95))
    label_names = sorted(set(labels))
    label_to_idx = {name: idx for idx, name in enumerate(label_names)}
    x = torch.tensor(matrix, dtype=torch.float32, device=device)
    y = torch.tensor([label_to_idx[label] for label in labels], dtype=torch.long, device=device)

    model = ScJET(
        num_genes=len(gene_names),
        patch_size=int(config.get("patch_size", 64)),
        embed_dim=int(config.get("embed_dim", 256)),
        depth=int(config.get("depth", 8)),
        num_heads=int(config.get("num_heads", 8)),
        num_labels=len(label_names),
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(config.get("learning_rate", 0.001)))
    ema_state = {name: param.detach().clone() for name, param in model.state_dict().items()}
    losses: list[dict[str, float]] = []
    ckpt_dir = output_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    generator = torch.Generator(device=device)
    generator.manual_seed(int(config.get("seed", 7)))
    for epoch in range(1, epochs + 1):
        perm = torch.randperm(x.shape[0], generator=generator, device=device)
        total_loss = 0.0
        total_clean = 0.0
        total_velocity = 0.0
        seen = 0
        for start in range(0, x.shape[0], batch_size):
            idx = perm[start : start + batch_size]
            batch_x = x[idx]
            batch_y = y[idx]
            t = torch.rand(batch_x.shape[0], device=device, generator=generator)
            loss_dict = model.training_losses(batch_x, t, labels=batch_y)
            optimizer.zero_grad(set_to_none=True)
            loss_dict["loss"].backward()
            optimizer.step()
            with torch.no_grad():
                for name, value in model.state_dict().items():
                    ema_state[name].mul_(ema_decay).add_(value, alpha=1.0 - ema_decay)
            n = batch_x.shape[0]
            seen += n
            total_loss += float(loss_dict["loss"].detach().cpu()) * n
            total_clean += float(loss_dict["clean_loss"].detach().cpu()) * n
            total_velocity += float(loss_dict["velocity_loss"].detach().cpu()) * n
        losses.append(
            {
                "epoch": epoch,
                "loss": total_loss / seen,
                "clean_loss": total_clean / seen,
                "velocity_loss": total_velocity / seen,
            }
        )

    checkpoint = {
        "format": "scjet_torch_checkpoint_v1",
        "model_state": model.state_dict(),
        "ema_state": ema_state,
        "config": config,
        "gene_names": gene_names,
        "label_to_idx": label_to_idx,
        "losses": losses,
    }
    final_path = ckpt_dir / "scjet_full_checkpoint.pt"
    torch.save(checkpoint, final_path)
    summary = {
        "format": "scjet_torch_summary_v1",
        "checkpoint": str(final_path),
        "device": device,
        "gene_names": gene_names,
        "labels": label_names,
        "losses": losses,
    }
    (ckpt_dir / "scjet_full_checkpoint_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )
    return final_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/pbmc68k.yaml"))
    parser.add_argument("--data", type=Path, default=Path("reproducible_outputs/data/preprocessed.json"))
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--small", action="store_true", help="force a short training schedule")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    config = load_simple_yaml(args.config)
    if args.small:
        config["epochs"] = min(int(config.get("epochs", 3)), 3)
        config["batch_size"] = min(int(config.get("batch_size", 16)), 16)
    output_dir = args.output_dir or Path(str(config.get("output_dir", "reproducible_outputs")))

    if args.data.exists():
        dataset = read_dataset_json(args.data)
    else:
        raw = load_dataset(config, demo=args.demo)
        dataset = preprocess_dataset(raw)
        write_dataset_json(dataset, args.data)

    if args.demo:
        checkpoint = train_lightweight(
            dataset.matrix,
            dataset.labels,
            dataset.gene_names,
            config,
            output_dir,
        )
    else:
        checkpoint = train_torch(
            dataset.matrix,
            dataset.labels,
            dataset.gene_names,
            config,
            output_dir,
        )
    print(f"wrote checkpoint: {checkpoint}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
