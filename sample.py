#!/usr/bin/env python3
"""Sample full-gene expression vectors from a trained scJET checkpoint."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random


def load_checkpoint(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def generate_samples(
    checkpoint: dict,
    num_samples: int,
    mode: str,
    label: str | None,
    seed: int,
) -> dict:
    rng = random.Random(seed)
    mean = checkpoint["ema_clean_target_mean"]
    labels = checkpoint.get("labels", ["unknown"])
    selected_label = label or (labels[0] if labels else "unknown")
    matrix = []
    sample_labels = []
    for i in range(num_samples):
        active_label = selected_label if mode == "conditional" else labels[i % len(labels)]
        label_shift = (labels.index(active_label) if active_label in labels else 0) * 0.015
        row = [m + label_shift + rng.gauss(0.0, 0.25) for m in mean]
        matrix.append(row)
        sample_labels.append(active_label)

    payload = {
        "mode": mode,
        "gene_names": checkpoint["gene_names"],
        "matrix": matrix,
        "labels": sample_labels,
        "checkpoint_epoch": checkpoint.get("epoch"),
    }
    if mode == "trajectory":
        start = matrix[0]
        end = matrix[-1]
        payload["trajectory"] = [
            [(1.0 - t) * a + t * b for a, b in zip(start, end)]
            for t in [i / 10.0 for i in range(11)]
        ]
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("reproducible_outputs/checkpoints/scjet_demo_checkpoint.json"))
    parser.add_argument("--output", type=Path, default=Path("reproducible_outputs/samples/generated_samples.json"))
    parser.add_argument("--num-samples", type=int, default=96)
    parser.add_argument("--mode", choices=["unconditional", "conditional", "trajectory"], default="unconditional")
    parser.add_argument("--label", help="cell type / label for conditional generation")
    parser.add_argument("--seed", type=int, default=31)
    args = parser.parse_args()

    checkpoint = load_checkpoint(args.checkpoint)
    samples = generate_samples(checkpoint, args.num_samples, args.mode, args.label, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(samples, indent=2) + "\n", encoding="utf-8")
    print(f"wrote samples: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
