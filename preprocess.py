#!/usr/bin/env python3
"""Preprocess full-gene single-cell data for scJET."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from data import load_dataset, preprocess_dataset, write_dataset_json


def load_simple_yaml(path: Path) -> dict[str, Any]:
    config: dict[str, Any] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].rstrip()
        if not line.strip() or ":" not in line:
            continue
        key, value = line.split(":", 1)
        value = value.strip()
        if value == "":
            parsed: Any = ""
        elif value.lower() in {"true", "false"}:
            parsed = value.lower() == "true"
        else:
            try:
                parsed = int(value)
            except ValueError:
                try:
                    parsed = float(value)
                except ValueError:
                    parsed = value
        config[key.strip()] = parsed
    return config


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/pbmc68k.yaml"))
    parser.add_argument("--demo", action="store_true", help="use deterministic synthetic data")
    parser.add_argument("--output", type=Path, help="override preprocessed dataset path")
    args = parser.parse_args()

    config = load_simple_yaml(args.config)
    output_dir = Path(str(config.get("output_dir", "reproducible_outputs")))
    output = args.output or output_dir / "data" / "preprocessed.json"
    dataset = load_dataset(config, demo=args.demo)
    processed = preprocess_dataset(dataset)
    write_dataset_json(processed, output)
    print(f"wrote preprocessed dataset: {output}")
    print(f"cells={len(processed.matrix)} genes={len(processed.gene_names)} hvg_filtering=False")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
