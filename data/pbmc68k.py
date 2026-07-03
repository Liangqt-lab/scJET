"""PBMC68k dataset hook."""

from __future__ import annotations

from .utils import Dataset, load_dataset, preprocess_dataset


def load_pbmc68k(config: dict, *, demo: bool = False) -> Dataset:
    config = dict(config)
    config.setdefault("dataset", "pbmc68k")
    return load_dataset(config, demo=demo)


def preprocess_pbmc68k(config: dict, *, demo: bool = False) -> Dataset:
    return preprocess_dataset(load_pbmc68k(config, demo=demo))
