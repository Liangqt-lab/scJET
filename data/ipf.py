"""IPF cell-atlas dataset hook."""

from __future__ import annotations

from .utils import Dataset, load_dataset, preprocess_dataset


def load_ipf(config: dict, *, demo: bool = False) -> Dataset:
    config = dict(config)
    config.setdefault("dataset", "ipf")
    return load_dataset(config, demo=demo)


def preprocess_ipf(config: dict, *, demo: bool = False) -> Dataset:
    return preprocess_dataset(load_ipf(config, demo=demo))
