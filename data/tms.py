"""Tabula Muris Senis dataset hook."""

from __future__ import annotations

from .utils import Dataset, load_dataset, preprocess_dataset


def load_tms(config: dict, *, demo: bool = False) -> Dataset:
    config = dict(config)
    config.setdefault("dataset", "tms")
    return load_dataset(config, demo=demo)


def preprocess_tms(config: dict, *, demo: bool = False) -> Dataset:
    return preprocess_dataset(load_tms(config, demo=demo))
