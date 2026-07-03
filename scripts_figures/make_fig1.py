#!/usr/bin/env python3
"""Generate Figure 1 panels from evaluation artifacts."""

from __future__ import annotations

import argparse
from pathlib import Path

from scripts_figures.common import DEFAULT_OUTPUT, EVAL_DIR, copy_canonical, read_csv_rows, write_bar_svg


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    for panel in ["Fig1d.svg", "Fig1e.svg", "Fig1h.svg", "Fig1i.svg", "Fig1j.svg"]:
        copy_canonical(f"fig1/{panel}", args.output_root)

    fig1f = read_csv_rows(EVAL_DIR / "fig1f_ablation_metrics.csv")
    write_bar_svg(
        args.output_root / "fig1" / "Fig1f.svg",
        "Fig1f scJET ablation metrics",
        fig1f,
        "metric",
        "value",
    )

    fig1g = read_csv_rows(EVAL_DIR / "fig1g_latent_fullgene.csv")
    write_bar_svg(
        args.output_root / "fig1" / "Fig1g.svg",
        "Fig1g latent vs full-gene",
        fig1g,
        "representation",
        "gene_mean_corr",
    )
    print(f"wrote Figure 1 panels to {args.output_root / 'fig1'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
