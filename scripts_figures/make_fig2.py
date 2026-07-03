#!/usr/bin/env python3
"""Generate Figure 2 panels from benchmark artifacts."""

from __future__ import annotations

import argparse
from pathlib import Path

from scripts_figures.common import DEFAULT_OUTPUT, EVAL_DIR, copy_canonical, read_csv_rows, write_table_svg


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    for panel in [
        "Fig2a.svg",
        "Fig2b.svg",
        "Fig2d.svg",
        "Fig2e.svg",
        "Fig2f.svg",
        "Fig2g.svg",
        "Fig2h.svg",
        "Fig2i.svg",
        "Fig2j.svg",
    ]:
        copy_canonical(f"fig2/{panel}", args.output_root)

    rows = read_csv_rows(EVAL_DIR / "fig2c_benchmark_table.csv")
    write_table_svg(
        args.output_root / "fig2" / "Fig2c.svg",
        "Fig2c PBMC68k benchmark",
        rows,
        ["method", "MMD", "Wasserstein", "PRDC_precision", "PRDC_recall"],
    )
    print(f"wrote Figure 2 panels to {args.output_root / 'fig2'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
