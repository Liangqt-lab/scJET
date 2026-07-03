#!/usr/bin/env python3
"""Generate Extended Data Figure 1 panels."""

from __future__ import annotations

import argparse
from pathlib import Path

from scripts_figures.common import DEFAULT_OUTPUT, EVAL_DIR, copy_canonical, read_csv_rows, write_metric_strip_svg


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    for panel in ["ExtFig1a.svg", "ExtFig1b.svg", "ExtFig1c.svg"]:
        copy_canonical(f"extended_data/{panel}", args.output_root)

    rows = read_csv_rows(EVAL_DIR / "extended_data_fig1c_f.csv")
    by_panel = {row["panel"]: row for row in rows}
    for panel in ["ExtFig1d", "ExtFig1e", "ExtFig1f"]:
        write_metric_strip_svg(
            args.output_root / "extended_data" / f"{panel}.svg",
            f"{panel} reproducibility metric",
            [by_panel.get(panel, {"metric": "not_available", "value": "NA"})],
        )
    print(f"wrote Extended Data panels to {args.output_root / 'extended_data'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
