#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_DIR="${SCJET_FIGURE_OUT:-"$ROOT_DIR/reproducible_outputs/figures"}"

cd "$ROOT_DIR"
python3 -m scripts_figures.make_fig1 --output-root "$OUT_DIR"
python3 -m scripts_figures.make_fig2 --output-root "$OUT_DIR"
python3 -m scripts_figures.make_extended_data --output-root "$OUT_DIR"

echo "Generated reproducible SVG panels under $OUT_DIR"
