"""Shared SVG helpers for deterministic manuscript figure generation."""

from __future__ import annotations

import csv
import html
import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CANONICAL_FIGURES = ROOT / "figures"
DEFAULT_OUTPUT = ROOT / "reproducible_outputs" / "figures"
EVAL_DIR = ROOT / "reproducible_outputs" / "evaluation"


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def copy_canonical(relative: str, output_root: Path) -> Path:
    src = CANONICAL_FIGURES / relative
    dst = output_root / relative
    ensure_parent(dst)
    if src.exists():
        shutil.copyfile(src, dst)
    else:
        write_notice_svg(dst, f"Missing canonical source: {relative}")
    return dst


def _svg_header(width: int, height: int) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">'
        '<rect width="100%" height="100%" fill="#ffffff"/>'
    )


def write_notice_svg(path: Path, message: str, width: int = 800, height: int = 520) -> None:
    ensure_parent(path)
    text = html.escape(message)
    svg = (
        _svg_header(width, height)
        + f'<text x="40" y="80" font-family="Arial" font-size="24" fill="#222">{text}</text>'
        + "</svg>\n"
    )
    path.write_text(svg, encoding="utf-8")


def write_bar_svg(
    path: Path,
    title: str,
    rows: list[dict[str, str]],
    label_key: str,
    value_key: str,
    width: int = 900,
    height: int = 620,
) -> None:
    ensure_parent(path)
    values = [float(row[value_key]) for row in rows]
    labels = [row[label_key] for row in rows]
    max_value = max(values) if values else 1.0
    bar_w = max(28, int((width - 180) / max(1, len(values))))
    left = 110
    baseline = height - 110
    plot_h = height - 190
    colors = ["#3b6ea8", "#62a87c", "#c65d4b", "#7b6aa9", "#d2a23a"]
    parts = [_svg_header(width, height)]
    parts.append(f'<text x="40" y="52" font-family="Arial" font-size="28" font-weight="700" fill="#111">{html.escape(title)}</text>')
    parts.append(f'<line x1="{left}" y1="{baseline}" x2="{width - 50}" y2="{baseline}" stroke="#333" stroke-width="1.5"/>')
    parts.append(f'<line x1="{left}" y1="{baseline}" x2="{left}" y2="{70}" stroke="#333" stroke-width="1.5"/>')
    for i, (label, value) in enumerate(zip(labels, values)):
        x = left + i * bar_w + 12
        h = 0 if max_value == 0 else value / max_value * plot_h
        y = baseline - h
        parts.append(f'<rect x="{x}" y="{y:.2f}" width="{bar_w - 18}" height="{h:.2f}" fill="{colors[i % len(colors)]}"/>')
        parts.append(f'<text x="{x}" y="{baseline + 28}" font-family="Arial" font-size="13" fill="#222" transform="rotate(35 {x} {baseline + 28})">{html.escape(label)}</text>')
        parts.append(f'<text x="{x}" y="{y - 8:.2f}" font-family="Arial" font-size="13" fill="#222">{value:.3g}</text>')
    parts.append("</svg>\n")
    path.write_text("".join(parts), encoding="utf-8")


def write_table_svg(
    path: Path,
    title: str,
    rows: list[dict[str, str]],
    columns: list[str],
    width: int = 980,
    height: int = 620,
) -> None:
    ensure_parent(path)
    parts = [_svg_header(width, height)]
    parts.append(f'<text x="40" y="52" font-family="Arial" font-size="28" font-weight="700" fill="#111">{html.escape(title)}</text>')
    x0 = 45
    y0 = 95
    row_h = 42
    col_w = int((width - 90) / max(1, len(columns)))
    parts.append(f'<rect x="{x0}" y="{y0}" width="{width - 90}" height="{row_h}" fill="#eef2f6"/>')
    for c, col in enumerate(columns):
        x = x0 + c * col_w + 12
        parts.append(f'<text x="{x}" y="{y0 + 27}" font-family="Arial" font-size="15" font-weight="700" fill="#111">{html.escape(col)}</text>')
    for r, row in enumerate(rows):
        y = y0 + (r + 1) * row_h
        fill = "#ffffff" if r % 2 == 0 else "#f8f9fb"
        parts.append(f'<rect x="{x0}" y="{y}" width="{width - 90}" height="{row_h}" fill="{fill}" stroke="#e1e4e8"/>')
        for c, col in enumerate(columns):
            x = x0 + c * col_w + 12
            parts.append(f'<text x="{x}" y="{y + 27}" font-family="Arial" font-size="14" fill="#222">{html.escape(str(row.get(col, "")))}</text>')
    parts.append("</svg>\n")
    path.write_text("".join(parts), encoding="utf-8")


def write_metric_strip_svg(
    path: Path,
    title: str,
    rows: list[dict[str, str]],
    width: int = 900,
    height: int = 520,
) -> None:
    ensure_parent(path)
    parts = [_svg_header(width, height)]
    parts.append(f'<text x="40" y="52" font-family="Arial" font-size="28" font-weight="700" fill="#111">{html.escape(title)}</text>')
    colors = ["#3b6ea8", "#62a87c", "#c65d4b", "#7b6aa9"]
    for i, row in enumerate(rows):
        x = 60 + (i % 2) * 410
        y = 105 + (i // 2) * 150
        parts.append(f'<rect x="{x}" y="{y}" width="350" height="105" rx="8" fill="#f8f9fb" stroke="#d8dee6"/>')
        parts.append(f'<circle cx="{x + 34}" cy="{y + 36}" r="13" fill="{colors[i % len(colors)]}"/>')
        parts.append(f'<text x="{x + 58}" y="{y + 42}" font-family="Arial" font-size="18" font-weight="700" fill="#111">{html.escape(row.get("metric", row.get("panel", "metric")))}</text>')
        parts.append(f'<text x="{x + 58}" y="{y + 76}" font-family="Arial" font-size="24" fill="#222">{html.escape(str(row.get("value", "")))}</text>')
    parts.append("</svg>\n")
    path.write_text("".join(parts), encoding="utf-8")
