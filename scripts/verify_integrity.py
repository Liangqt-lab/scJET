#!/usr/bin/env python3
"""Verify local SVG panel presence, basic SVG validity, checksums, and duplicates."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = ROOT / "figure_manifest.json"
REPORT_PATH = ROOT / "integrity_report.json"


def load_manifest(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def looks_like_svg(path: Path) -> bool:
    head = path.read_bytes()[:4096].lstrip()
    return head.startswith(b"<svg") or (head.startswith(b"<?xml") and b"<svg" in head)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--report", type=Path, default=REPORT_PATH)
    args = parser.parse_args()

    manifest = load_manifest(args.manifest)
    records: list[dict[str, Any]] = []
    missing: list[str] = []
    invalid_svg: list[str] = []
    by_hash: dict[str, list[str]] = {}

    for figure in manifest["figures"]:
        local_path = ROOT / figure["local_path"]
        record: dict[str, Any] = {
            "figure_id": figure["figure_id"],
            "local_path": figure["local_path"],
            "exists": local_path.exists(),
        }
        if not local_path.exists():
            missing.append(figure["figure_id"])
            records.append(record)
            continue

        size = local_path.stat().st_size
        checksum = sha256_file(local_path)
        svg_like = looks_like_svg(local_path)
        record.update(
            {
                "bytes": size,
                "sha256": checksum,
                "looks_like_svg": svg_like,
            }
        )
        by_hash.setdefault(checksum, []).append(figure["figure_id"])
        if size == 0 or not svg_like:
            invalid_svg.append(figure["figure_id"])
        records.append(record)

    duplicates = {
        checksum: ids for checksum, ids in by_hash.items() if len(ids) > 1
    }
    duplicate_expectations = [
        {
            "figure_id": figure["figure_id"],
            "duplicate_check_of": figure["duplicate_check_of"],
        }
        for figure in manifest["figures"]
        if "duplicate_check_of" in figure
    ]

    report = {
        "project": manifest.get("project"),
        "total_panels": len(manifest["figures"]),
        "available_panels": len(manifest["figures"]) - len(missing),
        "missing_panels": missing,
        "invalid_svg_panels": invalid_svg,
        "duplicate_hashes": duplicates,
        "duplicate_expectations": duplicate_expectations,
        "records": records,
    }
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(f"Total panels: {report['total_panels']}")
    print(f"Available panels: {report['available_panels']}")
    print(f"Missing panels: {', '.join(missing) if missing else 'none'}")
    print(f"Invalid SVG panels: {', '.join(invalid_svg) if invalid_svg else 'none'}")
    if duplicates:
        for checksum, ids in duplicates.items():
            print(f"Duplicate SHA256 {checksum}: {', '.join(ids)}")
    else:
        print("Duplicate SHA256 groups: none")
    print(f"Wrote {args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
