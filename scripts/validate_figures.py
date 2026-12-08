#!/usr/bin/env python3
"""Validate that the five released/reproduced figure PDFs are nonempty."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


STEMS = (
    "fig_geometry",
    "fig_offtarget_gpt2",
    "fig_offtarget_8b",
    "fig_ablation_gpt2",
    "fig_ablation_8b",
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure-dir", type=Path, default=Path(__file__).resolve().parents[1] / "figures")
    args = parser.parse_args()
    rows = []
    for stem in STEMS:
        path = args.figure_dir / f"{stem}.pdf"
        if not path.is_file() or path.stat().st_size < 1_000:
            raise RuntimeError(f"Missing or empty figure: {path}")
        header = path.read_bytes()[:5]
        if header != b"%PDF-":
            raise RuntimeError(f"Not a PDF: {path}")
        rows.append({"figure": stem, "bytes": path.stat().st_size})
    print(json.dumps({"status": "PASS", "figures": rows}, indent=2))


if __name__ == "__main__":
    main()
