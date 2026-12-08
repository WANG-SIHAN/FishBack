#!/usr/bin/env python3
"""Rebuild metric-ladder statistical tables from an experiment JSONL checkpoint."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MODEL_CONFIG = {
    "gpt2-small": ("gpt2", "gpt2-small"),
    "llama-3-8b": ("llama", "llama-3-8b"),
    "qwen3-8b": ("qwen3", "qwen3-8b"),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=tuple(MODEL_CONFIG))
    parser.add_argument("--input-jsonl", type=Path)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    source_dir, model_label = MODEL_CONFIG[args.model]
    input_jsonl = args.input_jsonl or (
        ROOT / "runs" / f"ladder-{source_dir}" / "metric_ladder_cases.jsonl"
    )
    if not input_jsonl.is_file():
        parser.error(f"Missing checkpoint: {input_jsonl}. Run the matching ladder experiment first, or pass --input-jsonl.")
    output_dir = args.output_dir or (ROOT / "runs" / "metric_ladder_stats" / source_dir)
    stats_script = ROOT / "src" / "metric_ladder" / source_dir / "ladder_stats.py"
    command = [
        sys.executable,
        str(stats_script),
        "--input-jsonl",
        str(input_jsonl),
        "--output-dir",
        str(output_dir),
        "--model",
        model_label,
    ]
    completed = subprocess.run(command, check=False)
    raise SystemExit(completed.returncode)


if __name__ == "__main__":
    main()
