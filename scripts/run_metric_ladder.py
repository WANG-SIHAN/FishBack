#!/usr/bin/env python3
"""Dispatch one of the three released metric-ladder experiments."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ENTRY_POINTS = {
    "gpt2-small": ROOT / "src" / "metric_ladder" / "gpt2" / "run_experiment.py",
    "llama-3-8b": ROOT / "src" / "metric_ladder" / "llama" / "run_llm_experiment.py",
    "qwen3-8b": ROOT / "src" / "metric_ladder" / "qwen3" / "run_llm_experiment.py",
}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run a metric-ladder experiment; remaining arguments are forwarded verbatim.",
        add_help=False,
    )
    parser.add_argument("model", choices=tuple(ENTRY_POINTS))
    args, forwarded = parser.parse_known_args()
    entry_point = ENTRY_POINTS[args.model]
    if not entry_point.exists():
        raise FileNotFoundError(entry_point)
    completed = subprocess.run([sys.executable, str(entry_point), *forwarded], check=False)
    raise SystemExit(completed.returncode)


if __name__ == "__main__":
    main()
