#!/usr/bin/env python3
"""Dispatch a steering run to the released model-specific implementation."""

from __future__ import annotations

import argparse
import runpy
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RUNNERS = {
    "gpt2-small": ROOT / "src" / "gpt2" / "run_experiment.py",
    "llama-3-8b": ROOT / "src" / "llama" / "run_llm_experiment.py",
    "qwen3-8b": ROOT / "src" / "qwen3" / "run_llm_experiment.py",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, add_help=False)
    parser.add_argument("--model-family", choices=sorted(RUNNERS), required=True)
    parser.add_argument("-h", "--help", action="store_true")
    args, remainder = parser.parse_known_args()
    runner = RUNNERS[args.model_family]
    if args.help:
        remainder = ["--help", *remainder]
    sys.path.insert(0, str(runner.parent))
    sys.argv = [str(runner), *remainder]
    runpy.run_path(str(runner), run_name="__main__")


if __name__ == "__main__":
    main()
