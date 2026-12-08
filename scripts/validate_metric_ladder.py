#!/usr/bin/env python3
"""Run the model-independent Output-Fisher numerical validation."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MODEL_DIRS = {
    "gpt2-small": "gpt2",
    "llama-3-8b": "llama",
    "qwen3-8b": "qwen3",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("all", *MODEL_DIRS), default="all", nargs="?")
    args = parser.parse_args()
    selected = MODEL_DIRS if args.model == "all" else {args.model: MODEL_DIRS[args.model]}
    for model, directory in selected.items():
        script = ROOT / "src" / "metric_ladder" / directory / "validate_output_fisher.py"
        print(f"[metric-ladder validation] {model}", flush=True)
        subprocess.run([sys.executable, str(script)], check=True)


if __name__ == "__main__":
    main()
