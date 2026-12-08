#!/usr/bin/env python3
"""Run paired Qwen3-8B per-case timing."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    raise SystemExit(subprocess.call([
        sys.executable, str(ROOT / "src/supplementary/qwen_timing/run_experiment.py"),
        *sys.argv[1:],
    ], cwd=ROOT))
