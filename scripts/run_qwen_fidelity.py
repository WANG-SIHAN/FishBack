#!/usr/bin/env python3
"""Run the full-metric Qwen3-8B approximation diagnostic."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    raise SystemExit(subprocess.call([
        sys.executable, str(ROOT / "src/supplementary/qwen_fidelity/run_experiment.py"),
        *sys.argv[1:],
    ], cwd=ROOT))
