#!/usr/bin/env python3
"""Run the exact GPT-2 Small pullback-Fisher geometry experiment."""

from __future__ import annotations

import runpy
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "src" / "gpt2_geometry" / "run_experiment.py"


if __name__ == "__main__":
    sys.path.insert(0, str(RUNNER.parent))
    sys.argv[0] = str(RUNNER)
    runpy.run_path(str(RUNNER), run_name="__main__")
