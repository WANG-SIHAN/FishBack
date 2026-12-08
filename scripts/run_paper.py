#!/usr/bin/env python3
"""Run a paper configuration using the original model-specific implementation."""
from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def build_command(args, forwarded):
    presets = json.loads((ROOT / "configs/paper_runs.json").read_text(encoding="utf-8"))
    preset = presets[args.experiment]
    if preset["requires_model"] and not args.model_name:
        raise ValueError("Pass --model-name with the model name or local model directory.")
    output = Path(args.output_dir or ROOT / "runs" / args.experiment).resolve()
    cache_defaults = {
        "gpt2": ROOT / "data/contexts/gpt2",
        "ladder-gpt2": ROOT / "data/contexts/gpt2",
    }
    cache = Path(args.context_cache or cache_defaults.get(args.experiment, ROOT / "runs" / f"{args.experiment}_contexts")).resolve()
    values = dict(root=str(ROOT), model_name=args.model_name or "", output_dir=str(output), context_cache=str(cache))
    command = [sys.executable, str(ROOT / preset["entrypoint"])]
    command += [value.format(**values) for value in preset["args"]]
    if args.device:
        command += ["--device", args.device]
    command += forwarded[1:] if forwarded[:1] == ["--"] else forwarded
    return command


def main():
    presets = json.loads((ROOT / "configs/paper_runs.json").read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=tuple(presets))
    parser.add_argument("--model-name")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--context-cache", type=Path)
    parser.add_argument("--device")
    parser.add_argument("--dry-run", action="store_true", help="Print the full command without loading a model.")
    args, forwarded = parser.parse_known_args()
    try:
        command = build_command(args, forwarded)
    except ValueError as exc:
        parser.error(str(exc))
    print(shlex.join(command), flush=True)
    if not args.dry_run:
        return subprocess.call(command, cwd=ROOT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
