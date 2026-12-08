from __future__ import annotations

import os
import sys
from pathlib import Path

from run_llm_experiment import main


HERE = Path(__file__).resolve().parent


def has_option(argv: list[str], name: str) -> bool:
    return name in argv or any(arg.startswith(name + "=") for arg in argv)


def option_value(argv: list[str], name: str) -> str | None:
    for index, arg in enumerate(argv):
        if arg == name and index + 1 < len(argv):
            return argv[index + 1]
        if arg.startswith(name + "="):
            return arg.split("=", 1)[1]
    return None


def prepare_argv(argv: list[str]) -> list[str]:
    if "-h" in argv or "--help" in argv:
        return argv
    if not has_option(argv, "--c4-address"):
        raise SystemExit(
            "Missing --c4-address. Pass a local C4 shard directory/file or an HTTP(S) C4 address."
        )

    prepared = list(argv)
    if not has_option(prepared, "--model-name") and not has_option(prepared, "--model"):
        model_path = os.environ.get("LLAMA_MODEL_PATH")
        if not model_path:
            raise SystemExit(
                "Missing --model-name and LLAMA_MODEL_PATH is not set. "
                "Pass --model-name /path/to/Meta-Llama-3-8B once, or export LLAMA_MODEL_PATH."
            )
        prepared.extend(["--model-name", model_path])

    if not has_option(prepared, "--context-cache-dir"):
        prepared.extend(["--context-cache-dir", str(HERE / "results" / "context_cache")])
    if not has_option(prepared, "--output-dir"):
        prepared.extend(["--output-dir", str(HERE / "results")])
    if not has_option(prepared, "--park-data-dir"):
        bundled = HERE / "data" / "park_mappings"
        legacy = HERE.parent / "experiment_2" / "data" / "park_mappings"
        prepared.extend(
            ["--park-data-dir", str(bundled if bundled.exists() else legacy)]
        )

    if "--build-contexts-if-missing" not in prepared:
        prepared.append("--build-contexts-if-missing")
    if "--resume" not in prepared:
        prepared.append("--resume")

    cache_dir = option_value(prepared, "--context-cache-dir")
    output_dir = option_value(prepared, "--output-dir")
    print("[combined-run] C4 selection and Llama experiment will run in one process.")
    print(f"[combined-run] context cache: {cache_dir}")
    print(f"[combined-run] output directory: {output_dir}")
    return prepared


if __name__ == "__main__":
    sys.argv = [sys.argv[0], *prepare_argv(sys.argv[1:])]
    main()
