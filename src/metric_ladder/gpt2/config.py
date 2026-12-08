from __future__ import annotations

from pathlib import Path


HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent

DEFAULT_CONCEPTS = ["verb_third", "verb_ing", "verb_past"]
DEFAULT_LAYERS = [3, 6, 9, 11]
DEFAULT_TARGET_PWS = [0.3, 0.5, 0.7, 0.9]
DEFAULT_METHODS = ["euclidean", "output_fisher", "fisher_iter"]

DEFAULT_CONTEXT_CACHE_DIR = REPO_ROOT / "experiment_2" / "results" / "context_cache"
DEFAULT_PARK_DATA_DIR = REPO_ROOT / "experiment_2" / "data" / "park_mappings"

EXPERIMENT_VERSION = "fishback_metric_ladder_gpt2_v1"


def parse_csv(raw: str) -> list[str]:
    return [item.strip() for item in raw.split(",") if item.strip()]


def parse_int_csv(raw: str) -> list[int]:
    return [int(item.strip()) for item in raw.split(",") if item.strip()]


def parse_float_csv(raw: str) -> list[float]:
    return [float(item.strip()) for item in raw.split(",") if item.strip()]
