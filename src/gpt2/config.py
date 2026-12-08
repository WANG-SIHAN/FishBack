from __future__ import annotations

from pathlib import Path


HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
ARTIFACT_ROOT = HERE.parents[1]

DEFAULT_CONCEPTS = ["verb_third", "verb_ing", "verb_past"]
DEFAULT_LAYERS = [3, 6, 9, 11]
DEFAULT_TARGET_PWS = [0.3, 0.5, 0.7, 0.9]
DEFAULT_METHODS = ["euclidean", "caa", "actadd", "iti", "rep_surgery", "reft_r1", "fisher_iter"]

DEFAULT_CONTEXT_CACHE_DIR = ARTIFACT_ROOT / "data" / "contexts" / "gpt2"
DEFAULT_PARK_DATA_DIR = ARTIFACT_ROOT / "data" / "concepts"

EXPERIMENT_VERSION = "experiment_2_final_v7_independent_fixed_calibration"


def parse_csv(raw: str) -> list[str]:
    return [item.strip() for item in raw.split(",") if item.strip()]


def parse_int_csv(raw: str) -> list[int]:
    return [int(item.strip()) for item in raw.split(",") if item.strip()]


def parse_float_csv(raw: str) -> list[float]:
    return [float(item.strip()) for item in raw.split(",") if item.strip()]
