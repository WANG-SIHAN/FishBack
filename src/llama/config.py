from __future__ import annotations

from pathlib import Path


HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
ARTIFACT_ROOT = HERE.parents[1]

EXPERIMENT_VERSION = "experiment_llama_v1_jvp_zspace_decomposed_fisher_cmin05"

DEFAULT_CONCEPTS = ["verb_third", "verb_ing"]
DEFAULT_TARGET_PWS = [0.3, 0.5, 0.7, 0.9]
DEFAULT_METHODS = ["euclidean", "caa", "actadd", "iti", "rep_surgery", "reft_r1", "ours"]

LLAMA_LAYERS = [8, 16, 24]
LLAMA_HEAD_DIM = 128

DEFAULT_PARK_DATA_DIR = ARTIFACT_ROOT / "data" / "concepts"
DEFAULT_CONTEXT_CACHE_DIR = ARTIFACT_ROOT / "data" / "contexts" / "llama"


def parse_csv(text: str | None) -> list[str]:
    if not text:
        return []
    return [part.strip() for part in str(text).split(",") if part.strip()]


def parse_int_csv(text: str | None) -> list[int]:
    return [int(x) for x in parse_csv(text)]


def parse_float_csv(text: str | None) -> list[float]:
    return [float(x) for x in parse_csv(text)]


def infer_model_key(model_name: str, explicit: str = "auto") -> str:
    if explicit and explicit != "auto":
        if explicit != "llama":
            raise ValueError("This experiment is Llama-only. Use --model-key llama or --model-key auto.")
        return explicit
    lowered = str(model_name).lower()
    if "llama" in lowered:
        return "llama"
    raise ValueError("Could not infer Llama model family. Pass --model-key llama.")


def model_dtype(name: str):
    import torch

    mapping = {
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    key = str(name).lower()
    if key not in mapping:
        raise ValueError(f"Unsupported dtype: {name}")
    return mapping[key]
