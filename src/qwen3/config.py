from __future__ import annotations

from pathlib import Path


HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
ARTIFACT_ROOT = HERE.parents[1]

EXPERIMENT_VERSION = "experiment_qwen3_v2_n100_jvp_zspace_decomposed_fisher_cmin05_logratio"

DEFAULT_CONCEPTS = ["verb_third", "verb_ing", "verb_past"]
DEFAULT_TARGET_PWS = [0.3, 0.5, 0.7, 0.9]
DEFAULT_METHODS = ["euclidean", "caa", "actadd", "iti", "rep_surgery", "reft_r1", "ours"]

QWEN3_LAYERS_36 = [6, 18, 27]
QWEN3_LAYERS_32 = [8, 16, 24]

DEFAULT_PARK_DATA_DIR = ARTIFACT_ROOT / "data" / "concepts"
DEFAULT_CONTEXT_CACHE_DIR = ARTIFACT_ROOT / "data" / "contexts" / "qwen3"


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
        if explicit != "qwen3":
            raise ValueError("This experiment is Qwen3-only. Use --model-key qwen3 or --model-key auto.")
        return explicit
    lowered = str(model_name).lower()
    if "qwen3" in lowered or "qwen-3" in lowered or "qwen" in lowered:
        return "qwen3"
    raise ValueError("Could not infer Qwen3 model family. Pass --model-key qwen3.")


def default_layers_for_n_layers(n_layers: int) -> list[int]:
    if int(n_layers) == 36:
        return list(QWEN3_LAYERS_36)
    if int(n_layers) == 32:
        return list(QWEN3_LAYERS_32)
    # Keep the same approximate relative depths for unexpected Qwen variants.
    return sorted({max(0, round(0.17 * (int(n_layers) - 1))), round(0.50 * (int(n_layers) - 1)), round(0.75 * (int(n_layers) - 1))})


def infer_head_dim(model) -> int:
    config = getattr(model, "config", None)
    for name in ("head_dim", "hidden_size_per_attention_head"):
        value = getattr(config, name, None)
        if value:
            return int(value)
    hidden_size = int(getattr(config, "hidden_size"))
    n_heads = int(getattr(config, "num_attention_heads"))
    return hidden_size // n_heads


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
