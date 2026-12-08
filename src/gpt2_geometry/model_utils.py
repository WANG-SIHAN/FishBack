from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

import torch


BUILTIN_TEXTS = [
    "The history of science is full of moments where a simple measurement changed how people understood the world.",
    "Machine learning models often reveal their internal structure most clearly when they are tested under controlled interventions.",
    "A careful experiment should isolate the mechanism of interest while keeping the surrounding assumptions visible.",
    "Information geometry provides a language for comparing probability distributions through local curvature and natural coordinates.",
    "When a language model predicts the next word, its hidden representation is transformed through many nonlinear layers.",
    "The committee reviewed the evidence and concluded that the strongest result came from the simplest baseline comparison.",
    "Researchers collected documents from a broad web corpus and filtered out extremely short or malformed examples.",
    "A useful diagnostic should be easy to compute, stable across random seeds, and directly connected to the theory.",
    "The engineer opened the terminal, inspected the logs, and carefully reproduced the failure on a smaller input.",
    "In modern transformer architectures, residual connections help gradients and local perturbations propagate through depth.",
] * 20


def load_model_and_tokenizer(
    model_name: str,
    *,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
    cache_dir: Optional[str] = None,
):
    from transformers import GPT2LMHeadModel, GPT2Tokenizer

    tokenizer = GPT2Tokenizer.from_pretrained(model_name, cache_dir=cache_dir)
    model = GPT2LMHeadModel.from_pretrained(model_name, cache_dir=cache_dir, torch_dtype=dtype)
    model.to(device)
    model.eval()
    model.config.use_cache = False
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return model, tokenizer


def encode_text(tokenizer, text: str, *, max_length: int) -> List[int]:
    return tokenizer.encode(text, max_length=max_length, truncation=True)


def load_contexts_from_file(tokenizer, path: Path, *, max_length: int, min_length: int, limit: int) -> List[List[int]]:
    raw = path.read_text(encoding="utf-8")
    items: List[str]
    if path.suffix.lower() == ".json":
        data = json.loads(raw)
        if isinstance(data, list):
            items = [str(x["text"] if isinstance(x, dict) and "text" in x else x) for x in data]
        else:
            raise ValueError(f"JSON contexts file must contain a list: {path}")
    else:
        items = [line.strip() for line in raw.splitlines() if line.strip()]

    contexts = []
    for text in items:
        tokens = encode_text(tokenizer, text, max_length=max_length)
        if len(tokens) >= min_length:
            contexts.append(tokens)
        if len(contexts) >= limit:
            break
    return contexts


def sample_contexts(
    tokenizer,
    *,
    source: str = "c4",
    dataset_name: str = "allenai/c4",
    dataset_config: Optional[str] = "en",
    split: str = "validation",
    streaming: bool = True,
    contexts_file: Optional[Path] = None,
    max_length: int = 64,
    min_length: int = 20,
    limit: int = 100,
) -> List[List[int]]:
    if contexts_file is not None:
        contexts = load_contexts_from_file(tokenizer, contexts_file, max_length=max_length, min_length=min_length, limit=limit)
    elif source == "builtin":
        contexts = []
        for text in BUILTIN_TEXTS:
            tokens = encode_text(tokenizer, text, max_length=max_length)
            if len(tokens) >= min_length:
                contexts.append(tokens)
            if len(contexts) >= limit:
                break
    else:
        from datasets import load_dataset

        kwargs = {"split": split, "streaming": streaming}
        if dataset_config:
            dataset = load_dataset(dataset_name, dataset_config, **kwargs)
        else:
            dataset = load_dataset(dataset_name, **kwargs)
        contexts = []
        for example in dataset:
            text = example.get("text", "")
            tokens = encode_text(tokenizer, text, max_length=max_length)
            if len(tokens) >= min_length:
                contexts.append(tokens)
            if len(contexts) >= limit:
                break

    if not contexts:
        raise RuntimeError("No valid contexts were sampled. Check dataset access, contexts file, min length, and tokenizer.")
    return contexts


def save_contexts(contexts: Sequence[Sequence[int]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump([list(map(int, ctx)) for ctx in contexts], handle, indent=2)


def load_context_tokens(path: Path) -> List[List[int]]:
    with path.open("r", encoding="utf-8") as handle:
        return [list(map(int, ctx)) for ctx in json.load(handle)]


def input_ids_from_tokens(tokens: Sequence[int], *, device: torch.device) -> torch.Tensor:
    return torch.tensor([list(tokens)], device=device, dtype=torch.long)


@torch.no_grad()
def get_outputs(model, input_ids: torch.Tensor):
    return model(input_ids=input_ids, output_hidden_states=True, use_cache=False)


def get_logits_and_final_z(model, outputs) -> Tuple[torch.Tensor, torch.Tensor]:
    logits = outputs.logits[0, -1, :].detach()
    # outputs.hidden_states[-1] is the final block output before GPT-2 ln_f.
    z_final = model.transformer.ln_f(outputs.hidden_states[-1])[0, -1, :].detach()
    return logits, z_final


def get_layer_output(outputs, layer_idx: int) -> torch.Tensor:
    # hidden_states[0] is embeddings; hidden_states[layer_idx + 1] is block layer_idx output.
    return outputs.hidden_states[layer_idx + 1][0, -1, :].detach().clone()

