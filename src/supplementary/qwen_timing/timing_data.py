"""Fixed pre-timing selection and model-specific archived context hydration."""

from __future__ import annotations

import json
import math
from pathlib import Path


SPECS = {
    "qwen3-8b": {"layer": 18, "repo": "Qwen/Qwen3-8B", "family": "qwen3", "dtype": "float16",
                  "contexts": "qwen3_verb_third_contexts.json", "top_k": 1000, "test_pool_size": 100},
}
TARGETS = (0.3, 0.5, 0.7, 0.9)


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def save_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(json_safe(payload), indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def json_safe(value):
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    return value


def hydrate_rows(rows, tokenizer):
    hydrated = []
    for index, row in enumerate(rows):
        item = dict(row)
        item.setdefault("context_id", index)
        if "input_ids" not in item:
            # Identical settings to the released hydrate_eval_contexts.py.
            # The cap recreates the archived input; it is not a shorter timing input.
            item["input_ids"] = tokenizer.encode(item["text"], max_length=256,
                                                  truncation=True, add_special_tokens=True)
        expected = int(item.get("seq_len", len(item["input_ids"])))
        if len(item["input_ids"]) != expected or not 0 <= int(item["position"]) < expected:
            raise ValueError(f"Context {item['context_id']}: archived seq_len/position mismatch.")
        item["seq_len"] = expected
        hydrated.append(item)
    return hydrated


def training_overlap_ids(training_rows, test_rows):
    overlaps = set()
    for train in training_rows:
        train_prefix = train["input_ids"][:int(train["position"]) + 1]
        for case in test_rows:
            case_prefix = case["input_ids"][:int(case["position"]) + 1]
            a, b = train.get("text", ""), case.get("text", "")
            length = min(240, len(a), len(b))
            if train_prefix == case_prefix or (length >= 40 and a[:length] == b[:length]):
                overlaps.add(int(case["context_id"]))
    return sorted(overlaps)


def prepare_contexts(data_dir, model, tokenizer, selected_ids):
    payload = load_json(Path(data_dir) / SPECS[model]["contexts"])
    if model == "qwen3-8b":
        for split in ("train_base", "train_target", "test_base"):
            if any("input_ids" not in row for row in payload[split]):
                raise ValueError(f"Qwen cache {split} lacks full input_ids; do not retokenize its 500-character previews.")
    test = hydrate_rows(payload["test_base"], tokenizer)
    expected_pool = SPECS[model]["test_pool_size"]
    if len(test) != expected_pool:
        raise ValueError(f"Expected the complete {expected_pool}-context released test pool, found {len(test)}.")
    by_id = {int(row["context_id"]): row for row in test}
    if len(by_id) != len(test) or any(i not in by_id for i in selected_ids):
        raise ValueError("Archived test IDs are duplicated or missing.")
    training = payload
    for split in ("train_base", "train_target"):
        if len(training.get(split, [])) < 200:
            raise ValueError(f"CAA resource missing: {model} {split} has fewer than 200 archived contexts.")
    selected = [by_id[i] for i in selected_ids]
    base = hydrate_rows(training["train_base"][:200], tokenizer)
    target = hydrate_rows(training["train_target"][:200], tokenizer)
    overlaps = training_overlap_ids(base + target, selected)
    if overlaps:
        raise ValueError(f"CAA training overlaps timed test contexts {overlaps}.")
    return test, selected, base, target
