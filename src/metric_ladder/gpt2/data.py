from __future__ import annotations

import json
import gzip
import shutil
import time
import urllib.request
from pathlib import Path
from typing import Dict, Iterable, Sequence

import torch


PARK_REPO_URL = "https://github.com/KihoPark/dual-steering"
PARK_RAW_BASE = "https://raw.githubusercontent.com/KihoPark/dual-steering/main/data"

PARK_CONCEPTS = {
    "verb_third": {
        "display_name": "verb -> third-person",
        "mapping_file": "mapping_verb_third.json",
        "source_url": f"{PARK_RAW_BASE}/mapping_verb_third.json",
    },
    "verb_ing": {
        "display_name": "verb -> ing",
        "mapping_file": "mapping_verb_ing.json",
        "source_url": f"{PARK_RAW_BASE}/mapping_verb_ing.json",
    },
    "verb_past": {
        "display_name": "verb -> past",
        "mapping_file": "mapping_verb_past.json",
        "source_url": f"{PARK_RAW_BASE}/mapping_verb_past.json",
    },
}


def clean_park_token(token: str) -> str:
    # Park's released mappings may contain GPT-2/Gemma word-start markers.
    return token.replace("▁", " ").replace("Ġ", " ").strip()


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def save_json(data: object, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False)
    tmp.replace(path)


def load_park_mapping(concept_name: str, data_dir: Path, *, download: bool = False) -> tuple[Dict[str, str], dict]:
    if concept_name not in PARK_CONCEPTS:
        raise ValueError(f"Unknown concept {concept_name}; available: {sorted(PARK_CONCEPTS)}")
    spec = PARK_CONCEPTS[concept_name]
    path = data_dir / spec["mapping_file"]
    source = "local"
    if not path.exists() and download:
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(spec["source_url"], path)
        source = "downloaded_from_github"
    if not path.exists():
        raise FileNotFoundError(f"Missing mapping file: {path}")
    mapping = load_json(path)
    return mapping, {
        "concept": concept_name,
        "display_name": spec["display_name"],
        "mapping_file": str(path),
        "mapping_source": source,
        "github_repo": PARK_REPO_URL,
        "source_url": spec["source_url"],
        "n_mapping_entries_raw": len(mapping),
    }


def encode_single_token(tokenizer, word: str) -> tuple[int | None, list[dict]]:
    attempts = []
    candidates = [word, clean_park_token(word), " " + clean_park_token(word)]
    seen = set()
    for candidate in candidates:
        if candidate in seen:
            continue
        seen.add(candidate)
        ids = tokenizer.encode(candidate, add_special_tokens=False)
        attempts.append({"candidate": candidate, "ids": [int(x) for x in ids]})
        if len(ids) == 1:
            return int(ids[0]), attempts
    return None, attempts


def build_concept_groups(valid_pairs: Sequence[dict]) -> list[dict]:
    by_target: dict[int, dict] = {}
    for pair in valid_pairs:
        target_id = int(pair["token_id_1"])
        group = by_target.setdefault(
            target_id,
            {
                "group_id": len(by_target),
                "base_token_ids": set(),
                "target_token_ids": set(),
                "pairs": [],
            },
        )
        group["base_token_ids"].add(int(pair["token_id_0"]))
        group["target_token_ids"].add(target_id)
        group["pairs"].append(
            {
                "word0": pair["word0"],
                "word1": pair["word1"],
                "token_id_0": int(pair["token_id_0"]),
                "token_id_1": target_id,
            }
        )
    groups = []
    for group in by_target.values():
        groups.append(
            {
                "group_id": int(group["group_id"]),
                "base_token_ids": sorted(int(x) for x in group["base_token_ids"]),
                "target_token_ids": sorted(int(x) for x in group["target_token_ids"]),
                "pairs": group["pairs"],
            }
        )
    return groups


def mapping_to_token_pairs(tokenizer, concept_name: str, mapping: Dict[str, str]) -> tuple[list[dict], list[dict], list[dict]]:
    valid_pairs = []
    invalid_pairs = []
    seen = set()
    for raw_base, raw_target in mapping.items():
        base_id, base_attempts = encode_single_token(tokenizer, raw_base)
        target_id, target_attempts = encode_single_token(tokenizer, raw_target)
        base_word = clean_park_token(raw_base)
        target_word = clean_park_token(raw_target)
        if base_id is None or target_id is None:
            invalid_pairs.append(
                {
                    "raw_base": raw_base,
                    "raw_target": raw_target,
                    "word0": base_word,
                    "word1": target_word,
                    "base_attempts": base_attempts,
                    "target_attempts": target_attempts,
                    "reason": "not_single_token_in_current_tokenizer",
                }
            )
            continue
        key = (base_id, target_id)
        if key in seen:
            continue
        seen.add(key)
        valid_pairs.append(
            {
                "concept": concept_name,
                "raw_base": raw_base,
                "raw_target": raw_target,
                "word0": base_word,
                "word1": target_word,
                "token_id_0": int(base_id),
                "token_id_1": int(target_id),
            }
        )
    return valid_pairs, invalid_pairs, build_concept_groups(valid_pairs)


def load_context_cache(cache_dir: Path, concept_name: str, *, n_train_per_class: int, n_test_contexts: int) -> tuple[dict, dict]:
    path = cache_dir / f"{concept_name}_contexts.json"
    if not path.exists():
        raise FileNotFoundError(
            f"Missing context cache {path}. Re-run experiment_2 context selection or provide a populated cache directory."
        )
    data = load_json(path)
    requirements = {
        "train_base": n_train_per_class,
        "train_target": n_train_per_class,
        "test_base": n_test_contexts,
    }
    for split, need in requirements.items():
        found = len(data.get(split, []))
        if found < need:
            raise RuntimeError(f"{concept_name} cache split {split} has {found} contexts, need {need}.")
    selected = {
        "train_base": data["train_base"][:n_train_per_class],
        "train_target": data["train_target"][:n_train_per_class],
        "test_base": data["test_base"][:n_test_contexts],
    }
    meta = dict(data.get("metadata", {}))
    meta.update(
        {
            "cache_path": str(path),
            "selected_train_base": n_train_per_class,
            "selected_train_target": n_train_per_class,
            "selected_test_base": n_test_contexts,
        }
    )
    return selected, meta


def read_texts_file(path: Path) -> Iterable[str]:
    raw = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        data = json.loads(raw)
        for item in data:
            yield str(item["text"] if isinstance(item, dict) and "text" in item else item)
    elif path.suffix.lower() == ".jsonl":
        for line in raw.splitlines():
            if line.strip():
                obj = json.loads(line)
                yield str(obj.get("text", obj))
    else:
        for line in raw.splitlines():
            if line.strip():
                yield line.strip()


def download_with_retries(url: str, path: Path, *, retries: int, timeout: int) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    for attempt in range(int(retries)):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as response, tmp.open("wb") as handle:
                shutil.copyfileobj(response, handle, length=1024 * 1024)
            tmp.replace(path)
            return
        except Exception:
            if tmp.exists():
                tmp.unlink()
            if attempt + 1 >= int(retries):
                raise
            time.sleep(min(2**attempt, 30))


def iter_c4_direct_shards(
    *,
    mirror_base_url: str,
    dataset_config: str,
    split: str,
    num_shards: int,
    start_shard: int = 0,
    shard_cache_dir: str | None = None,
    retries: int = 5,
    timeout: int = 300,
) -> Iterable[str]:
    if split not in {"validation", "train"}:
        raise ValueError("Direct C4 loader currently supports split=validation or split=train.")
    split_name = "validation" if split == "validation" else "train"
    base = mirror_base_url.rstrip("/")
    for shard_idx in range(int(start_shard), int(num_shards)):
        url = f"{base}/{dataset_config}/c4-{split_name}.{shard_idx:05d}-of-{num_shards:05d}.json.gz"
        if shard_cache_dir:
            cache_dir = Path(shard_cache_dir)
            cache_dir.mkdir(parents=True, exist_ok=True)
            local_path = cache_dir / f"{dataset_config}_c4-{split_name}.{shard_idx:05d}-of-{num_shards:05d}.json.gz"
            if not local_path.exists() or local_path.stat().st_size == 0:
                download_with_retries(url, local_path, retries=retries, timeout=timeout)
            with gzip.open(local_path, "rt", encoding="utf-8") as handle:
                for line in handle:
                    if not line.strip():
                        continue
                    obj = json.loads(line)
                    if "text" in obj:
                        yield str(obj["text"])
        else:
            for attempt in range(int(retries)):
                try:
                    with urllib.request.urlopen(url, timeout=timeout) as response:
                        with gzip.GzipFile(fileobj=response) as gz:
                            for raw_line in gz:
                                if not raw_line.strip():
                                    continue
                                obj = json.loads(raw_line.decode("utf-8"))
                                if "text" in obj:
                                    yield str(obj["text"])
                    break
                except Exception:
                    if attempt + 1 >= int(retries):
                        raise
                    time.sleep(min(2**attempt, 30))


def _concept_token_sets(groups: Sequence[dict]) -> tuple[set[int], set[int]]:
    base_ids: set[int] = set()
    target_ids: set[int] = set()
    for group in groups:
        base_ids.update(int(x) for x in group["base_token_ids"])
        target_ids.update(int(x) for x in group["target_token_ids"])
    return base_ids, target_ids


@torch.no_grad()
def select_contexts_park(
    model,
    tokenizer,
    concept_name: str,
    groups: Sequence[dict],
    *,
    device: torch.device,
    text_source: Iterable[str],
    max_scan_sequences: int,
    max_tokens: int,
    n_train_per_class: int,
    n_test_contexts: int,
    top3_prob_threshold: float,
) -> dict:
    base_ids, target_ids = _concept_token_sets(groups)
    required_base = int(n_train_per_class) + int(n_test_contexts)
    required_target = int(n_train_per_class)
    base_contexts: list[dict] = []
    target_contexts: list[dict] = []
    scanned = 0
    for text in text_source:
        scanned += 1
        input_ids = tokenizer.encode(str(text), max_length=max_tokens, truncation=True, add_special_tokens=False)
        if len(input_ids) < 20:
            if scanned >= max_scan_sequences:
                break
            continue
        input_tensor = torch.tensor([input_ids], device=device, dtype=torch.long)
        outputs = model(input_ids=input_tensor, output_hidden_states=False, use_cache=False)
        logits = outputs.logits[0]
        for pos in range(len(input_ids)):
            probs = torch.softmax(logits[pos].float(), dim=0)
            top3_probs, top3_ids = torch.topk(probs, 3)
            if float(top3_probs.sum().detach().cpu().item()) < float(top3_prob_threshold):
                continue
            top3_list = [int(x) for x in top3_ids.detach().cpu().tolist()]
            top3_set = set(top3_list)
            row = {
                "concept": concept_name,
                "context_type": "park_c4_final_v4_reselected",
                "text": str(text)[:500],
                "input_ids": [int(x) for x in input_ids],
                "position": int(pos),
                "top3_token_ids": top3_list,
                "top3_probs": [float(x) for x in top3_probs.detach().cpu().tolist()],
            }
            if top3_set.issubset(base_ids) and len(base_contexts) < required_base:
                row["class_label"] = 0
                base_contexts.append(row)
            elif top3_set.issubset(target_ids) and len(target_contexts) < required_target:
                row["class_label"] = 1
                target_contexts.append(row)
            if len(base_contexts) >= required_base and len(target_contexts) >= required_target:
                break
        if len(base_contexts) >= required_base and len(target_contexts) >= required_target:
            break
        if scanned >= max_scan_sequences:
            break

    data = {
        "train_base": base_contexts[:n_train_per_class],
        "train_target": target_contexts[:n_train_per_class],
        "test_base": base_contexts[n_train_per_class : n_train_per_class + n_test_contexts],
        "test_target": [],
        "metadata": {
            "scanned_sequences": int(scanned),
            "n_train_base": min(len(base_contexts), n_train_per_class),
            "n_train_target": min(len(target_contexts), n_train_per_class),
            "n_test_base": max(0, min(len(base_contexts) - n_train_per_class, n_test_contexts)),
            "requested_train_per_class": int(n_train_per_class),
            "requested_test_base": int(n_test_contexts),
            "selection_complete": len(base_contexts) >= required_base and len(target_contexts) >= required_target,
            "selection_rule": "Park top-3 subset of base/target token sets with cumulative probability threshold.",
        },
    }
    if not data["metadata"]["selection_complete"]:
        raise RuntimeError(
            f"{concept_name}: context reselection incomplete after {scanned} sequences "
            f"(base {len(base_contexts)}/{required_base}, target {len(target_contexts)}/{required_target})."
        )
    return data
