from __future__ import annotations

import gzip
import json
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


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def save_json(data: object, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False)
    tmp.replace(path)


def clean_park_token(token: str) -> str:
    text = str(token)
    for marker in ("Ġ", "▁", "Ċ", "\u0120", "\u2581"):
        text = text.replace(marker, " ")
    return text.strip()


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
        raise FileNotFoundError(f"Missing Park mapping file: {path}")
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
    cleaned = clean_park_token(word)
    candidates = [word, cleaned, " " + cleaned, "▁" + cleaned, "Ġ" + cleaned]
    attempts: list[dict] = []
    seen: set[str] = set()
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
    valid_pairs: list[dict] = []
    invalid_pairs: list[dict] = []
    seen: set[tuple[int, int]] = set()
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


@torch.no_grad()
def filter_pairs_by_frequency(
    model,
    valid_pairs: Sequence[dict],
    test_contexts: Sequence[dict],
    *,
    device: torch.device,
    top_n: int,
) -> tuple[list[dict], dict]:
    """Keep the concept pairs that carry probability mass on test contexts.

    Large LLM tokenizers can validate hundreds of Park pairs. Most of those
    pairs receive essentially zero mass in a given natural-context test set,
    which dilutes ``P^W`` and its gradient. This deterministic filter ranks
    pairs by the average ``p(base)+p(target)`` contribution across the selected
    test contexts and keeps the top ``top_n`` pairs.
    """
    if int(top_n) <= 0 or int(top_n) >= len(valid_pairs):
        groups = build_concept_groups(valid_pairs)
        return list(valid_pairs), {
            "enabled": False,
            "requested_top_n": int(top_n),
            "n_pairs_before": len(valid_pairs),
            "n_pairs_after": len(valid_pairs),
            "mass_coverage": 1.0,
            "note": "pair filter disabled or top_n >= number of valid pairs",
            "groups_after": len(groups),
        }
    if not test_contexts:
        raise RuntimeError("Cannot frequency-filter concept pairs without test contexts.")
    scores = torch.zeros(len(valid_pairs), dtype=torch.float64)
    initial_pws_full: list[float] = []
    for ctx in test_contexts:
        input_ids = torch.tensor([ctx["input_ids"]], device=device, dtype=torch.long)
        attention_mask = torch.ones_like(input_ids, dtype=torch.bool, device=device)
        pos = int(ctx["position"])
        outputs = model(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=False, use_cache=False)
        probs = torch.softmax(outputs.logits[0, pos, :].float(), dim=0)
        base_sum = 0.0
        target_sum = 0.0
        for idx, pair in enumerate(valid_pairs):
            contribution = probs[int(pair["token_id_0"])].detach().double() + probs[int(pair["token_id_1"])].detach().double()
            scores[idx] += contribution.cpu()
            base_sum += float(probs[int(pair["token_id_0"])].detach().cpu().item())
            target_sum += float(probs[int(pair["token_id_1"])].detach().cpu().item())
        initial_pws_full.append(target_sum / max(base_sum + target_sum, 1e-30))
    scores = scores / max(len(test_contexts), 1)
    top_indices = torch.argsort(scores, descending=True)[: int(top_n)]
    filtered = [valid_pairs[int(i)] for i in top_indices.tolist()]
    total_mass = float(scores[top_indices].sum().item())
    full_mass = float(scores.sum().item())
    groups = build_concept_groups(filtered)

    filtered_base = [int(pair["token_id_0"]) for pair in filtered]
    filtered_target = [int(pair["token_id_1"]) for pair in filtered]
    initial_pws_filtered: list[float] = []
    mass_filtered_by_context: list[float] = []
    for ctx in test_contexts:
        input_ids = torch.tensor([ctx["input_ids"]], device=device, dtype=torch.long)
        attention_mask = torch.ones_like(input_ids, dtype=torch.bool, device=device)
        pos = int(ctx["position"])
        outputs = model(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=False, use_cache=False)
        probs = torch.softmax(outputs.logits[0, pos, :].float(), dim=0)
        prob_device = probs.device
        base_index = torch.tensor(filtered_base, device=prob_device, dtype=torch.long)
        target_index = torch.tensor(filtered_target, device=prob_device, dtype=torch.long)
        base_mass = float(probs[base_index].sum().detach().cpu().item())
        target_mass = float(probs[target_index].sum().detach().cpu().item())
        mass_filtered_by_context.append(base_mass + target_mass)
        initial_pws_filtered.append(target_mass / max(base_mass + target_mass, 1e-30))

    def _summary(values: list[float]) -> dict:
        arr = torch.tensor(values, dtype=torch.float64)
        return {
            "n": int(arr.numel()),
            "min": float(arr.min().item()) if arr.numel() else None,
            "max": float(arr.max().item()) if arr.numel() else None,
            "mean": float(arr.mean().item()) if arr.numel() else None,
            "median": float(arr.median().item()) if arr.numel() else None,
        }

    meta = {
        "enabled": True,
        "selection_rule": "top average p(base)+p(target) on test_base contexts",
        "requested_top_n": int(top_n),
        "n_pairs_before": len(valid_pairs),
        "n_pairs_after": len(filtered),
        "groups_after": len(groups),
        "mass_coverage": total_mass / max(full_mass, 1e-30),
        "full_average_pair_mass_sum": full_mass,
        "filtered_average_pair_mass_sum": total_mass,
        "initial_pw_full": _summary(initial_pws_full),
        "initial_pw_filtered": _summary(initial_pws_filtered),
        "filtered_mass_by_context": _summary(mass_filtered_by_context),
        "top_pair_preview": [
            {
                "rank": rank + 1,
                "word0": filtered[rank]["word0"],
                "word1": filtered[rank]["word1"],
                "token_id_0": int(filtered[rank]["token_id_0"]),
                "token_id_1": int(filtered[rank]["token_id_1"]),
                "avg_mass": float(scores[int(top_indices[rank])].item()),
            }
            for rank in range(min(20, len(filtered)))
        ],
    }
    return filtered, meta


def _concept_token_sets(groups: Sequence[dict]) -> tuple[set[int], set[int]]:
    base_ids: set[int] = set()
    target_ids: set[int] = set()
    for group in groups:
        base_ids.update(int(x) for x in group["base_token_ids"])
        target_ids.update(int(x) for x in group["target_token_ids"])
    return base_ids, target_ids


def load_context_cache(
    cache_dir: Path,
    model_key: str,
    concept_name: str,
    *,
    n_train_per_class: int,
    n_test_contexts: int,
) -> tuple[dict, dict]:
    candidates = [
        cache_dir / f"{model_key}_{concept_name}_contexts.json",
        cache_dir / f"{concept_name}_contexts.json",
    ]
    path = next((p for p in candidates if p.exists()), candidates[0])
    if not path.exists():
        raise FileNotFoundError(f"Missing context cache: {path}")
    data = load_json(path)
    requirements = {
        "train_base": int(n_train_per_class),
        "train_target": int(n_train_per_class),
        "test_base": int(n_test_contexts),
    }
    for split, need in requirements.items():
        found = len(data.get(split, []))
        if found < need:
            raise RuntimeError(f"{path.name} split {split} has {found}, need {need}.")
    selected = {
        "train_base": data["train_base"][:n_train_per_class],
        "train_target": data["train_target"][:n_train_per_class],
        "test_base": data["test_base"][:n_test_contexts],
        "test_target": data.get("test_target", [])[:n_test_contexts],
    }
    meta = dict(data.get("metadata", {}))
    meta.update(
        {
            "cache_path": str(path),
            "selected_train_base": int(n_train_per_class),
            "selected_train_target": int(n_train_per_class),
            "selected_test_base": int(n_test_contexts),
        }
    )
    return selected, meta


def read_texts_file(path: Path) -> Iterable[str]:
    raw = path.read_text(encoding="utf-8")
    suffix = path.suffix.lower()
    if suffix == ".json":
        data = json.loads(raw)
        for item in data:
            yield str(item["text"] if isinstance(item, dict) and "text" in item else item)
    elif suffix == ".jsonl":
        for line in raw.splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            yield str(obj.get("text", obj))
    else:
        for line in raw.splitlines():
            if line.strip():
                yield line.strip()


def _text_from_c4_record(record) -> str | None:
    if isinstance(record, dict):
        value = record.get("text")
        return str(value) if value is not None else None
    if isinstance(record, str):
        return record
    return None


def _iter_c4_json_lines(lines: Iterable[str], *, source: str) -> Iterable[str]:
    for line_number, raw_line in enumerate(lines, start=1):
        line = raw_line.strip()
        if not line:
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise RuntimeError(
                f"Invalid JSON in C4 source {source} at line {line_number}: {exc}"
            ) from exc
        text = _text_from_c4_record(record)
        if text:
            yield text


def iter_c4_local_file(path: Path) -> Iterable[str]:
    """Read a local C4 shard or a pre-extracted text/JSONL source."""
    path = path.expanduser().resolve()
    lowered = path.name.lower()
    if lowered.endswith(".gz"):
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            if lowered.endswith((".json.gz", ".jsonl.gz", ".ndjson.gz")):
                yield from _iter_c4_json_lines(handle, source=str(path))
            else:
                for line in handle:
                    if line.strip():
                        yield line.strip()
        return

    if lowered.endswith((".jsonl", ".ndjson")):
        with path.open("r", encoding="utf-8") as handle:
            yield from _iter_c4_json_lines(handle, source=str(path))
        return

    if lowered.endswith(".json"):
        with path.open("r", encoding="utf-8") as handle:
            first = ""
            while True:
                char = handle.read(1)
                if not char:
                    return
                if not char.isspace():
                    first = char
                    break
            handle.seek(0)
            if first == "[":
                payload = json.load(handle)
                for record in payload:
                    text = _text_from_c4_record(record)
                    if text:
                        yield text
            else:
                yield from _iter_c4_json_lines(handle, source=str(path))
        return

    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield line.strip()


def discover_c4_local_files(directory: Path) -> list[Path]:
    supported_suffixes = (
        ".json.gz",
        ".jsonl.gz",
        ".ndjson.gz",
        ".txt.gz",
        ".jsonl",
        ".ndjson",
        ".json",
        ".txt",
    )
    files = [
        path
        for path in directory.rglob("*")
        if path.is_file()
        and path.name.lower().endswith(supported_suffixes)
        and not path.name.lower().endswith(".tmp")
    ]
    files.sort(key=lambda path: path.relative_to(directory).as_posix())
    if not files:
        raise FileNotFoundError(
            f"No supported C4 files found under {directory}. "
            f"Expected one of: {', '.join(supported_suffixes)}"
        )
    return files


def iter_c4_local_source(path: Path) -> Iterable[str]:
    path = path.expanduser().resolve()
    if path.is_file():
        yield from iter_c4_local_file(path)
        return
    if not path.is_dir():
        raise FileNotFoundError(f"C4 source does not exist: {path}")
    for shard_path in discover_c4_local_files(path):
        yield from iter_c4_local_file(shard_path)


def iter_c4_remote_file(
    url: str,
    *,
    retries: int,
    timeout: int,
) -> Iterable[str]:
    """Stream one remote JSON/JSONL gzip shard without silently duplicating rows."""
    for attempt in range(int(retries)):
        yielded = 0
        try:
            with urllib.request.urlopen(url, timeout=timeout) as response:
                if url.lower().endswith(".gz"):
                    with gzip.GzipFile(fileobj=response) as compressed:
                        for line_number, raw_line in enumerate(compressed, start=1):
                            if not raw_line.strip():
                                continue
                            try:
                                record = json.loads(raw_line.decode("utf-8"))
                            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                                raise RuntimeError(
                                    f"Invalid remote C4 record at {url}:{line_number}"
                                ) from exc
                            text = _text_from_c4_record(record)
                            if text:
                                yielded += 1
                                yield text
                else:
                    for line_number, raw_line in enumerate(response, start=1):
                        if not raw_line.strip():
                            continue
                        try:
                            record = json.loads(raw_line.decode("utf-8"))
                        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                            raise RuntimeError(
                                f"Invalid remote C4 record at {url}:{line_number}"
                            ) from exc
                        text = _text_from_c4_record(record)
                        if text:
                            yielded += 1
                            yield text
            return
        except Exception:
            # Retrying after yielding records would duplicate the prefix and
            # change the deterministic Park selection order.
            if yielded > 0 or attempt + 1 >= int(retries):
                raise
            time.sleep(min(2**attempt, 30))


def resolve_c4_address(
    address: str,
    *,
    dataset_config: str,
    split: str,
    num_shards: int,
    start_shard: int,
    shard_cache_dir: str | None,
    retries: int,
    timeout: int,
) -> tuple[Iterable[str], str]:
    """Resolve one user-facing C4 address into a deterministic text stream."""
    source = str(address).strip()
    if not source:
        raise ValueError("C4 address cannot be empty.")

    local_path = Path(source).expanduser()
    if local_path.exists():
        resolved = local_path.resolve()
        if resolved.is_dir():
            files = discover_c4_local_files(resolved)
            description = (
                f"local_c4_directory:{resolved}"
                f";files={len(files)};order=lexicographic"
            )
        else:
            description = f"local_c4_file:{resolved}"
        return iter_c4_local_source(resolved), description

    if source in {"allenai/c4", "hf://datasets/allenai/c4"}:
        source = "https://huggingface.co/datasets/allenai/c4/resolve/main"

    if source.startswith(("http://", "https://")):
        lowered = source.lower().split("?", 1)[0]
        if lowered.endswith((".json.gz", ".jsonl.gz", ".ndjson.gz", ".jsonl", ".ndjson")):
            return (
                iter_c4_remote_file(source, retries=retries, timeout=timeout),
                f"remote_c4_file:{source}",
            )

        base = source.rstrip("/")
        if "/datasets/allenai/c4" in base and "/resolve/" not in base:
            base += "/resolve/main"
        config_suffix = f"/{dataset_config}"
        if base.endswith(config_suffix):
            base = base[: -len(config_suffix)]
        return (
            iter_c4_direct_shards(
                mirror_base_url=base,
                dataset_config=dataset_config,
                split=split,
                num_shards=num_shards,
                start_shard=start_shard,
                shard_cache_dir=shard_cache_dir,
                retries=retries,
                timeout=timeout,
            ),
            f"direct_c4:{base}/{dataset_config}/{split}",
        )

    raise FileNotFoundError(
        f"C4 address is neither an existing local path nor an HTTP(S) URL: {address}"
    )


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
        raise ValueError("Direct C4 loader supports split=validation or split=train.")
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
                    if line.strip():
                        obj = json.loads(line)
                        if "text" in obj:
                            yield str(obj["text"])
        else:
            for attempt in range(int(retries)):
                try:
                    with urllib.request.urlopen(url, timeout=timeout) as response:
                        with gzip.GzipFile(fileobj=response) as gz:
                            for raw_line in gz:
                                if raw_line.strip():
                                    obj = json.loads(raw_line.decode("utf-8"))
                                    if "text" in obj:
                                        yield str(obj["text"])
                    break
                except Exception:
                    if attempt + 1 >= int(retries):
                        raise
                    time.sleep(min(2**attempt, 30))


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
    add_special_tokens: bool,
    min_position: int,
) -> dict:
    base_ids, target_ids = _concept_token_sets(groups)
    required_base = int(n_train_per_class) + int(n_test_contexts)
    required_target = int(n_train_per_class) + int(n_test_contexts)
    base_contexts: list[dict] = []
    target_contexts: list[dict] = []
    scanned = 0
    for text in text_source:
        scanned += 1
        input_ids = tokenizer.encode(
            str(text),
            max_length=max_tokens,
            truncation=True,
            add_special_tokens=bool(add_special_tokens),
        )
        if len(input_ids) < max(20, int(min_position) + 1):
            if scanned >= max_scan_sequences:
                break
            continue
        input_tensor = torch.tensor([input_ids], device=device, dtype=torch.long)
        outputs = model(input_ids=input_tensor, output_hidden_states=False, use_cache=False)
        logits = outputs.logits[0]
        for pos in range(int(min_position), len(input_ids)):
            probs = torch.softmax(logits[pos].float(), dim=0)
            top3_probs, top3_ids = torch.topk(probs, 3)
            if float(top3_probs.sum().detach().cpu().item()) < float(top3_prob_threshold):
                continue
            top3_list = [int(x) for x in top3_ids.detach().cpu().tolist()]
            top3_set = set(top3_list)
            row = {
                "concept": concept_name,
                "context_type": "park_c4_llm_final",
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

    complete = len(base_contexts) >= required_base and len(target_contexts) >= required_target
    data = {
        "train_base": base_contexts[:n_train_per_class],
        "train_target": target_contexts[:n_train_per_class],
        "test_base": base_contexts[n_train_per_class : n_train_per_class + n_test_contexts],
        "test_target": target_contexts[n_train_per_class : n_train_per_class + n_test_contexts],
        "metadata": {
            "scanned_sequences": int(scanned),
            "n_train_base": min(len(base_contexts), n_train_per_class),
            "n_train_target": min(len(target_contexts), n_train_per_class),
            "n_test_base": max(0, min(len(base_contexts) - n_train_per_class, n_test_contexts)),
            "n_test_target": max(0, min(len(target_contexts) - n_train_per_class, n_test_contexts)),
            "requested_train_per_class": int(n_train_per_class),
            "requested_test_base": int(n_test_contexts),
            "requested_test_target": int(n_test_contexts),
            "selection_complete": bool(complete),
            "selection_rule": "Park top-3 subset of base/target token sets with cumulative probability threshold.",
            "add_special_tokens": bool(add_special_tokens),
            "min_position": int(min_position),
        },
    }
    if not complete:
        raise RuntimeError(
            f"{concept_name}: context selection incomplete after {scanned} sequences "
            f"(base {len(base_contexts)}/{required_base}, target {len(target_contexts)}/{required_target})."
        )
    return data
