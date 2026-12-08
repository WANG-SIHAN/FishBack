#!/usr/bin/env python3
"""Prepare the compact context files distributed with the artifact.

GPT-2 caches are trimmed from the original selected cache.  For the 8B
models, case records contain a 240-character C4 prefix rather than the full
text; this utility resolves those prefixes against the public C4 validation
shards and emits the exact evaluation documents.  It never downloads or
stores the complete C4 corpus.
"""

from __future__ import annotations

import argparse
import gzip
import json
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Iterable


CONCEPTS = ("verb_third", "verb_ing", "verb_past")
DEFAULT_C4_URL = (
    "https://huggingface.co/datasets/allenai/c4/resolve/main/en/"
    "c4-validation.{shard:05d}-of-00008.json.gz"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--gpt2-cache-dir", type=Path)
    parser.add_argument(
        "--case-source",
        action="append",
        default=[],
        metavar="MODEL:CONCEPT:JSONL",
        help="A Llama/Qwen case JSONL. Repeat once per model and concept.",
    )
    parser.add_argument("--c4-url-template", default=DEFAULT_C4_URL)
    parser.add_argument("--timeout", type=float, default=120.0)
    return parser.parse_args()


def read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise TypeError(f"Expected a JSON object in {path}")
    return value


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def trim_gpt2_caches(source_dir: Path, output_dir: Path) -> None:
    for concept in CONCEPTS:
        source = source_dir / f"{concept}_contexts.json"
        payload = read_json(source)
        trimmed = {
            "train_base": payload.get("train_base", [])[:200],
            "train_target": payload.get("train_target", [])[:200],
            "test_base": payload.get("test_base", [])[:50],
            "test_target": payload.get("test_target", [])[:50],
            "metadata": {
                **(payload.get("metadata") or {}),
                "artifact_note": (
                    "Deterministic prefix used by the final experiment: "
                    "200 train examples per class and 50 test examples."
                ),
            },
        }
        expected = {"train_base": 200, "train_target": 200, "test_base": 50}
        for key, count in expected.items():
            if len(trimmed[key]) != count:
                raise RuntimeError(f"{source}: expected {count} rows in {key}, found {len(trimmed[key])}")
        write_json(output_dir / "gpt2" / source.name, trimmed)


def parse_case_source(raw: str) -> tuple[str, str, Path]:
    try:
        model, concept, path_text = raw.split(":", 2)
    except ValueError as exc:
        raise ValueError(f"Invalid --case-source {raw!r}; expected MODEL:CONCEPT:JSONL") from exc
    if model not in {"llama", "qwen3"}:
        raise ValueError(f"Unsupported model key in --case-source: {model}")
    if concept not in CONCEPTS:
        raise ValueError(f"Unsupported concept in --case-source: {concept}")
    return model, concept, Path(path_text)


def load_eval_identities(path: Path, model: str, concept: str) -> list[dict]:
    by_id: dict[int, dict] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if str(row.get("concept")) != concept:
                continue
            context_id = int(row["context_id"])
            identity = {
                "context_id": context_id,
                "context_type": str(row.get("context_type") or "park_c4_llm_final"),
                "text_prefix": str(row["context_text_preview"]),
                "position": int(row["position"]),
                "seq_len": int(row["seq_len"]),
                "class_label": 0,
            }
            previous = by_id.get(context_id)
            if previous is not None and previous != identity:
                raise RuntimeError(
                    f"{path}:{line_number}: context {context_id} differs across layers"
                )
            by_id[context_id] = identity
    identities = [by_id[key] for key in sorted(by_id)]
    expected = 50 if model == "llama" else 100
    if len(identities) != expected:
        raise RuntimeError(f"{path}: expected {expected} unique evaluation contexts, found {len(identities)}")
    return identities


def iter_c4_shard(url: str, timeout: float) -> Iterable[str]:
    request = urllib.request.Request(url, headers={"User-Agent": "fishback-artifact/1.0"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        with gzip.GzipFile(fileobj=response) as compressed:
            for raw_line in compressed:
                if raw_line.strip():
                    row = json.loads(raw_line.decode("utf-8"))
                    text = row.get("text")
                    if text is not None:
                        yield str(text)


def resolve_c4_texts(
    sources: list[tuple[str, str, Path]],
    url_template: str,
    timeout: float,
) -> dict[tuple[str, str], list[dict]]:
    identities: dict[tuple[str, str], list[dict]] = {}
    prefix_to_keys: dict[str, list[tuple[str, str, int]]] = defaultdict(list)
    for model, concept, path in sources:
        rows = load_eval_identities(path, model, concept)
        identities[(model, concept)] = rows
        for row in rows:
            prefix_to_keys[row["text_prefix"]].append((model, concept, row["context_id"]))

    matches: dict[tuple[str, str, int], set[str]] = defaultdict(set)
    unresolved = set(prefix_to_keys)
    for shard in range(8):
        if not unresolved:
            break
        url = url_template.format(shard=shard)
        print(f"[contexts] scanning {url}")
        for text in iter_c4_shard(url, timeout):
            prefix = text[:240]
            if prefix not in prefix_to_keys:
                continue
            for key in prefix_to_keys[prefix]:
                matches[key].add(text)
            unresolved.discard(prefix)

    if unresolved:
        sample = sorted(unresolved)[:3]
        raise RuntimeError(f"Could not resolve {len(unresolved)} C4 prefixes; examples: {sample!r}")

    resolved: dict[tuple[str, str], list[dict]] = {}
    for group_key, rows in identities.items():
        model, concept = group_key
        output_rows = []
        ambiguous = 0
        for row in rows:
            candidates = matches[(model, concept, row["context_id"])]
            if not candidates:
                raise RuntimeError(f"No C4 match for {model}/{concept}/C{row['context_id']}")
            # Duplicate C4 documents can share a prefix.  Identical texts collapse
            # in the set; a genuinely ambiguous prefix is retained for audit.
            ordered = sorted(candidates, key=lambda value: (len(value), value))
            if len(ordered) > 1:
                ambiguous += 1
            output_rows.append(
                {
                    "concept": concept,
                    "context_id": row["context_id"],
                    "context_type": row["context_type"],
                    "text": ordered[0],
                    "position": row["position"],
                    "seq_len": row["seq_len"],
                    "class_label": 0,
                    "candidate_count": len(ordered),
                }
            )
        resolved[group_key] = output_rows
        print(f"[contexts] {model}/{concept}: {len(output_rows)} resolved, {ambiguous} ambiguous prefixes")
    return resolved


def write_8b_contexts(output_dir: Path, resolved: dict[tuple[str, str], list[dict]]) -> None:
    for (model, concept), rows in resolved.items():
        payload = {
            "train_base": [],
            "train_target": [],
            "test_base": rows,
            "test_target": [],
            "metadata": {
                "model_key": model,
                "concept": concept,
                "n_test_base": len(rows),
                "source": "allenai/c4 validation",
                "selection_rule": (
                    "Stored identities were selected by the model-specific Park criterion: "
                    "top-3 predictions all lie in one concept class and cumulative probability >= 0.7."
                ),
                "input_ids_omitted": True,
                "hydration_command": (
                    "python scripts/hydrate_eval_contexts.py --model-name MODEL "
                    f"--input data/contexts/{model}/{model}_{concept}_contexts.json "
                    "--output OUTPUT.json"
                ),
            },
        }
        write_json(output_dir / model / f"{model}_{concept}_contexts.json", payload)


def main() -> None:
    args = parse_args()
    if args.gpt2_cache_dir is not None:
        trim_gpt2_caches(args.gpt2_cache_dir, args.output_dir)
    sources = [parse_case_source(raw) for raw in args.case_source]
    if sources:
        resolved = resolve_c4_texts(sources, args.c4_url_template, args.timeout)
        write_8b_contexts(args.output_dir, resolved)


if __name__ == "__main__":
    main()
