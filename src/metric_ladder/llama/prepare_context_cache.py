from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from config import (
    DEFAULT_CONCEPTS,
    DEFAULT_CONTEXT_CACHE_DIR,
    DEFAULT_PARK_DATA_DIR,
    infer_model_key,
    model_dtype,
    parse_csv,
)
from data import (
    iter_c4_direct_shards,
    load_context_cache,
    load_park_mapping,
    mapping_to_token_pairs,
    read_texts_file,
    resolve_c4_address,
    save_json,
    select_contexts_park,
)
from forward import load_model_and_tokenizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate or rebuild Llama Park context caches without running the steering experiment."
    )
    parser.add_argument("--model-name", "--model", dest="model_name", required=True)
    parser.add_argument("--model-key", default="llama", choices=["auto", "llama"])
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--device-map", default="auto")
    parser.add_argument(
        "--dtype",
        default="float16",
        choices=["float16", "fp16", "bfloat16", "bf16", "float32", "fp32"],
    )
    parser.add_argument("--attn-implementation", default="eager")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--concepts", default=",".join(DEFAULT_CONCEPTS))
    parser.add_argument("--n-train-per-class", type=int, default=200)
    parser.add_argument("--n-test-contexts", type=int, default=50)
    parser.add_argument("--context-cache-dir", default=str(DEFAULT_CONTEXT_CACHE_DIR))
    parser.add_argument("--park-data-dir", default=str(DEFAULT_PARK_DATA_DIR))
    parser.add_argument("--download-park-data", action="store_true")
    parser.add_argument(
        "--c4-address",
        default=None,
        help="Unified C4 source: local shard directory/file, exact shard URL, or HF resolve base URL.",
    )
    parser.add_argument("--contexts-text-file", default=None)
    parser.add_argument(
        "--c4-direct-base-url",
        default="https://huggingface.co/datasets/allenai/c4/resolve/main",
    )
    parser.add_argument("--c4-dataset-config", default="en")
    parser.add_argument("--c4-split", default="validation", choices=["validation", "train"])
    parser.add_argument("--c4-num-shards", type=int, default=8)
    parser.add_argument("--c4-start-shard", type=int, default=0)
    parser.add_argument("--c4-shard-cache-dir", default=None)
    parser.add_argument("--c4-retries", type=int, default=5)
    parser.add_argument("--c4-timeout", type=int, default=300)
    parser.add_argument("--max-scan-sequences", type=int, default=300000)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--top3-prob-threshold", type=float, default=0.7)
    parser.add_argument(
        "--add-special-tokens",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--min-position", type=int, default=1)
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Report missing/incomplete caches and exit nonzero instead of rebuilding.",
    )
    return parser.parse_args()


def resolve_path(text: str) -> Path:
    return Path(text).expanduser().resolve()


def validate_one(
    cache_dir: Path,
    model_key: str,
    concept: str,
    *,
    n_train_per_class: int,
    n_test_contexts: int,
) -> dict:
    contexts, metadata = load_context_cache(
        cache_dir,
        model_key,
        concept,
        n_train_per_class=n_train_per_class,
        n_test_contexts=n_test_contexts,
    )
    return {
        "status": "complete",
        "path": metadata["cache_path"],
        "train_base": len(contexts["train_base"]),
        "train_target": len(contexts["train_target"]),
        "test_base": len(contexts["test_base"]),
        "test_target": len(contexts["test_target"]),
        "metadata": metadata,
    }


def make_text_source(args: argparse.Namespace):
    if args.c4_address:
        return resolve_c4_address(
            args.c4_address,
            dataset_config=args.c4_dataset_config,
            split=args.c4_split,
            num_shards=args.c4_num_shards,
            start_shard=args.c4_start_shard,
            shard_cache_dir=args.c4_shard_cache_dir,
            retries=args.c4_retries,
            timeout=args.c4_timeout,
        )
    if args.contexts_text_file:
        return read_texts_file(resolve_path(args.contexts_text_file)), str(
            resolve_path(args.contexts_text_file)
        )
    source = iter_c4_direct_shards(
        mirror_base_url=args.c4_direct_base_url,
        dataset_config=args.c4_dataset_config,
        split=args.c4_split,
        num_shards=args.c4_num_shards,
        start_shard=args.c4_start_shard,
        shard_cache_dir=args.c4_shard_cache_dir,
        retries=args.c4_retries,
        timeout=args.c4_timeout,
    )
    description = (
        f"direct_c4:{args.c4_direct_base_url.rstrip('/')}/"
        f"{args.c4_dataset_config}/{args.c4_split}"
    )
    return source, description


def main() -> None:
    args = parse_args()
    concepts = parse_csv(args.concepts)
    unknown = sorted(set(concepts) - set(DEFAULT_CONCEPTS))
    if unknown:
        raise ValueError(f"Unknown concepts: {unknown}")
    if args.n_train_per_class < 1 or args.n_test_contexts < 1:
        raise ValueError("Training and test context counts must both be positive.")

    model_key = infer_model_key(args.model_name, args.model_key)
    cache_dir = resolve_path(args.context_cache_dir)
    park_data_dir = resolve_path(args.park_data_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    report: dict = {
        "model_name": args.model_name,
        "model_key": model_key,
        "context_cache_dir": str(cache_dir),
        "requested_train_per_class": int(args.n_train_per_class),
        "requested_test_contexts": int(args.n_test_contexts),
        "concepts": {},
    }
    needs_build: list[str] = []
    for concept in concepts:
        try:
            report["concepts"][concept] = validate_one(
                cache_dir,
                model_key,
                concept,
                n_train_per_class=args.n_train_per_class,
                n_test_contexts=args.n_test_contexts,
            )
            print(f"{concept}: cache complete ({report['concepts'][concept]['path']})")
        except Exception as exc:
            report["concepts"][concept] = {
                "status": "missing_or_incomplete",
                "error": f"{type(exc).__name__}: {exc}",
            }
            needs_build.append(concept)
            print(f"{concept}: cache missing or incomplete: {exc}")

    if not needs_build:
        report["status"] = "complete"
        save_json(report, cache_dir / "llama_context_cache_report.json")
        print(f"All requested caches are complete in {cache_dir}")
        return

    if args.validate_only:
        report["status"] = "incomplete"
        save_json(report, cache_dir / "llama_context_cache_report.json")
        raise SystemExit(
            f"Missing/incomplete caches: {','.join(needs_build)}. "
            "Run again without --validate-only to rebuild them."
        )

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false.")
    print(
        f"Loading {args.model_name} once to rebuild: {','.join(needs_build)} "
        f"(dtype={args.dtype}, attention={args.attn_implementation})"
    )
    model, tokenizer = load_model_and_tokenizer(
        args.model_name,
        dtype=model_dtype(args.dtype),
        cache_dir=args.cache_dir,
        device_map=args.device_map,
        device=device,
        attn_implementation=args.attn_implementation,
        local_files_only=args.local_files_only,
    )

    for concept in needs_build:
        mapping, mapping_meta = load_park_mapping(
            concept,
            park_data_dir,
            download=args.download_park_data,
        )
        valid_pairs, invalid_pairs, groups = mapping_to_token_pairs(
            tokenizer,
            concept,
            mapping,
        )
        if not groups:
            raise RuntimeError(f"{concept}: no valid token groups after tokenizer filtering.")
        text_source, source_description = make_text_source(args)
        print(
            f"{concept}: selecting {args.n_train_per_class}+{args.n_train_per_class} "
            f"train and {args.n_test_contexts}+{args.n_test_contexts} test contexts"
        )
        rebuilt = select_contexts_park(
            model,
            tokenizer,
            concept,
            groups,
            device=device,
            text_source=text_source,
            max_scan_sequences=args.max_scan_sequences,
            max_tokens=args.max_tokens,
            n_train_per_class=args.n_train_per_class,
            n_test_contexts=args.n_test_contexts,
            top3_prob_threshold=args.top3_prob_threshold,
            add_special_tokens=args.add_special_tokens,
            min_position=args.min_position,
        )
        rebuilt["metadata"].update(
            {
                "context_source": source_description,
                "model_name": args.model_name,
                "model_key": model_key,
                "mapping": mapping_meta,
                "valid_pairs": len(valid_pairs),
                "invalid_pairs": len(invalid_pairs),
                "groups": len(groups),
            }
        )
        output_path = cache_dir / f"{model_key}_{concept}_contexts.json"
        save_json(rebuilt, output_path)
        report["concepts"][concept] = validate_one(
            cache_dir,
            model_key,
            concept,
            n_train_per_class=args.n_train_per_class,
            n_test_contexts=args.n_test_contexts,
        )
        report["concepts"][concept]["status"] = "rebuilt"
        print(f"{concept}: wrote and validated {output_path}")

    report["status"] = "complete"
    save_json(report, cache_dir / "llama_context_cache_report.json")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
