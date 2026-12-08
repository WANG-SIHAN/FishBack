#!/usr/bin/env python3
"""Tokenize packaged 8B evaluation texts without rerunning C4 screening."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from transformers import AutoTokenizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-name", required=True, help="Local path or Hugging Face model identifier.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--add-special-tokens", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    payload = json.loads(args.input.read_text(encoding="utf-8"))
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)
    hydrated = []
    for row in payload["test_base"]:
        input_ids = tokenizer.encode(
            row["text"],
            max_length=args.max_tokens,
            truncation=True,
            add_special_tokens=args.add_special_tokens,
        )
        expected = int(row["seq_len"])
        if len(input_ids) != expected:
            raise RuntimeError(
                f"C{row['context_id']}: tokenizer produced {len(input_ids)} tokens; "
                f"the recorded experiment used {expected}. Check model revision and tokenizer settings."
            )
        if not 0 <= int(row["position"]) < len(input_ids):
            raise RuntimeError(f"C{row['context_id']}: invalid recorded position")
        hydrated.append({**row, "input_ids": [int(value) for value in input_ids]})
    payload["test_base"] = hydrated
    payload["metadata"]["input_ids_omitted"] = False
    payload["metadata"]["hydrated_model"] = args.model_name
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {len(hydrated)} hydrated evaluation contexts to {args.output}")


if __name__ == "__main__":
    main()
