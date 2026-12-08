#!/usr/bin/env python3
"""Extract incomplete Qwen main-experiment cases without activations or text."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

FIELDS = ("case_key", "model", "concept", "layer", "context_id", "status", "error")


def extract(paths, layers):
    rows = {}
    for path in paths:
        with Path(path).open(encoding="utf-8-sig") as stream:
            for line in stream:
                if not line.strip():
                    continue
                record = json.loads(line)
                if int(record["layer"]) not in layers or record.get("status") == "success":
                    continue
                if "qwen" not in str(record.get("model_key", record.get("model", ""))).lower():
                    continue
                concept, layer, context_id = record["concept"], int(record["layer"]), int(record["context_id"])
                key = f"qwen3-8b:{concept}:L{layer}:C{context_id}"
                row = dict(case_key=key, model="qwen3-8b", concept=concept, layer=layer,
                           context_id=context_id, status=record.get("status", ""), error=record.get("error", ""))
                if key in rows and rows[key] != row:
                    raise ValueError(f"Conflicting records for {key}")
                rows[key] = row
    return sorted(rows.values(), key=lambda row: (row["concept"], row["layer"], row["context_id"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, nargs="+", required=True)
    parser.add_argument("--layers", type=int, nargs="+", default=[6, 18])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = extract(args.cases, set(args.layers))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} incomplete cases to {args.output}")


if __name__ == "__main__":
    main()
