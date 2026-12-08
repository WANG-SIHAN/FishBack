#!/usr/bin/env python3
"""Recompute Appendix-H target reachability from raw case JSONL files."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


TARGETS = (0.3, 0.5, 0.7, 0.9)
METHODS = ("fisher_iter", "ours", "euclidean", "caa", "actadd", "iti", "reft_r1", "rep_surgery")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", action="append", required=True, metavar="MODEL=JSONL")
    parser.add_argument("--output", type=Path, default=Path("reachability.csv"))
    args = parser.parse_args()
    counts: dict[tuple, list[int]] = defaultdict(lambda: [0, 0])
    for raw in args.cases:
        model, path_text = raw.split("=", 1)
        with Path(path_text).open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                record = json.loads(line)
                sanity = record.get("sanity") or {}
                if sanity and not sanity.get("passed", False):
                    continue
                concept = str(record.get("concept"))
                layer = int(record.get("layer"))
                hits = record.get("target_hits") or {}
                available = set(hits)
                if "ours" in available:
                    available.add("fisher_iter")
                for target in TARGETS:
                    key_target = f"{target:g}"
                    for method in METHODS:
                        canonical = "ours" if method == "fisher_iter" and "ours" in hits else method
                        if canonical not in hits:
                            continue
                        key = (model, concept, layer, target, method)
                        counts[key][1] += 1
                        value = (hits.get(canonical) or {}).get(key_target)
                        counts[key][0] += int(isinstance(value, dict) or (isinstance(value, list) and len(value) > 0))
    rows = [
        {
            "model": key[0],
            "concept": key[1],
            "layer": key[2],
            "target_pw": key[3],
            "method": key[4],
            "reached": value[0],
            "valid_cases": value[1],
            "reachability": value[0] / value[1] if value[1] else "",
        }
        for key, value in sorted(counts.items())
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} reachability cells to {args.output}")


if __name__ == "__main__":
    main()
