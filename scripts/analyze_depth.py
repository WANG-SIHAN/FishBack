#!/usr/bin/env python3
"""Recompute Appendix-J depth correlations with realized FishBack gain."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr


TARGETS = (0.3, 0.5, 0.7, 0.9)
FIELDS = ("effective_rank_over_d", "condition_number", "Jq_Hz_alignment", "q_in_G_top_projection", "concept_over_random")


def hit(record: dict, method: str, target: float) -> dict | None:
    value = (((record.get("target_hits") or {}).get(method) or {}).get(f"{target:g}"))
    return value if isinstance(value, dict) else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", action="append", required=True, metavar="MODEL=JSONL")
    parser.add_argument("--output", type=Path, default=Path("depth_correlations.csv"))
    args = parser.parse_args()
    cases: dict[tuple, list[tuple[dict, float]]] = defaultdict(list)
    for raw in args.cases:
        model, path_text = raw.split("=", 1)
        with Path(path_text).open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                record = json.loads(line)
                ours_name = "fisher_iter" if "fisher_iter" in (record.get("target_hits") or {}) else "ours"
                logs = []
                for target in TARGETS:
                    ours = hit(record, ours_name, target)
                    euclidean = hit(record, "euclidean", target)
                    if not ours or not euclidean:
                        continue
                    a = float(ours.get("kl_offtarget", math.nan))
                    b = float(euclidean.get("kl_offtarget", math.nan))
                    if math.isfinite(a) and math.isfinite(b) and a > 0 and b > 0:
                        logs.append(math.log(b / a))
                if logs:
                    cases[(model, int(record["layer"]))].append((record, float(np.mean(logs))))
    output = []
    for (model, layer), values in sorted(cases.items()):
        for field in FIELDS:
            pairs = []
            for record, gain in values:
                source = (
                    (record.get("spectral") or {})
                    if field in {"effective_rank_over_d", "condition_number"}
                    else (record.get("alignment") or {})
                )
                value = source.get(field)
                try:
                    value = float(value)
                except (TypeError, ValueError):
                    continue
                if math.isfinite(value):
                    pairs.append((value, gain))
            if len(pairs) >= 3:
                rho, p_value = spearmanr([x for x, _ in pairs], [y for _, y in pairs])
                rho, p_value = float(rho), float(p_value)
            else:
                rho, p_value = None, None
            output.append(
                {
                    "model": model,
                    "layer": layer,
                    "mechanism_field": field,
                    "n": len(pairs),
                    "spearman_rho": rho,
                    "p_value": p_value,
                    "gain_definition": "mean targetwise log(KL_euclidean/KL_FishBack)",
                }
            )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(output[0]))
        writer.writeheader()
        writer.writerows(output)
    print(f"Wrote {len(output)} depth-correlation rows to {args.output}")


if __name__ == "__main__":
    main()
