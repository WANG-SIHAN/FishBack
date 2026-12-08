#!/usr/bin/env python3
"""GPT-2 complete-four analysis on all-method common support.

Uses only the Python standard library. The input CSV is read-only; its
already-folded per-case ratios and existing oracle rows are used directly.
"""

from __future__ import annotations

import argparse
import csv
import math
import json
from pathlib import Path
from statistics import median


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PACKAGE_ROOT / "runs/statistics/complete4_case_samples.csv"
DEFAULT_OUTPUT = PACKAGE_ROOT / "runs/common_support"

CONCEPTS = ("verb_third", "verb_ing", "verb_past")
LAYERS = (3, 6, 9, 11)
TARGETS = {0.3, 0.5, 0.7, 0.9}
RATIO = "geometric_mean_ratio_baseline_over_fishback"
# Input ID, requested output name, original pairwise n, six-decimal median.
METHODS = (
    ("euclidean", "Euclidean", 366, "1.298050"),
    ("caa", "CAA", 332, "1.422504"),
    ("actadd", "ActAdd", 198, "6.521462"),
    ("iti", "ITI", 337, "2.010192"),
    ("reft_r1", "ReFT", 329, "2.665146"),
    ("rep_surgery", "RepSurgery", 327, "1.970495"),
    ("best_per_case", "Best-per-case", 359, "1.252958"),
)
FIELDS = ("baseline", "n_pairwise", "median_pairwise", "n_common", "median_common")
REQUIRED = {"model", "concept", "layer", "context_id", "baseline", "n_targets", "targets", RATIO}


def read_and_validate(path: Path, check_paper: bool = False) -> dict[str, dict[tuple, float]]:
    values = {method: {} for method, *_ in METHODS}
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = REQUIRED - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"Missing columns in {path}: {sorted(missing)}")
        for line_number, row in enumerate(reader, start=2):
            if row["model"] != "gpt2-small":
                continue
            try:
                concept, layer = row["concept"], int(row["layer"])
                method, context_id = row["baseline"], int(row["context_id"])
                if concept not in CONCEPTS or layer not in LAYERS or method not in values:
                    raise ValueError("unexpected GPT-2 concept, layer, or baseline")
                target_values = [float(value) for value in row["targets"].split(";")]
                if int(row["n_targets"]) != 4 or len(target_values) != 4 or set(target_values) != TARGETS:
                    raise ValueError("record does not contain exactly targets 0.3/0.5/0.7/0.9")
                ratio = float(row[RATIO])
                if not math.isfinite(ratio) or ratio <= 0:
                    raise ValueError("folded ratio must be positive and finite")
                key = (row["model"], concept, layer, context_id)
                if key in values[method]:
                    raise ValueError(f"duplicate (case key, baseline): {key}, {method}")
                values[method][key] = ratio
            except (TypeError, ValueError, KeyError, AttributeError) as exc:
                raise ValueError(f"Invalid input {path}, CSV line {line_number}: {exc}") from exc

    if not any(values.values()):
        raise ValueError(f"No GPT-2 complete-four records in {path}")
    if not check_paper:
        return values
    # Optional comparison against the originally reported pairwise table.
    mismatches = []
    for method, label, expected_n, expected_median in METHODS:
        ratios = list(values[method].values())
        actual_median = median(ratios) if ratios else None
        if len(ratios) != expected_n or actual_median is None or f"{actual_median:.6f}" != expected_median:
            mismatches.append(
                f"{label}: expected n={expected_n}, median={expected_median}; "
                f"observed n={len(ratios)}, median={actual_median}"
            )
    if mismatches:
        raise ValueError(f"Original pairwise table did not reproduce from {path}:\n" + "\n".join(mismatches))
    return values


def summarize(values):
    real_methods = [method for method, *_ in METHODS[:-1]]
    common = set.intersection(*(set(values[method]) for method in real_methods))
    rows = []
    for method, label, *_ in METHODS:
        missing = common - values[method].keys()
        # A missing oracle never changes S or triggers a subset median.
        common_median = median([values[method][key] for key in sorted(common)]) if common and not missing else None
        rows.append({"baseline": label, "n_pairwise": len(values[method]),
                     "median_pairwise": median(list(values[method].values())) if values[method] else None,
                     "n_common": len(common), "median_common": common_median})
    return rows, common, common - values["best_per_case"].keys()


def fmt(value):
    return "NA" if value is None else f"{value:.3f}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT,
                        help="Complete-four case CSV written by analyze_stats.py.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--check-paper", action="store_true",
                        help="Also compare pairwise sample counts and medians to the original paper run.")
    args = parser.parse_args()
    try:
        if not args.input.is_file():
            raise ValueError(f"Missing input: {args.input}. Run analyze_stats.py on your experiment JSONL first, or pass --input.")
        values = read_and_validate(args.input, check_paper=args.check_paper)
        rows, common, missing_oracle = summarize(values)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"ERROR: {exc}\n")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "common_support_summary.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    payload = {
        "case_unit": "model, concept, layer, context_id",
        "targets": sorted(TARGETS),
        "n_common": len(common),
        "missing_oracle_cases": len(missing_oracle),
        "median_comparator_to_fishback_ratios": {row["baseline"]: row["median_common"] for row in rows},
    }
    (args.output_dir / "common_support_summary.json").write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"GPT-2 common support: {len(common)} cases; {len(missing_oracle)} missing oracle records.")
    for row in rows:
        print(f"{row['baseline']:15} n={row['n_common']:3d}  median ratio={fmt(row['median_common'])}")
    print(f"Results: {args.output_dir}")


if __name__ == "__main__":
    main()
