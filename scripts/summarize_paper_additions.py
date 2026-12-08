#!/usr/bin/env python3
"""Summarize camera-ready diagnostics from regenerated experiment outputs (CPU only)."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import median

from analyze_common_support import read_and_validate, summarize


ROOT = Path(__file__).resolve().parents[1]
SECTIONS = ("common_support", "qwen_fidelity", "qwen_timing", "qwen_reachability", "deep_euclidean")
EXPECTED_RATIOS = {"Euclidean": "1.43", "CAA": "1.52", "ActAdd": "7.37", "ITI": "2.18",
                   "ReFT": "3.22", "RepSurgery": "2.23", "Best-per-case": "1.32"}


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def finite(value):
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def common_support(path):
    rows, cases, missing = summarize(read_and_validate(path))
    if missing:
        raise ValueError("The common cohort contains missing oracle records")
    return {"n_common": len(cases), "median_ratios": {row["baseline"]: row["median_common"] for row in rows}}


def fidelity(directory):
    rows = read_csv(directory / "comparison_results.csv")
    planned = {int(row["context_id"]) for row in rows}
    output = {"planned_contexts": len(planned)}
    for name, checkpoint, pair_id, metric in [
        ("initial_inverse_direction_cosine", "base", "base_actual_vs_full", "cos_r"),
        ("current_metric_local_quadratic_cost_ratio", "mid", "actual_vs_current_full", "local_total_cost_ratio_d"),
    ]:
        selected = [row for row in rows if row["checkpoint"] == checkpoint and row["pair_id"] == pair_id]
        identities = [int(row["context_id"]) for row in selected]
        if len(identities) != len(set(identities)):
            raise ValueError(f"Duplicate context in fidelity comparison {pair_id}")
        values = [finite(row[metric]) for row in selected if row["status"] == "success"]
        if not values or any(value is None for value in values):
            raise ValueError(f"Missing or nonfinite fidelity metric: {metric}")
        output[name] = {"n": len(values), "median": median(values)}
    return output


def timing(directory):
    rows = read_csv(directory / "timing_cases.csv")
    by_case = {}
    for row in rows:
        context = int(row["context_id"])
        method = row["method"]
        if method not in {"FishBack", "CAA"}:
            raise ValueError(f"Unexpected timing method: {method}")
        methods = by_case.setdefault(context, {})
        if method in methods:
            raise ValueError(f"Duplicate timing observation: {context}, {method}")
        methods[method] = row

    def complete(row):
        error = finite(row["max_abs_target_error"])
        return row["status"] == "complete" and int(row["n_targets_reached"]) == 4 and error is not None and error <= 1e-3

    paired = [context for context, methods in by_case.items()
              if set(methods) == {"FishBack", "CAA"} and all(complete(row) for row in methods.values())]
    values = [finite(by_case[context]["FishBack"]["total_s"]) for context in paired]
    if not values or any(value is None or value <= 0 for value in values):
        raise ValueError("No finite, positive FishBack timing on jointly complete cases")
    return {"attempted_contexts": len(by_case), "paired_contexts": len(paired),
            "median_fishback_seconds": median(values),
            "timed_stages": ["metric setup", "calibration", "trajectory", "four-target localization"]}


def reachability(appendix):
    context_rows = read_csv(appendix / "appendix_context_protocol_audit.csv")
    contexts = [row for row in context_rows if row["model"] == "Qwen3-8B" and int(row["layer"]) in {6, 18}]
    if len(contexts) != 6:
        raise ValueError("Expected six Qwen model-concept-layer context rows")
    attempted = sum(int(row["case_records"]) for row in contexts)
    reach_rows = read_csv(appendix / "appendix_reachability.csv")
    selected = {method: [row for row in reach_rows if row["model"] == "qwen3-8b"
                         and int(row["layer"]) in {6, 18} and row["method"] == method]
                for method in ("ours", "euclidean")}
    if any(len(rows) != 2 for rows in selected.values()):
        raise ValueError("Expected two pooled layer rows per Qwen method")
    denominators = {method: sum(int(row["targets_attempted"]) for row in rows)
                    for method, rows in selected.items()}
    target_cells = denominators["ours"]
    if denominators["euclidean"] != target_cells or target_cells % 4:
        raise ValueError("Inconsistent Qwen reachability denominators")
    completed = target_cells // 4
    output = {"attempted_cases": attempted, "completed_cases": completed,
              "incomplete_cases": attempted - completed, "target_cells": target_cells,
              "fishback_targets_reached": sum(int(row["targets_reached"]) for row in selected["ours"]),
              "euclidean_targets_reached": sum(int(row["targets_reached"]) for row in selected["euclidean"])}
    failure_path = appendix / "qwen_incomplete_cases.csv"
    if failure_path.is_file():
        failures = read_csv(failure_path)
        identities = [(row["concept"], int(row["layer"]), int(row["context_id"])) for row in failures]
        if len(failures) != output["incomplete_cases"] or len(set(identities)) != len(identities):
            raise ValueError("Qwen incomplete-case records do not match the aggregate count")
        reasons = {}
        for row in failures:
            message = (row.get("error") or row.get("failure_reason") or "").lower()
            if "cannot build fisher direction from zero/non-finite q" in message:
                label = "invalid_fisher_gradient"
            elif any(text in message for text in ("cannot normalize zero/non-finite vector",
                                                   "cannot normalize zero or non-finite vector")):
                label = "invalid_normalized_vector"
            else:
                raise ValueError("Unexpected reason in the released Qwen incomplete-case table")
            reasons[label] = reasons.get(label, 0) + 1
        output["failure_reasons"] = reasons
    return output


def deep_euclidean(appendix):
    rows = read_csv(appendix / "appendix_stats_percell.csv")
    output = {}
    for model, layer in [("llama-3-8b", 24), ("qwen3-8b", 27)]:
        selected = [row for row in rows if row["model"] == model and int(row["layer"]) == layer
                    and row["baseline"] == "euclidean" and row["aggregation"] == "folded"]
        if len(selected) != 3 or len({row["concept"] for row in selected}) != 3:
            raise ValueError(f"Expected three concept-level Euclidean comparisons for {model} L{layer}")
        comparisons = []
        for row in selected:
            q = finite(row["bh_adjusted_p"])
            significant = row["bh_significant"].lower() == "true"
            underpowered = row["underpowered"].lower() == "true"
            if q is None or significant != (q < 0.05 and not underpowered):
                raise ValueError("Invalid or inconsistent significance record")
            comparisons.append({"concept": row["concept"], "n": int(row["n"]),
                                "median_ratio": float(row["median_ratio"]),
                                "bh_adjusted_p": q, "significant": significant})
        output[f"{model}_L{layer}"] = {"tested_concepts": len(selected),
                                      "significant_concepts": sum(row["significant"] for row in comparisons),
                                      "comparisons": comparisons}
    return output


def check_paper(results):
    failures = []

    def expect(name, actual, expected):
        if actual != expected:
            failures.append(f"{name}: expected {expected}, found {actual}")

    if "common_support" in results:
        common = results["common_support"]
        expect("common support n", common["n_common"], 186)
        for method, value in EXPECTED_RATIOS.items():
            expect(f"common {method}", f"{common['median_ratios'][method]:.2f}", value)
    if "qwen_fidelity" in results:
        values = results["qwen_fidelity"]
        expect("fidelity planned contexts", values["planned_contexts"], 20)
        for name, n, decimals, expected in [
            ("initial_inverse_direction_cosine", 19, 3, "0.989"),
            ("current_metric_local_quadratic_cost_ratio", 17, 2, "1.41"),
        ]:
            expect(f"{name} n", values[name]["n"], n)
            expect(name, f"{values[name]['median']:.{decimals}f}", expected)
    if "qwen_timing" in results:
        value = results["qwen_timing"]
        expect("timing attempted contexts", value["attempted_contexts"], 5)
        expect("timing jointly complete contexts", value["paired_contexts"], 3)
        expect("timing rounded seconds", round(value["median_fishback_seconds"]), 44)
    if "qwen_reachability" in results:
        expected = dict(attempted_cases=600, completed_cases=583, incomplete_cases=17, target_cells=2332,
                        fishback_targets_reached=1668, euclidean_targets_reached=688)
        for key, value in expected.items():
            expect(f"Qwen {key}", results["qwen_reachability"][key], value)
    if "deep_euclidean" in results:
        for name, count in [("llama-3-8b_L24", 1), ("qwen3-8b_L27", 0)]:
            expect(f"{name} significant concepts", results["deep_euclidean"][name]["significant_concepts"], count)
    return failures


def compact_rows(results):
    rows = []

    def add(section, metric, value, n="", unit=""):
        rows.append(dict(section=section, metric=metric, value=value, n=n, unit=unit))

    for name, data in results.items():
        if name == "common_support":
            for method, value in data["median_ratios"].items():
                add(name, method, value, data["n_common"], "comparator/FishBack KL ratio")
        elif name == "qwen_fidelity":
            for metric, value in data.items():
                if isinstance(value, dict):
                    add(name, metric, value["median"], value["n"], "median")
        elif name == "qwen_timing":
            add(name, "FishBack per-case time", data["median_fishback_seconds"], data["paired_contexts"], "seconds")
        elif name == "qwen_reachability":
            for metric, value in data.items():
                if isinstance(value, dict):
                    for reason, count in value.items():
                        add(name, reason, count, unit="cases")
                else:
                    add(name, metric, value, unit="count")
        elif name == "deep_euclidean":
            for model_layer, value in data.items():
                add(name, model_layer, value["significant_concepts"], value["tested_concepts"], "significant/tested concepts")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=ROOT / "runs",
                        help="Root containing regenerated experiment outputs.")
    parser.add_argument("--common-support-input", type=Path,
                        default=ROOT / "runs/statistics/complete4_case_samples.csv",
                        help="Complete-four CSV exported by analyze_stats.py.")
    parser.add_argument("--appendix-dir", type=Path,
                        help="Optional directory of aggregate appendix tables for reachability/depth sections.")
    parser.add_argument("--fidelity-dir", type=Path, help="Override the Qwen fidelity result directory.")
    parser.add_argument("--timing-dir", type=Path, help="Override the Qwen timing result directory.")
    parser.add_argument("--sections", nargs="+", choices=SECTIONS,
                        default=["common_support", "qwen_fidelity", "qwen_timing"])
    parser.add_argument("--output-dir", type=Path, default=ROOT / "runs/paper_additions")
    parser.add_argument("--check-paper", action="store_true", help="Check the selected results against the reported values.")
    args = parser.parse_args()
    appendix = args.appendix_dir or args.results_root / "appendix"
    loaders = {
        "common_support": lambda: common_support(args.common_support_input),
        "qwen_fidelity": lambda: fidelity(args.fidelity_dir or args.results_root / "qwen_fidelity"),
        "qwen_timing": lambda: timing(args.timing_dir or args.results_root / "qwen_timing"),
        "qwen_reachability": lambda: reachability(appendix),
        "deep_euclidean": lambda: deep_euclidean(appendix),
    }
    try:
        results = {name: loaders[name]() for name in args.sections}
        failures = check_paper(results) if args.check_paper else []
        args.output_dir.mkdir(parents=True, exist_ok=True)
        payload = {"results": results}
        if args.check_paper:
            payload["paper_check"] = {"passed": not failures, "differences": failures}
        (args.output_dir / "paper_additions_summary.json").write_text(
            json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        rows = compact_rows(results)
        with (args.output_dir / "paper_additions_summary.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=("section", "metric", "value", "n", "unit"))
            writer.writeheader()
            writer.writerows(rows)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"ERROR: {exc}\nRun the corresponding experiment and analysis first, or pass explicit input directories.\n")
    for row in rows:
        value = f"{row['value']:.6g}" if isinstance(row["value"], float) else row["value"]
        n = f" (n={row['n']})" if row["n"] != "" else ""
        print(f"{row['section']:19} {row['metric']:43} {value}{n}")
    if args.check_paper:
        print("Paper check: " + ("PASS" if not failures else "FAIL"))
        for message in failures:
            print("  " + message)
    print(f"Results: {args.output_dir}")
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
