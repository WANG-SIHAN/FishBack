#!/usr/bin/env python3
"""Recompute paired log-ratio statistics and Appendix-G BH correction."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

import numpy as np
from scipy.stats import skew, skewtest, wilcoxon


TARGETS = (0.3, 0.5, 0.7, 0.9)
FIXED_BASELINES = ("caa", "actadd", "iti", "reft_r1", "rep_surgery")
BASELINES = ("euclidean", *FIXED_BASELINES)
MAIN_LAYERS = {
    "gpt2-small": {3, 6, 9, 11},
    "llama-3-8b": {8, 16},
    "qwen3-8b": {6, 18},
}
KL_FLOOR = 1e-12


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cases",
        action="append",
        required=True,
        metavar="MODEL=JSONL",
        help="Repeat for every raw case file. MODEL is gpt2-small, llama-3-8b, or qwen3-8b.",
    )
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parents[1] / "runs/statistics")
    parser.add_argument("--kl-floor", type=float, default=KL_FLOOR)
    return parser.parse_args()


def parse_source(raw: str) -> tuple[str, Path]:
    if "=" not in raw:
        raise ValueError(f"Expected MODEL=JSONL, got {raw!r}")
    model, path = raw.split("=", 1)
    if model not in {"gpt2-small", "llama-3-8b", "qwen3-8b"}:
        raise ValueError(f"Unknown model label: {model}")
    return model, Path(path)


def read_records(sources: Iterable[tuple[str, Path]]) -> tuple[list[dict], dict]:
    rows = []
    audit: Counter = Counter()
    seen = set()
    for model, path in sources:
        with path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                row = json.loads(line)
                key = (model, str(row.get("concept")), int(row.get("layer", -1)), str(row.get("context_id")))
                if key in seen:
                    raise RuntimeError(f"Duplicate case identity {key} at {path}:{line_number}")
                seen.add(key)
                rows.append({**row, "_analysis_model": model})
                audit[f"{model}:records"] += 1
                audit[f"{model}:status:{row.get('status')}"] += 1
    return rows, dict(sorted(audit.items()))


def target_key(target: float) -> str:
    return f"{target:g}"


def first_hit(record: dict, method: str, target: float) -> dict | None:
    value = (((record.get("target_hits") or {}).get(method) or {}).get(target_key(target)))
    if isinstance(value, dict):
        return value
    if isinstance(value, list):
        return next((item for item in value if isinstance(item, dict)), None)
    return None


def ours_hit(record: dict, target: float) -> dict | None:
    return first_hit(record, "fisher_iter", target) or first_hit(record, "ours", target)


def valid_kl(value, floor: float) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number) or number < 0:
        return None
    return max(number, floor)


def collect_target_samples(records: Iterable[dict], floor: float) -> list[dict]:
    output = []
    for record in records:
        model = record["_analysis_model"]
        concept = str(record.get("concept"))
        layer = int(record.get("layer"))
        context_id = str(record.get("context_id"))
        for target in TARGETS:
            ours = ours_hit(record, target)
            kl_ours = valid_kl(None if ours is None else ours.get("kl_offtarget"), floor)
            if kl_ours is None:
                continue
            baseline_hits = {}
            for baseline in BASELINES:
                hit = first_hit(record, baseline, target)
                kl_baseline = valid_kl(None if hit is None else hit.get("kl_offtarget"), floor)
                if kl_baseline is None:
                    continue
                baseline_hits[baseline] = kl_baseline
                output.append(
                    {
                        "model": model,
                        "concept": concept,
                        "layer": layer,
                        "context_id": context_id,
                        "target_pw": target,
                        "baseline": baseline,
                        "kl_baseline": kl_baseline,
                        "kl_fishback": kl_ours,
                        "ratio": kl_baseline / kl_ours,
                        "log_ratio": math.log(kl_baseline / kl_ours),
                    }
                )
            # "Best fixed" is selected per target from the five learned/fixed
            # baselines only. Euclidean is reported separately in the paper.
            fixed_hits = {name: baseline_hits[name] for name in FIXED_BASELINES if name in baseline_hits}
            if fixed_hits:
                best_name, best_kl = min(fixed_hits.items(), key=lambda item: (item[1], item[0]))
                output.append(
                    {
                        "model": model,
                        "concept": concept,
                        "layer": layer,
                        "context_id": context_id,
                        "target_pw": target,
                        "baseline": "best_per_case",
                        "best_method": best_name,
                        "kl_baseline": best_kl,
                        "kl_fishback": kl_ours,
                        "ratio": best_kl / kl_ours,
                        "log_ratio": math.log(best_kl / kl_ours),
                    }
                )
    return output


def collapse_complete_four(samples: Iterable[dict]) -> list[dict]:
    grouped: dict[tuple, list[dict]] = defaultdict(list)
    for row in samples:
        key = (row["model"], row["concept"], row["layer"], row["context_id"], row["baseline"])
        grouped[key].append(row)
    output = []
    for key, values in grouped.items():
        by_target = {float(row["target_pw"]): row for row in values}
        if set(by_target) != set(TARGETS):
            continue
        logs = np.asarray([by_target[target]["log_ratio"] for target in TARGETS], dtype=np.float64)
        model, concept, layer, context_id, baseline = key
        output.append(
            {
                "model": model,
                "concept": concept,
                "layer": layer,
                "context_id": context_id,
                "baseline": baseline,
                "ratio": float(np.exp(logs.mean())),
                "log_ratio": float(logs.mean()),
                "n_targets": 4,
            }
        )
    return output


def bh_adjust(values: list[float | None]) -> list[float | None]:
    indexed = sorted(
        ((index, float(value)) for index, value in enumerate(values) if value is not None and math.isfinite(float(value))),
        key=lambda item: item[1],
    )
    adjusted: list[float | None] = [None] * len(values)
    running = 1.0
    m = len(indexed)
    for reverse_index, (original, p_value) in enumerate(reversed(indexed), start=1):
        rank = m - reverse_index + 1
        running = min(running, p_value * m / rank)
        adjusted[original] = min(1.0, running)
    return adjusted


def describe(values: list[float]) -> dict:
    logs = np.asarray(values, dtype=np.float64)
    ratios = np.exp(logs)
    if logs.size == 0:
        return {"n": 0}
    if np.allclose(logs, 0.0):
        p_value = 1.0
    else:
        p_value = float(wilcoxon(logs, alternative="greater", zero_method="wilcox").pvalue)
    if logs.size >= 8:
        skew_stat, skew_p = skewtest(logs)
        skew_stat = float(skew_stat)
        skew_p = float(skew_p)
    else:
        skew_stat = None
        skew_p = None
    return {
        "n": int(logs.size),
        "median_ratio": float(np.median(ratios)),
        "q25_ratio": float(np.quantile(ratios, 0.25)),
        "q75_ratio": float(np.quantile(ratios, 0.75)),
        "geometric_mean_ratio": float(np.exp(logs.mean())),
        "median_log_ratio": float(np.median(logs)),
        "mean_log_ratio": float(logs.mean()),
        "log_ratio_skewness": float(skew(logs, bias=False)) if logs.size >= 3 else None,
        "log_ratio_skewtest_statistic": skew_stat,
        "log_ratio_skewtest_p": skew_p,
        "win_rate": float(np.mean(ratios > 1.0)),
        "wilcoxon_logratio_p": p_value,
        "underpowered": bool(logs.size < 6),
    }


def summarize(samples: list[dict], aggregation: str) -> list[dict]:
    grouped: dict[tuple, list[float]] = defaultdict(list)
    for row in samples:
        if aggregation == "target":
            key = (row["model"], row["concept"], row["layer"], row["target_pw"], row["baseline"])
        else:
            key = (row["model"], row["concept"], row["layer"], None, row["baseline"])
        grouped[key].append(float(row["log_ratio"]))
    rows = []
    for key, values in sorted(grouped.items(), key=lambda item: tuple(map(str, item[0]))):
        model, concept, layer, target, baseline = key
        rows.append(
            {
                "model": model,
                "concept": concept,
                "layer": layer,
                "target_pw": "" if target is None else target,
                "baseline": baseline,
                "aggregation": aggregation,
                "ratio_definition": "KL_baseline_offtarget / KL_FishBack_offtarget",
                **describe(values),
                "bh_adjusted_p": None,
            }
        )
    # Appendix G defines a BH family per model and aggregation level.
    for model in sorted({row["model"] for row in rows}):
        indices = [index for index, row in enumerate(rows) if row["model"] == model and not row["underpowered"]]
        adjusted = bh_adjust([rows[index].get("wilcoxon_logratio_p") for index in indices])
        for index, p_value in zip(indices, adjusted):
            rows[index]["bh_adjusted_p"] = p_value
    return rows


def pooled_summary(
    samples: list[dict],
    layer_scope: dict[str, set[int]] | None = None,
    scope_name: str = "all_available_layers",
) -> list[dict]:
    selected = [
        row
        for row in samples
        if layer_scope is None or int(row["layer"]) in layer_scope.get(str(row["model"]), set())
    ]
    grouped: dict[tuple, list[float]] = defaultdict(list)
    for row in selected:
        grouped[(row["model"], row["baseline"])].append(float(row["log_ratio"]))
    return [
        {
            "model": model,
            "baseline": baseline,
            "scope": scope_name,
            "pooled_layers": ";".join(
                map(str, sorted({int(row["layer"]) for row in selected if row["model"] == model}))
            ),
            "aggregation": "complete_four_then_pool_concepts_and_layers",
            **describe(values),
        }
        for (model, baseline), values in sorted(grouped.items())
    ]


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise RuntimeError(f"Refusing to write empty table: {path}")
    fields = []
    seen = set()
    for row in rows:
        for field in row:
            if field not in seen:
                seen.add(field)
                fields.append(field)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    records, audit = read_records(parse_source(raw) for raw in args.cases)
    target_samples = collect_target_samples(records, args.kl_floor)
    complete = collapse_complete_four(target_samples)
    target_summary = summarize(target_samples, "target")
    complete_summary = summarize(complete, "complete_four")
    pooled = pooled_summary(complete)
    main_scope_pooled = pooled_summary(
        complete,
        layer_scope=MAIN_LAYERS,
        scope_name="paper_main_layers",
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "target_log_ratio_summary.csv", target_summary)
    write_csv(args.output_dir / "complete4_log_ratio_summary.csv", complete_summary)
    write_csv(args.output_dir / "pooled_complete4_summary.csv", pooled)
    write_csv(args.output_dir / "main_scope_pooled_complete4_summary.csv", main_scope_pooled)
    # Export the same complete-four values for common-support analysis.
    # This adds an interchange table without changing the statistical formulas.
    write_csv(args.output_dir / "complete4_case_samples.csv", [
        {**row, "targets": ";".join(map(str, TARGETS)),
         "geometric_mean_ratio_baseline_over_fishback": row["ratio"]}
        for row in complete
    ])
    payload = {
        "ratio_definition": "KL_baseline_offtarget / KL_FishBack_offtarget",
        "wilcoxon_definition": "one-sided paired Wilcoxon signed-rank on log-ratio; H1 median(log-ratio)>0",
        "bh_scope": "separate family per model and aggregation level",
        "targets": TARGETS,
        "fixed_baselines_for_best_per_case": FIXED_BASELINES,
        "paper_main_layers": {model: sorted(layers) for model, layers in MAIN_LAYERS.items()},
        "audit": audit,
        "n_target_pairs": len(target_samples),
        "n_complete_four_pairs": len(complete),
    }
    (args.output_dir / "analysis_audit.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({"output_dir": str(args.output_dir), **payload}, indent=2))


if __name__ == "__main__":
    main()
