from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np


COMPARISONS = {
    "output_fisher_vs_ours": ("output_fisher", "ours"),
    "euclidean_vs_ours": ("euclidean", "ours"),
    "euclidean_vs_output_fisher": ("euclidean", "output_fisher"),
}


def _target_key(target: float) -> str:
    return f"{float(target):g}"


def _is_finite_positive(value) -> bool:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return False
    return math.isfinite(value) and value > 0.0


def _ours_method(record: dict) -> str:
    hits = record.get("target_hits") or {}
    if "ours" in hits:
        return "ours"
    return "fisher_iter"


def _resolve_method(record: dict, method: str) -> str:
    return _ours_method(record) if method == "ours" else method


def _exact_hit(record: dict, method: str, target: float) -> dict | None:
    method = _resolve_method(record, method)
    hit = ((record.get("target_hits") or {}).get(method) or {}).get(_target_key(target))
    if not isinstance(hit, dict):
        return None
    error = hit.get("target_error")
    tolerance = float(record.get("target_hit_tolerance", 1e-3))
    if error is None or not math.isfinite(float(error)) or float(error) > tolerance + 1e-9:
        return None
    return hit


def _exact_kl(record: dict, method: str, target: float) -> float | None:
    hit = _exact_hit(record, method, target)
    if hit is None:
        return None
    value = hit.get("kl_offtarget")
    return float(value) if _is_finite_positive(value) else None


def _complete_four_ratios(record: dict, numerator: str, denominator: str, targets: Sequence[float]) -> dict[str, float] | None:
    ratios: dict[str, float] = {}
    for target in targets:
        numerator_kl = _exact_kl(record, numerator, target)
        denominator_kl = _exact_kl(record, denominator, target)
        if numerator_kl is None or denominator_kl is None:
            return None
        ratio = numerator_kl / denominator_kl
        if not _is_finite_positive(ratio):
            return None
        ratios[_target_key(target)] = float(ratio)
    return ratios


def _wilcoxon_logratio_greater(ratios: Sequence[float]) -> float | None:
    values = np.asarray([float(x) for x in ratios if _is_finite_positive(x)], dtype=float)
    if values.size == 0:
        return None
    log_values = np.log(values)
    if np.all(np.abs(log_values) <= 1e-15):
        return 1.0
    try:
        from scipy.stats import wilcoxon
    except ImportError as exc:
        raise RuntimeError("scipy is required for the metric-ladder Wilcoxon tests.") from exc
    try:
        return float(wilcoxon(log_values, alternative="greater", zero_method="wilcox").pvalue)
    except ValueError as exc:
        raise RuntimeError(f"Wilcoxon failed for finite nonzero log-ratios: {exc}") from exc


def _bh_adjust(p_values: Sequence[float | None]) -> list[float | None]:
    adjusted: list[float | None] = [None] * len(p_values)
    valid = [(idx, float(p)) for idx, p in enumerate(p_values) if p is not None and math.isfinite(float(p))]
    if not valid:
        return adjusted
    valid.sort(key=lambda item: item[1])
    m = len(valid)
    running = 1.0
    ranked: list[tuple[int, float]] = []
    for reverse_idx in range(m - 1, -1, -1):
        original_idx, p_value = valid[reverse_idx]
        rank = reverse_idx + 1
        running = min(running, p_value * m / rank)
        ranked.append((original_idx, min(max(running, 0.0), 1.0)))
    for original_idx, value in ranked:
        adjusted[original_idx] = value
    return adjusted


def _summary_row(ratios: Sequence[float]) -> dict:
    arr = np.asarray([float(x) for x in ratios if _is_finite_positive(x)], dtype=float)
    if arr.size == 0:
        return {
            "n": 0,
            "median_ratio": None,
            "q25": None,
            "q75": None,
            "win_rate": None,
            "wilcoxon_logratio_p": None,
            "bh_corrected_p": None,
            "bh_significant": False,
            "underpowered": True,
        }
    return {
        "n": int(arr.size),
        "median_ratio": float(np.median(arr)),
        "q25": float(np.quantile(arr, 0.25)),
        "q75": float(np.quantile(arr, 0.75)),
        "win_rate": float(np.mean(arr > 1.0)),
        "wilcoxon_logratio_p": _wilcoxon_logratio_greater(arr.tolist()),
        "bh_corrected_p": None,
        "bh_significant": False,
        "underpowered": bool(arr.size < 6),
    }


def _apply_bh(rows: list[dict]) -> None:
    adjusted = _bh_adjust([row.get("wilcoxon_logratio_p") for row in rows])
    for row, p_adjusted in zip(rows, adjusted):
        row["bh_corrected_p"] = p_adjusted
        row["bh_significant"] = bool(p_adjusted is not None and p_adjusted < 0.05)


def _model_name(record: dict, default_model: str) -> str:
    value = record.get("model_key") or record.get("model_name") or record.get("model")
    if value:
        lowered = str(value).lower()
        if "qwen" in lowered:
            return "qwen3-8b"
        if "llama" in lowered:
            return "llama-3-8b"
        if "gpt" in lowered:
            return "gpt2-small"
    return default_model


def build_offtarget_rows(records: Sequence[dict], targets: Sequence[float], default_model: str) -> list[dict]:
    cohorts: dict[tuple[str, int, str, str], list[dict[str, float]]] = defaultdict(list)
    for record in records:
        if record.get("status") != "success":
            continue
        model = _model_name(record, default_model)
        layer = int(record["layer"])
        concept = str(record["concept"])
        for comparison, (numerator, denominator) in COMPARISONS.items():
            ratios = _complete_four_ratios(record, numerator, denominator, targets)
            if ratios is not None:
                cohorts[(model, layer, concept, comparison)].append(ratios)

    rows: list[dict] = []
    models = sorted({_model_name(r, default_model) for r in records})
    layers_by_model = {
        model: sorted({int(r["layer"]) for r in records if _model_name(r, default_model) == model})
        for model in models
    }
    concepts_by_model = {
        model: sorted({str(r["concept"]) for r in records if _model_name(r, default_model) == model})
        for model in models
    }
    for model in models:
        for layer in layers_by_model[model]:
            for concept in concepts_by_model[model]:
                for target in targets:
                    target_key = _target_key(target)
                    for comparison, (numerator, denominator) in COMPARISONS.items():
                        complete = cohorts.get((model, layer, concept, comparison), [])
                        ratios = [item[target_key] for item in complete]
                        row = {
                            "model": model,
                            "layer": int(layer),
                            "concept": concept,
                            "target": float(target),
                            "comparison": comparison,
                            "numerator_method": numerator,
                            "denominator_method": denominator,
                            "favored_if_ratio_gt_1": denominator,
                            **_summary_row(ratios),
                            "ratio_definition": "KL_numerator_offtarget / KL_denominator_offtarget",
                            "cohort": "complete_four_exact_crossings",
                        }
                        rows.append(row)
    _apply_bh(rows)
    return rows


def build_pooled_rows(records: Sequence[dict], targets: Sequence[float], default_model: str) -> list[dict]:
    pooled: dict[tuple[str, int, str], list[float]] = defaultdict(list)
    for record in records:
        if record.get("status") != "success":
            continue
        model = _model_name(record, default_model)
        layer = int(record["layer"])
        for comparison, (numerator, denominator) in COMPARISONS.items():
            ratios = _complete_four_ratios(record, numerator, denominator, targets)
            if ratios is None:
                continue
            log_values = [math.log(ratios[_target_key(target)]) for target in targets]
            pooled[(model, layer, comparison)].append(math.exp(sum(log_values) / len(log_values)))

    rows: list[dict] = []
    all_model_layers = sorted(
        {
            (_model_name(record, default_model), int(record["layer"]))
            for record in records
            if "layer" in record
        }
    )
    for model, layer in all_model_layers:
        for comparison, (numerator, denominator) in COMPARISONS.items():
            row = {
                "model": model,
                "layer": int(layer),
                "concept": "pooled",
                "target": "geomean_complete_four",
                "comparison": comparison,
                "numerator_method": numerator,
                "denominator_method": denominator,
                "favored_if_ratio_gt_1": denominator,
                **_summary_row(pooled.get((model, layer, comparison), [])),
                "ratio_definition": "per-case geometric mean over targets of KL_numerator/KL_denominator",
                "cohort": "complete_four_exact_crossings_all_concepts",
            }
            rows.append(row)
    _apply_bh(rows)
    return rows


def build_pertarget_rows(records: Sequence[dict], targets: Sequence[float], default_model: str) -> list[dict]:
    """Pair methods independently at each target without a complete-four gate."""
    cohorts: dict[tuple[str, int, str, float, str], list[float]] = defaultdict(list)
    for record in records:
        if record.get("status") != "success":
            continue
        model = _model_name(record, default_model)
        layer = int(record["layer"])
        concept = str(record["concept"])
        for target in targets:
            for comparison, (numerator, denominator) in COMPARISONS.items():
                numerator_kl = _exact_kl(record, numerator, target)
                denominator_kl = _exact_kl(record, denominator, target)
                if numerator_kl is None or denominator_kl is None:
                    continue
                ratio = numerator_kl / denominator_kl
                if _is_finite_positive(ratio):
                    cohorts[(model, layer, concept, float(target), comparison)].append(float(ratio))

    models = sorted({_model_name(record, default_model) for record in records})
    rows: list[dict] = []
    for model in models:
        model_records = [record for record in records if _model_name(record, default_model) == model]
        layers = sorted({int(record["layer"]) for record in model_records if "layer" in record})
        concepts = sorted({str(record["concept"]) for record in model_records if "concept" in record})
        for layer in layers:
            for concept in concepts:
                for target in targets:
                    for comparison, (numerator, denominator) in COMPARISONS.items():
                        ratios = cohorts.get((model, layer, concept, float(target), comparison), [])
                        rows.append(
                            {
                                "model": model,
                                "layer": int(layer),
                                "concept": concept,
                                "target": float(target),
                                "comparison": comparison,
                                "numerator_method": numerator,
                                "denominator_method": denominator,
                                "favored_if_ratio_gt_1": denominator,
                                **_summary_row(ratios),
                                "ratio_definition": "KL_numerator_offtarget / KL_denominator_offtarget",
                                "cohort": "pairwise_per_target_exact_crossings",
                            }
                        )
    _apply_bh(rows)
    return rows


def _finite_values(values: Iterable[object]) -> np.ndarray:
    parsed: list[float] = []
    for value in values:
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(number):
            parsed.append(number)
    return np.asarray(parsed, dtype=float)


def _quantile_summary(values: Iterable[object], prefix: str) -> dict:
    arr = _finite_values(values)
    return {
        f"{prefix}_n": int(arr.size),
        f"{prefix}_median": float(np.median(arr)) if arr.size else None,
        f"{prefix}_q25": float(np.quantile(arr, 0.25)) if arr.size else None,
        f"{prefix}_q75": float(np.quantile(arr, 0.75)) if arr.size else None,
    }


def _base_ok(record: dict) -> bool:
    if bool(record.get("base_sanity_passed")):
        return True
    if isinstance(record.get("frozen_covector_sanity"), dict):
        return True
    return record.get("status") in {"success", "calibration_failed"} and bool(
        (record.get("sanity") or {}).get("passed", True)
    )


def _covector_diagnostic(record: dict) -> tuple[bool | None, float | None, float | None]:
    diagnostic = record.get("frozen_covector_sanity")
    if not isinstance(diagnostic, dict):
        return None, None, None
    try:
        cosine = float(diagnostic.get("cosine"))
    except (TypeError, ValueError):
        cosine = None
    if cosine is not None and not math.isfinite(cosine):
        cosine = None
    threshold = diagnostic.get("cosine_threshold", 0.99)
    try:
        threshold = float(threshold)
    except (TypeError, ValueError):
        threshold = 0.99
    passed = None if cosine is None else bool(cosine >= threshold)
    try:
        pw = float(diagnostic.get("pw"))
    except (TypeError, ValueError):
        pw = None
    if pw is not None and not math.isfinite(pw):
        pw = None
    return passed, cosine, pw


def build_admission_audit_rows(records: Sequence[dict], default_model: str) -> list[dict]:
    grouped: dict[tuple[str, int, str], list[dict]] = defaultdict(list)
    for record in records:
        if "layer" in record and "concept" in record:
            grouped[
                (
                    _model_name(record, default_model),
                    int(record["layer"]),
                    str(record["concept"]),
                )
            ].append(record)

    rows: list[dict] = []
    for (model, layer, concept), group in sorted(grouped.items()):
        diagnostics = [(record, *_covector_diagnostic(record)) for record in group]
        sanity_pass = [item for item in diagnostics if item[1] is True]
        sanity_fail = [item for item in diagnostics if item[1] is False]
        sanity_missing = [item for item in diagnostics if item[1] is None]
        actual_rejected = [
            item
            for item in diagnostics
            if item[0].get("status") == "frozen_covector_sanity_failed"
        ]
        admitted = [
            item
            for item in diagnostics
            if isinstance(item[0].get("frozen_covector_sanity"), dict)
            and bool(item[0]["frozen_covector_sanity"].get("admitted", item[0].get("status") != "frozen_covector_sanity_failed"))
        ]
        status_counts: dict[str, int] = defaultdict(int)
        for record in group:
            status_counts[str(record.get("status", "missing"))] += 1
        policies = sorted(
            {
                str((record.get("frozen_covector_sanity") or {}).get("admission_policy"))
                for record in group
                if isinstance(record.get("frozen_covector_sanity"), dict)
            }
        )
        row = {
            "model": model,
            "layer": int(layer),
            "concept": concept,
            "n_attempted": int(len(group)),
            "n_base_ok": int(sum(_base_ok(record) for record in group)),
            "n_base_failed": int(sum(not _base_ok(record) for record in group)),
            "n_sanity_pass": int(len(sanity_pass)),
            "n_sanity_fail": int(len(sanity_fail)),
            "n_sanity_missing": int(len(sanity_missing)),
            "n_covector_admitted": int(len(admitted)),
            "n_covector_rejected": int(len(actual_rejected)),
            "n_method_failed": int(
                sum(
                    record.get("status") in {"method_failed", "calibration_failed"}
                    and _base_ok(record)
                    for record in group
                )
            ),
            "n_final": int(sum(record.get("status") == "success" for record in group)),
            "admission_policy": "|".join(policies) if policies else None,
            "status_counts": json.dumps(dict(sorted(status_counts.items())), separators=(",", ":")),
            **_quantile_summary((item[2] for item in sanity_fail), "sanity_fail_cosine"),
            **_quantile_summary((item[2] for item in actual_rejected), "rejected_cosine"),
            **_quantile_summary((item[3] for item in sanity_pass), "sanity_pass_initial_pw"),
            **_quantile_summary((item[3] for item in sanity_fail), "sanity_fail_initial_pw"),
        }
        rows.append(row)
    return rows


def build_direction_rows(records: Sequence[dict], default_model: str) -> tuple[list[dict], list[dict]]:
    rows: list[dict] = []
    for record in records:
        cosines = record.get("direction_cosines")
        if record.get("status") != "success" or not isinstance(cosines, dict):
            continue
        values = {
            "cos_H_vs_fishback": cosines.get("cos_H_vs_fishback"),
            "cos_q_vs_fishback": cosines.get("cos_q_vs_fishback"),
            "cos_q_vs_H": cosines.get("cos_q_vs_H"),
        }
        if not all(value is not None and math.isfinite(float(value)) for value in values.values()):
            continue
        rows.append(
            {
                "model": _model_name(record, default_model),
                "layer": int(record["layer"]),
                "concept": record["concept"],
                "case_id": int(record["context_id"]),
                "case_key": record.get("case_key"),
                **{key: float(value) for key, value in values.items()},
            }
        )

    grouped: dict[tuple[str, int], list[dict]] = defaultdict(list)
    for row in rows:
        grouped[(row["model"], row["layer"])].append(row)
    summary: list[dict] = []
    model_layers = sorted(
        {
            (_model_name(record, default_model), int(record["layer"]))
            for record in records
            if "layer" in record
        }
    )
    for model, layer in model_layers:
        group = grouped.get((model, layer), [])
        out = {"model": model, "layer": int(layer), "n": int(len(group))}
        for key in ("cos_H_vs_fishback", "cos_q_vs_fishback", "cos_q_vs_H"):
            values = np.asarray([float(row[key]) for row in group], dtype=float)
            out[f"{key}_median"] = float(np.median(values)) if values.size else None
            out[f"{key}_q25"] = float(np.quantile(values, 0.25)) if values.size else None
            out[f"{key}_q75"] = float(np.quantile(values, 0.75)) if values.size else None
        summary.append(out)
    return rows, summary


def build_reachability_rows(records: Sequence[dict], targets: Sequence[float], default_model: str) -> list[dict]:
    grouped: dict[tuple[str, int], list[dict]] = defaultdict(list)
    model_layers = set()
    for record in records:
        if "layer" in record:
            model_layers.add((_model_name(record, default_model), int(record["layer"])))
        if record.get("status") == "success":
            grouped[(_model_name(record, default_model), int(record["layer"]))].append(record)

    rows: list[dict] = []
    for model, layer in sorted(model_layers):
        group = grouped.get((model, layer), [])
        breakdown = {}
        total_attempted = 0
        total_reached = 0
        row = {
            "model": model,
            "layer": int(layer),
            "concept": "pooled",
            "method": "output_fisher",
        }
        for target in targets:
            attempted = len(group)
            reached = sum(_exact_hit(record, "output_fisher", target) is not None for record in group)
            total_attempted += attempted
            total_reached += reached
            key = _target_key(target)
            breakdown[key] = {
                "attempted": int(attempted),
                "reached": int(reached),
                "reach_rate": float(reached / attempted) if attempted else None,
            }
            row[f"target_{key}_attempted"] = int(attempted)
            row[f"target_{key}_reached"] = int(reached)
        row.update(
            {
                "n": int(total_attempted),
                "targets_attempted": int(total_attempted),
                "targets_reached": int(total_reached),
                "reach_rate": float(total_reached / total_attempted) if total_attempted else None,
                "per_target_breakdown": json.dumps(breakdown, separators=(",", ":"), sort_keys=True),
                "scope_note": "three concepts pooled; denominator is successful base cases",
            }
        )
        rows.append(row)
    return rows


def _write_csv(path: Path, rows: Sequence[dict], preferred: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    extra = sorted({key for row in rows for key in row} - set(preferred))
    fields = list(preferred) + extra
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_ladder_outputs(
    records: Sequence[dict],
    output_dir: str | Path,
    targets: Sequence[float],
    *,
    default_model: str,
) -> dict:
    output_dir = Path(output_dir)
    records = dedupe_records(records)
    offtarget = build_offtarget_rows(records, targets, default_model)
    pooled = build_pooled_rows(records, targets, default_model)
    pertarget = build_pertarget_rows(records, targets, default_model)
    direction, direction_summary = build_direction_rows(records, default_model)
    reachability = build_reachability_rows(records, targets, default_model)
    admission_audit = build_admission_audit_rows(records, default_model)

    paths = {
        "offtarget": output_dir / "ladder_offtarget.csv",
        "pooled": output_dir / "ladder_offtarget_pooled.csv",
        "pertarget": output_dir / "ladder_offtarget_pertarget.csv",
        "direction": output_dir / "ladder_direction_cosine.csv",
        "direction_summary": output_dir / "ladder_direction_cosine_summary.csv",
        "reachability": output_dir / "ladder_reachability.csv",
        "admission_audit": output_dir / "ladder_admission_audit.csv",
    }
    common_stats = [
        "model",
        "layer",
        "concept",
        "target",
        "comparison",
        "n",
        "median_ratio",
        "q25",
        "q75",
        "win_rate",
        "wilcoxon_logratio_p",
        "bh_corrected_p",
        "bh_significant",
        "underpowered",
    ]
    _write_csv(paths["offtarget"], offtarget, common_stats)
    _write_csv(paths["pooled"], pooled, common_stats)
    _write_csv(paths["pertarget"], pertarget, common_stats)
    _write_csv(
        paths["direction"],
        direction,
        [
            "model",
            "layer",
            "concept",
            "case_id",
            "case_key",
            "cos_H_vs_fishback",
            "cos_q_vs_fishback",
            "cos_q_vs_H",
        ],
    )
    _write_csv(paths["direction_summary"], direction_summary, ["model", "layer", "n"])
    _write_csv(
        paths["reachability"],
        reachability,
        ["model", "layer", "concept", "method", "n", "targets_attempted", "targets_reached", "reach_rate"],
    )
    _write_csv(
        paths["admission_audit"],
        admission_audit,
        [
            "model",
            "layer",
            "concept",
            "n_attempted",
            "n_base_ok",
            "n_base_failed",
            "n_sanity_pass",
            "n_sanity_fail",
            "n_sanity_missing",
            "n_covector_admitted",
            "n_covector_rejected",
            "n_method_failed",
            "n_final",
            "sanity_fail_cosine_median",
            "sanity_fail_cosine_q25",
            "sanity_fail_cosine_q75",
            "rejected_cosine_median",
            "rejected_cosine_q25",
            "rejected_cosine_q75",
        ],
    )
    return {key: str(value) for key, value in paths.items()}


def dedupe_records(records: Iterable[dict]) -> list[dict]:
    by_key: dict[str, dict] = {}
    order: list[str] = []
    for index, record in enumerate(records):
        key = str(record.get("case_key") or f"row-{index}")
        if key not in by_key:
            order.append(key)
        by_key[key] = record
    return [by_key[key] for key in order]


def _read_jsonl(paths: Sequence[Path]) -> list[dict]:
    records: list[dict] = []
    for path in paths:
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    records.append(json.loads(line))
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Rebuild metric-ladder CSV outputs from one or more JSONL checkpoints.")
    parser.add_argument("--input-jsonl", nargs="+", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model", required=True, choices=["gpt2-small", "llama-3-8b", "qwen3-8b"])
    parser.add_argument("--target-pws", default="0.3,0.5,0.7,0.9")
    args = parser.parse_args()
    targets = [float(value.strip()) for value in args.target_pws.split(",") if value.strip()]
    records = _read_jsonl([Path(value) for value in args.input_jsonl])
    outputs = write_ladder_outputs(records, args.output_dir, targets, default_model=args.model)
    print(json.dumps({"n_records": len(dedupe_records(records)), "outputs": outputs}, indent=2))


if __name__ == "__main__":
    main()
