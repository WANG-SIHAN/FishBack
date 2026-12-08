from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np


SANITY_EXCLUSION_STATUSES = {
    "sanity_failed",
    "llama_softcap_unexpected",
    "z_logits_consistency_failed",
    "gsvd_precision_sanity_failed",
    "jvp_preflight_failed",
    "frozen_covector_sanity_failed",
}


def read_jsonl(paths: Sequence[Path]) -> list[dict]:
    records: list[dict] = []
    for path in paths:
        with path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise RuntimeError(f"Invalid JSON at {path}:{line_number}") from exc
    return records


def dedupe_by_version_and_case(records: Iterable[dict]) -> list[dict]:
    by_key: dict[tuple[str, str], dict] = {}
    order: list[tuple[str, str]] = []
    for index, record in enumerate(records):
        key = (
            str(record.get("experiment_version", "unknown")),
            str(record.get("case_key", f"row-{index}")),
        )
        if key not in by_key:
            order.append(key)
        by_key[key] = record
    return [by_key[key] for key in order]


def finite_array(values: Iterable[object]) -> np.ndarray:
    parsed: list[float] = []
    for value in values:
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(number):
            parsed.append(number)
    return np.asarray(parsed, dtype=float)


def summary(values: Iterable[object]) -> dict:
    arr = finite_array(values)
    return {
        "n": int(arr.size),
        "median": float(np.median(arr)) if arr.size else None,
        "q25": float(np.quantile(arr, 0.25)) if arr.size else None,
        "q75": float(np.quantile(arr, 0.75)) if arr.size else None,
        "mean": float(np.mean(arr)) if arr.size else None,
    }


def spearman(x_values: Iterable[object], y_values: Iterable[object]) -> dict:
    pairs: list[tuple[float, float]] = []
    for x_value, y_value in zip(x_values, y_values):
        try:
            x = float(x_value)
            y = float(y_value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(x) and math.isfinite(y):
            pairs.append((x, y))
    if len(pairs) < 3:
        return {"n": len(pairs), "rho": None, "p_value": None}
    try:
        from scipy.stats import spearmanr
    except ImportError:
        return {"n": len(pairs), "rho": None, "p_value": None}
    result = spearmanr(
        np.asarray([pair[0] for pair in pairs]),
        np.asarray([pair[1] for pair in pairs]),
    )
    rho = float(result.statistic)
    p_value = float(result.pvalue)
    return {
        "n": len(pairs),
        "rho": rho if math.isfinite(rho) else None,
        "p_value": p_value if math.isfinite(p_value) else None,
    }


def diagnostic_payload(record: dict) -> dict | None:
    value = record.get("frozen_covector_sanity")
    return value if isinstance(value, dict) else None


def analyze_ladder_version(records: Sequence[dict]) -> dict:
    statuses = Counter(str(record.get("status", "missing")) for record in records)
    diagnostic_records = [
        (record, diagnostic_payload(record))
        for record in records
        if diagnostic_payload(record) is not None
    ]
    rejected = [
        (record, diagnostic)
        for record, diagnostic in diagnostic_records
        if record.get("status") == "frozen_covector_sanity_failed"
    ]
    admitted = [
        (record, diagnostic)
        for record, diagnostic in diagnostic_records
        if record.get("status") != "frozen_covector_sanity_failed"
    ]

    layers = sorted({int(record["layer"]) for record in records if "layer" in record})
    rejected_sets: dict[int, set[str]] = {}
    for layer in layers:
        rejected_sets[layer] = {
            f"{record.get('concept')}|{record.get('context_id')}"
            for record, _ in rejected
            if int(record.get("layer", -1)) == layer
        }
    pairwise_overlap = []
    for index, layer_a in enumerate(layers):
        for layer_b in layers[index + 1 :]:
            set_a = rejected_sets[layer_a]
            set_b = rejected_sets[layer_b]
            union = set_a | set_b
            pairwise_overlap.append(
                {
                    "layer_a": layer_a,
                    "layer_b": layer_b,
                    "n_a": len(set_a),
                    "n_b": len(set_b),
                    "intersection": len(set_a & set_b),
                    "jaccard": float(len(set_a & set_b) / len(union)) if union else None,
                    "identical": bool(set_a == set_b),
                }
            )
    all_layer_intersection = (
        len(set.intersection(*(rejected_sets[layer] for layer in layers)))
        if layers and all(rejected_sets[layer] for layer in layers)
        else 0
    )

    pws = [diagnostic.get("pw") for _, diagnostic in diagnostic_records]
    cosines = [diagnostic.get("cosine") for _, diagnostic in diagnostic_records]
    relative_errors = [diagnostic.get("relative_error") for _, diagnostic in diagnostic_records]
    policies = Counter(
        str(diagnostic.get("admission_policy", "legacy_relative_error"))
        for _, diagnostic in diagnostic_records
    )
    return {
        "n_records": len(records),
        "status_counts": dict(sorted(statuses.items())),
        "n_with_frozen_covector_diagnostic": len(diagnostic_records),
        "n_actual_frozen_covector_rejected": len(rejected),
        "n_not_rejected_by_frozen_covector": len(admitted),
        "admission_policies": dict(sorted(policies.items())),
        "rejected_initial_pw": summary(diagnostic.get("pw") for _, diagnostic in rejected),
        "admitted_initial_pw": summary(diagnostic.get("pw") for _, diagnostic in admitted),
        "rejected_cosine": summary(diagnostic.get("cosine") for _, diagnostic in rejected),
        "admitted_cosine": summary(diagnostic.get("cosine") for _, diagnostic in admitted),
        "all_cosine": summary(cosines),
        "all_relative_error": summary(relative_errors),
        "initial_pw_vs_cosine_spearman": spearman(pws, cosines),
        "initial_pw_vs_relative_error_spearman": spearman(pws, relative_errors),
        "rejected_context_sets_by_layer": {
            str(layer): sorted(rejected_sets[layer]) for layer in layers
        },
        "rejected_context_overlap": {
            "pairwise": pairwise_overlap,
            "all_layer_intersection": all_layer_intersection,
            "all_layer_sets_identical": bool(
                layers
                and all(rejected_sets[layer] == rejected_sets[layers[0]] for layer in layers[1:])
            ),
        },
        "frozen_covector_calls_success": summary(
            record.get("frozen_covector_calls")
            for record in records
            if record.get("status") == "success"
        ),
        "sanity_check_calls_per_case": 1,
    }


def analyze_main(records: Sequence[dict]) -> dict:
    grouped: dict[tuple[str, int], list[dict]] = defaultdict(list)
    for record in records:
        grouped[(str(record.get("concept", "unknown")), int(record.get("layer", -1)))].append(record)
    rows = []
    for (concept, layer), group in sorted(grouped.items()):
        sanity_excluded = [
            record
            for record in group
            if record.get("status") in SANITY_EXCLUSION_STATUSES
            or (
                isinstance(record.get("sanity"), dict)
                and record["sanity"].get("passed") is False
            )
        ]
        rows.append(
            {
                "concept": concept,
                "layer": layer,
                "n_attempted": len(group),
                "n_sanity_excluded": len(sanity_excluded),
                "sanity_excluded_rate": (
                    float(len(sanity_excluded) / len(group)) if group else None
                ),
                "status_counts": dict(
                    sorted(Counter(str(record.get("status", "missing")) for record in group).items())
                ),
            }
        )
    frozen_count = sum(
        isinstance(record.get("frozen_covector_sanity"), dict) for record in records
    )
    total_sanity_excluded = sum(row["n_sanity_excluded"] for row in rows)
    return {
        "n_records": len(records),
        "n_with_frozen_covector_sanity": frozen_count,
        "contains_frozen_covector_gate": bool(frozen_count),
        "n_any_sanity_excluded": total_sanity_excluded,
        "any_sanity_excluded_rate": (
            float(total_sanity_excluded / len(records)) if records else None
        ),
        "by_concept_layer": rows,
    }


def fmt(value, digits: int = 4) -> str:
    if value is None:
        return "N/A"
    if isinstance(value, float):
        return f"{value:.{digits}g}"
    return str(value)


def write_markdown(payload: dict, path: Path) -> None:
    lines = [
        "# FishBack Metric-Ladder Admission Diagnosis",
        "",
        "## Code Audit: Questions 1-5",
        "",
        "1. `direct_q0` is `grad_h P^W(logits_hook(h))|h0`. "
        "`frozen_q0` is `J_z,0^T beta_z,0`, where "
        "`beta_z,0 = lm_head^T grad_logits P^W`. The corrected implementation "
        "evaluates both with the same hook-replay logits and initial hidden state.",
        "2. This is case (c): a chain-rule implementation-equivalence check at "
        "the initial point. It is neither `J_t` versus `J_0` nor `q_t` versus `q_0`.",
        "3. It is not case (b). Updating `beta_t` is expected and is not tested "
        "against `beta_0`. The legacy implementation nevertheless mixed original-forward "
        "logits with a hook-replay Jacobian; that mismatch has been corrected.",
        "4. `sanity_check()` executes once per case. `frozen_covector_calls` counts "
        "ordinary `q_t=J_0^T beta_t` evaluations during calibration, paths, and exact "
        "crossing; it does not count repeated sanity gates.",
        "5. The old relative-error threshold `1e-3` had no documented empirical "
        "calibration. It is now reporting-only. Cosine `0.99` is retained as a "
        "diagnostic, while finite cases use record-only admission to match the main experiment.",
        "",
        "## Data Audit: Questions 6-10",
        "",
    ]
    for version, analysis in payload["ladder_by_version"].items():
        rejected_pw = analysis["rejected_initial_pw"]
        admitted_pw = analysis["admitted_initial_pw"]
        overlap = analysis["rejected_context_overlap"]
        lines.extend(
            [
                f"### Ladder version `{version}`",
                "",
                f"- Attempted: {analysis['n_records']}; frozen-covector rejected: "
                f"{analysis['n_actual_frozen_covector_rejected']}; statuses: "
                f"`{json.dumps(analysis['status_counts'], sort_keys=True)}`.",
                f"- Rejected initial-PW median: {fmt(rejected_pw['median'])}; "
                f"non-rejected median: {fmt(admitted_pw['median'])}.",
                f"- Initial-PW/cosine Spearman rho: "
                f"{fmt(analysis['initial_pw_vs_cosine_spearman']['rho'])}; "
                f"initial-PW/relative-error rho: "
                f"{fmt(analysis['initial_pw_vs_relative_error_spearman']['rho'])}.",
                f"- All-layer rejected-context intersection: "
                f"{overlap['all_layer_intersection']}; sets identical: "
                f"{overlap['all_layer_sets_identical']}.",
                f"- Pairwise overlap: `{json.dumps(overlap['pairwise'], sort_keys=True)}`.",
                "",
            ]
        )
    lines.extend(
        [
            "6. Mechanism: the legacy check used beta from the original forward but "
            "the frozen Jacobian from hook replay. Concept-probability gradients and "
            "the lm-head pullback can be context-sensitive, so this numerical mismatch "
            "can correlate with initial concept probability. The corrected check uses "
            "one replay point.",
            "7. Exact rejected-context intersections are reported above using "
            "`(concept, context_id)` identifiers, preventing collisions across concepts.",
            "8. The legacy gate is correlated with an outcome-relevant initial state and "
            "therefore can induce selection bias. The rerun records its cosine but does "
            "not exclude finite cases.",
            "",
            "### Main Llama experiment",
            "",
        ]
    )
    main = payload.get("main_experiment")
    if main is None:
        lines.append("Main-experiment JSONL was not supplied; questions 9-10 were not data-checked.")
    else:
        lines.extend(
            [
                f"9. Frozen-covector records present: {main['n_with_frozen_covector_sanity']}/"
                f"{main['n_records']}. Therefore the main experiment "
                f"{'did' if main['contains_frozen_covector_gate'] else 'did not'} contain this gate.",
                f"10. Cases excluded by any sanity status: {main['n_any_sanity_excluded']}/"
                f"{main['n_records']} ({fmt(main['any_sanity_excluded_rate'])}).",
                "",
                "| Concept | Layer | Attempted | Sanity excluded | Rate | Status counts |",
                "|---|---:|---:|---:|---:|---|",
            ]
        )
        for row in main["by_concept_layer"]:
            lines.append(
                f"| {row['concept']} | {row['layer']} | {row['n_attempted']} | "
                f"{row['n_sanity_excluded']} | {fmt(row['sanity_excluded_rate'])} | "
                f"`{json.dumps(row['status_counts'], sort_keys=True)}` |"
            )
    lines.extend(
        [
            "",
            "## Final Rerun Rule",
            "",
            "- Base hook/G-SVD/JVP numerical checks remain unchanged.",
            "- Frozen-covector chain-rule cosine is computed once and recorded.",
            "- `cosine >= 0.99` is diagnostic only under the default `record_only` policy.",
            "- Non-finite or zero covectors remain inadmissible.",
            "- This matches the main experiment by avoiding a new effect-correlated admission gate.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Diagnose frozen-covector admission and compare it with the main Llama experiment."
    )
    parser.add_argument("--ladder-jsonl", nargs="+", required=True)
    parser.add_argument("--main-jsonl", nargs="*", default=[])
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    ladder_records = dedupe_by_version_and_case(
        read_jsonl([Path(value) for value in args.ladder_jsonl])
    )
    by_version: dict[str, list[dict]] = defaultdict(list)
    for record in ladder_records:
        by_version[str(record.get("experiment_version", "unknown"))].append(record)
    payload = {
        "ladder_by_version": {
            version: analyze_ladder_version(records)
            for version, records in sorted(by_version.items())
        },
        "main_experiment": None,
        "corrected_policy": {
            "admission": "record_only_for_finite_covectors",
            "diagnostic": "same_point_chain_rule_cosine>=0.99",
            "legacy_relative_error": "reporting_only",
        },
    }
    if args.main_jsonl:
        main_records = dedupe_by_version_and_case(
            read_jsonl([Path(value) for value in args.main_jsonl])
        )
        payload["main_experiment"] = analyze_main(main_records)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "ladder_admission_diagnosis.json"
    md_path = output_dir / "ladder_admission_diagnosis.md"
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    write_markdown(payload, md_path)
    print(json.dumps({"json": str(json_path), "markdown": str(md_path)}, indent=2))


if __name__ == "__main__":
    main()
