from __future__ import annotations

import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

import numpy as np

from config import EXPERIMENT_VERSION


BASELINE_METHODS = ["euclidean", "caa", "actadd", "iti", "rep_surgery", "reft_r1", "park_dual", "best_fixed"]
FIXED_BASELINES = ["caa", "actadd", "iti", "rep_surgery", "reft_r1"]


def target_key(target: float) -> str:
    return f"{float(target):g}"


def finite_positive(value, *, min_value: float = 1e-12) -> bool:
    try:
        x = float(value)
    except (TypeError, ValueError):
        return False
    return math.isfinite(x) and x > min_value


def binomial_p_value(wins: int, n: int, p0: float = 0.5) -> float | None:
    if n <= 0:
        return None
    total = 0.0
    for k in range(int(wins), int(n) + 1):
        total += math.comb(int(n), k) * (p0**k) * ((1.0 - p0) ** (int(n) - k))
    return min(1.0, float(total))


def wilcoxon_greater_p_value(values: list[float]) -> float | None:
    """Appendix-G one-sided Wilcoxon test on paired log KL-ratios.

    The alternative is ``median(log(KL_baseline/KL_FishBack)) > 0``.  Testing
    the log-ratio respects the multiplicative effect size and centers the null
    at zero before Benjamini-Hochberg correction.
    """
    arr = np.asarray(
        [float(v) for v in values if math.isfinite(float(v)) and float(v) > 0.0],
        dtype=np.float64,
    )
    if arr.size == 0:
        return None
    diffs = np.log(arr)
    if np.allclose(diffs, 0.0):
        return 1.0
    try:
        from scipy.stats import wilcoxon

        result = wilcoxon(diffs, alternative="greater", zero_method="wilcox")
        p_value = float(result.pvalue)
        return None if not math.isfinite(p_value) else p_value
    except Exception:
        return None


def bh_adjust(p_values: list[float | None]) -> list[float | None]:
    """Benjamini-Hochberg multiplicity correction used in Appendix G."""
    indexed = [(idx, float(p)) for idx, p in enumerate(p_values) if p is not None and math.isfinite(float(p))]
    adjusted: list[float | None] = [None for _ in p_values]
    if not indexed:
        return adjusted
    indexed.sort(key=lambda x: x[1])
    m = len(indexed)
    running = 1.0
    for rank_from_end, (idx, p) in enumerate(reversed(indexed), start=1):
        rank = m - rank_from_end + 1
        running = min(running, p * m / rank)
        adjusted[idx] = min(1.0, float(running))
    return adjusted


def stats(values: list[float]) -> dict:
    arr = np.asarray([float(v) for v in values if math.isfinite(float(v))], dtype=np.float64)
    if arr.size == 0:
        return {
            "n": 0,
            "median": None,
            "mean": None,
            "q25": None,
            "q75": None,
            "min": None,
            "max": None,
            "win_rate": None,
            "win_rate_20pct": None,
            "wins": 0,
            "wins_20pct": 0,
            "binomial_p_value": None,
            "wilcoxon_p_value": None,
            "wilcoxon_test_scale": "log_ratio",
            "bh_corrected_p_value": None,
            "underpowered": True,
        }
    wins = int(np.sum(arr > 1.0))
    wins_20 = int(np.sum(arr > 1.2))
    return {
        "n": int(arr.size),
        "median": float(np.median(arr)),
        "mean": float(np.mean(arr)),
        "q25": float(np.quantile(arr, 0.25)),
        "q75": float(np.quantile(arr, 0.75)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "win_rate": float(wins / arr.size),
        "win_rate_20pct": float(wins_20 / arr.size),
        "wins": wins,
        "wins_20pct": wins_20,
        "binomial_p_value": binomial_p_value(wins, int(arr.size)),
        "wilcoxon_p_value": wilcoxon_greater_p_value(arr.tolist()),
        "wilcoxon_test_scale": "log_ratio",
        "bh_corrected_p_value": None,
        "underpowered": bool(arr.size < 15),
    }


def _get_hit(record: dict, method: str, target: float) -> dict | None:
    hits = record.get("target_hits") or {}
    method_hits = hits.get(method) or {}
    return method_hits.get(target_key(target))


def collect_comparison_samples(records: list[dict], target_pws: Iterable[float]) -> list[dict]:
    samples = []
    for record in records:
        if record.get("status") != "success":
            continue
        concept = record.get("concept")
        layer = record.get("layer")
        context_id = record.get("context_id")
        spectral = record.get("spectral") or {}
        for target in target_pws:
            fisher_hit = _get_hit(record, "fisher_iter", float(target)) or _get_hit(record, "ours", float(target))
            if not fisher_hit or not finite_positive(fisher_hit.get("kl_offtarget")):
                continue
            kl_fisher = float(fisher_hit["kl_offtarget"])

            for baseline in ["euclidean", "caa", "actadd", "iti", "rep_surgery", "reft_r1", "park_dual"]:
                hit = _get_hit(record, baseline, float(target))
                if not hit or not finite_positive(hit.get("kl_offtarget")):
                    continue
                kl_base = float(hit["kl_offtarget"])
                samples.append(
                    {
                        "concept": concept,
                        "layer": int(layer),
                        "context_id": int(context_id),
                        "target_pw": float(target),
                        "baseline": baseline,
                        "kl_baseline": kl_base,
                        "kl_fisher": kl_fisher,
                        "ratio": kl_base / kl_fisher,
                        "condition_number": spectral.get("condition_number"),
                        "effective_rank_over_d": spectral.get("effective_rank_over_d"),
                    }
                )

            fixed_hits = []
            for baseline in FIXED_BASELINES:
                hit = _get_hit(record, baseline, float(target))
                if hit and finite_positive(hit.get("kl_offtarget")):
                    fixed_hits.append((baseline, float(hit["kl_offtarget"])))
            if fixed_hits:
                best_name, best_kl = min(fixed_hits, key=lambda x: x[1])
                samples.append(
                    {
                        "concept": concept,
                        "layer": int(layer),
                        "context_id": int(context_id),
                        "target_pw": float(target),
                        "baseline": "best_fixed",
                        "best_fixed_method": best_name,
                        "kl_baseline": best_kl,
                        "kl_fisher": kl_fisher,
                        "ratio": best_kl / kl_fisher,
                        "condition_number": spectral.get("condition_number"),
                        "effective_rank_over_d": spectral.get("effective_rank_over_d"),
                    }
                )
    return samples


def aggregate_samples(samples: list[dict]) -> list[dict]:
    groups: dict[tuple, list[float]] = defaultdict(list)
    for s in samples:
        keys = [
            ("all", "all", s["target_pw"], s["baseline"]),
            (s["concept"], "all", s["target_pw"], s["baseline"]),
            ("all", s["layer"], s["target_pw"], s["baseline"]),
            (s["concept"], s["layer"], s["target_pw"], s["baseline"]),
        ]
        for key in keys:
            groups[key].append(float(s["ratio"]))

    rows = []
    for (concept, layer, target, baseline), values in sorted(groups.items(), key=lambda x: str(x[0])):
        row = {
            "concept": concept,
            "layer": layer,
            "target_pw": float(target),
            "baseline": baseline,
            "ratio_definition": "KL_baseline_offtarget / KL_FishBack_offtarget",
            **stats(values),
        }
        rows.append(row)
    main_indices = [
        idx
        for idx, row in enumerate(rows)
        if row.get("concept") == "all" and row.get("layer") == "all" and row.get("wilcoxon_p_value") is not None
    ]
    adjusted = bh_adjust([rows[idx].get("wilcoxon_p_value") for idx in main_indices])
    for idx, p_adj in zip(main_indices, adjusted):
        rows[idx]["bh_corrected_p_value"] = p_adj
    return rows


def status_counts(records: list[dict]) -> list[dict]:
    counter = Counter()
    for r in records:
        counter[(r.get("concept", "unknown"), r.get("layer", "unknown"), r.get("status", "unknown"))] += 1
        counter[("all", "all", r.get("status", "unknown"))] += 1
    return [
        {"concept": c, "layer": l, "status": s, "count": int(n)}
        for (c, l, s), n in sorted(counter.items(), key=lambda x: str(x[0]))
    ]


def _calibration_dict(record: dict, name: str) -> dict | None:
    if name == "euclidean":
        return record.get("calibration_euclid") or record.get("calibration")
    if name == "fisher":
        return record.get("calibration_decomposed") or record.get("calibration_fisher")
    if name == "raw_fisher":
        return record.get("calibration_fisher")
    if name == "decomposed":
        return record.get("calibration_decomposed")
    return None


def _selected_step(record: dict, name: str) -> float | None:
    if name == "decomposed":
        value = record.get("calibrated_step_size_fisher")
        if finite_positive(value, min_value=0.0):
            return float(value)
        method_meta = ((record.get("method_meta") or {}).get("fisher_iter") or {})
        value = method_meta.get("eta_decomposed") or method_meta.get("step_size")
        if finite_positive(value, min_value=0.0):
            return float(value)
        calibration = _calibration_dict(record, "decomposed")
        if calibration and calibration.get("success") and finite_positive(calibration.get("selected_step_size"), min_value=0.0):
            return float(calibration["selected_step_size"])
        return None
    top_level_key = f"calibrated_step_size_{'euclid' if name == 'euclidean' else name}"
    value = record.get(top_level_key)
    if finite_positive(value, min_value=0.0):
        return float(value)
    calibration = _calibration_dict(record, name)
    if calibration and calibration.get("success") and finite_positive(calibration.get("selected_step_size"), min_value=0.0):
        return float(calibration["selected_step_size"])
    return None


def _compact_numeric_stats(values: list[float]) -> dict:
    st = stats(values)
    return {k: st[k] for k in ["n", "median", "mean", "q25", "q75", "min", "max"]}


def calibration_summary(records: list[dict]) -> list[dict]:
    buckets: dict[tuple, dict] = defaultdict(
        lambda: {
            "n_records": 0,
            "n_euclid_calibration_success": 0,
            "n_fisher_calibration_attempted": 0,
            "n_fisher_calibration_success": 0,
            "step_euclid": [],
            "step_fisher": [],
            "step_ratio": [],
            "n_decomp_calibration_attempted": 0,
            "n_decomp_calibration_success": 0,
            "step_decomp": [],
            "step_decomp_ratio": [],
        }
    )
    for r in records:
        keys = [
            ("all", "all"),
            (r.get("concept", "unknown"), "all"),
            ("all", r.get("layer", "unknown")),
            (r.get("concept", "unknown"), r.get("layer", "unknown")),
        ]
        euc_cal = _calibration_dict(r, "euclidean")
        fisher_cal = _calibration_dict(r, "fisher")
        decomp_cal = _calibration_dict(r, "decomposed")
        euc_step = _selected_step(r, "euclidean")
        fisher_step = _selected_step(r, "fisher")
        decomp_step = _selected_step(r, "decomposed")
        euc_success = bool(euc_cal and euc_cal.get("success") and euc_step is not None)
        fisher_attempted = fisher_cal is not None
        fisher_success = bool(fisher_cal and fisher_cal.get("success") and fisher_step is not None)
        decomp_attempted = decomp_cal is not None
        decomp_success = bool(decomp_cal and decomp_cal.get("success") and decomp_step is not None)
        for key in keys:
            b = buckets[key]
            b["n_records"] += 1
            if euc_success:
                b["n_euclid_calibration_success"] += 1
                b["step_euclid"].append(float(euc_step))
            if fisher_attempted:
                b["n_fisher_calibration_attempted"] += 1
            if fisher_success:
                b["n_fisher_calibration_success"] += 1
                b["step_fisher"].append(float(fisher_step))
            if euc_step is not None and fisher_step is not None and euc_step > 0:
                b["step_ratio"].append(float(fisher_step) / float(euc_step))
            if decomp_attempted:
                b["n_decomp_calibration_attempted"] += 1
            if decomp_success:
                b["n_decomp_calibration_success"] += 1
                b["step_decomp"].append(float(decomp_step))
            if euc_step is not None and decomp_step is not None and euc_step > 0:
                b["step_decomp_ratio"].append(float(decomp_step) / float(euc_step))

    rows = []
    for (concept, layer), b in sorted(buckets.items(), key=lambda x: str(x[0])):
        denom = b["n_euclid_calibration_success"]
        fisher_rate = None if denom <= 0 else float(b["n_fisher_calibration_success"] / denom)
        step_e = _compact_numeric_stats(b["step_euclid"])
        step_f = _compact_numeric_stats(b["step_fisher"])
        step_r = _compact_numeric_stats(b["step_ratio"])
        step_d = _compact_numeric_stats(b["step_decomp"])
        step_dr = _compact_numeric_stats(b["step_decomp_ratio"])
        decomp_denom = b["n_euclid_calibration_success"]
        decomp_rate = None if decomp_denom <= 0 else float(b["n_decomp_calibration_success"] / decomp_denom)
        rows.append(
            {
                "concept": concept,
                "layer": layer,
                "n_records": int(b["n_records"]),
                "n_euclid_calibration_success": int(b["n_euclid_calibration_success"]),
                "n_fisher_calibration_attempted": int(b["n_fisher_calibration_attempted"]),
                "n_fisher_calibration_success": int(b["n_fisher_calibration_success"]),
                "fisher_calibration_success_rate": fisher_rate,
                "median_step_size_euclid": step_e["median"],
                "median_step_size_fisher": step_f["median"],
                "median_step_size_ratio": step_r["median"],
                "n_decomp_calibration_attempted": int(b["n_decomp_calibration_attempted"]),
                "n_decomp_calibration_success": int(b["n_decomp_calibration_success"]),
                "decomp_calibration_success_rate": decomp_rate,
                "median_eta_decomp": step_d["median"],
                "median_eta_ratio": step_dr["median"],
                "step_size_euclid": step_e,
                "step_size_fisher": step_f,
                "step_size_ratio_fisher_over_euclid": step_r,
                "step_size_decomp": step_d,
                "step_size_ratio_decomp_over_euclid": step_dr,
            }
        )
    return rows


def _method_calibration_entry(record: dict, method: str) -> tuple[bool, bool, float | None]:
    if method == "euclidean":
        cal = _calibration_dict(record, "euclidean")
        step = record.get("calibrated_step_size_euclid")
        attempted = cal is not None
        success = bool(cal and cal.get("success") and finite_positive(step, min_value=0.0))
        return attempted, success, float(step) if success else None
    if method == "fisher_iter":
        cal = _calibration_dict(record, "decomposed") or _calibration_dict(record, "fisher")
        step = record.get("calibrated_step_size_fisher")
        attempted = cal is not None
        success = bool(cal and cal.get("success") and finite_positive(step, min_value=0.0))
        return attempted, success, float(step) if success else None
    fixed = (record.get("calibration_fixed") or {}).get(method)
    fixed_steps = record.get("calibrated_step_size_fixed") or {}
    step = fixed_steps.get(method)
    attempted = fixed is not None
    success = bool(fixed and fixed.get("success") and finite_positive(step, min_value=0.0))
    return attempted, success, float(step) if success else None


def method_calibration_summary(records: list[dict]) -> list[dict]:
    methods = ["euclidean", "caa", "actadd", "iti", "rep_surgery", "reft_r1", "fisher_iter"]
    buckets: dict[tuple, dict] = defaultdict(lambda: {"n_cases": 0, "attempted": 0, "success": 0, "steps": []})
    for record in records:
        if record.get("status") != "success":
            continue
        keys_base = [
            ("all", "all"),
            (record.get("concept", "unknown"), "all"),
            ("all", record.get("layer", "unknown")),
            (record.get("concept", "unknown"), record.get("layer", "unknown")),
        ]
        for method in methods:
            attempted, success, step = _method_calibration_entry(record, method)
            for concept, layer in keys_base:
                b = buckets[(concept, layer, method)]
                b["n_cases"] += 1
                b["attempted"] += int(attempted)
                b["success"] += int(success)
                if step is not None:
                    b["steps"].append(float(step))
    rows = []
    for (concept, layer, method), b in sorted(buckets.items(), key=lambda x: str(x[0])):
        step_stats = _compact_numeric_stats(b["steps"])
        attempted = int(b["attempted"])
        rows.append(
            {
                "concept": concept,
                "layer": layer,
                "method": method,
                "n_cases": int(b["n_cases"]),
                "n_calibration_attempted": attempted,
                "n_calibration_success": int(b["success"]),
                "calibration_success_rate": None if attempted == 0 else float(b["success"] / attempted),
                "median_step_size": step_stats["median"],
                "mean_step_size": step_stats["mean"],
                "q25_step_size": step_stats["q25"],
                "q75_step_size": step_stats["q75"],
                "step_size": step_stats,
            }
        )
    return rows


def spectral_summary(records: list[dict]) -> list[dict]:
    fields = [
        "condition_number",
        "effective_rank",
        "effective_rank_over_d",
        "euclidean_deviation",
        "lambda_max",
        "lambda_min_positive",
    ]
    buckets: dict[tuple, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for r in records:
        if r.get("status") != "success":
            continue
        spec = r.get("spectral") or {}
        for key in [("all", "all"), (r.get("concept"), "all"), ("all", r.get("layer")), (r.get("concept"), r.get("layer"))]:
            for field in fields:
                val = spec.get(field)
                if val is not None and math.isfinite(float(val)):
                    buckets[key][field].append(float(val))
    rows = []
    for (concept, layer), values in sorted(buckets.items(), key=lambda x: str(x[0])):
        row = {"concept": concept, "layer": layer}
        for field in fields:
            row[field] = stats(values.get(field, []))
        rows.append(row)
    return rows


def fisher_path_diagnostics_summary(records: list[dict]) -> list[dict]:
    fields = [
        "mean_concept_efficiency",
        "min_concept_efficiency",
        "degenerate_step_count",
        "degenerate_step_rate",
        "mean_alpha_used",
    ]
    buckets: dict[tuple, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for r in records:
        if r.get("status") != "success":
            continue
        meta = ((r.get("method_meta") or {}).get("fisher_iter") or {})
        if not meta:
            continue
        keys = [
            ("all", "all"),
            (r.get("concept"), "all"),
            ("all", r.get("layer")),
            (r.get("concept"), r.get("layer")),
        ]
        for key in keys:
            for field in fields:
                val = meta.get(field)
                if val is not None and math.isfinite(float(val)):
                    buckets[key][field].append(float(val))
            alpha_range = meta.get("alpha_range")
            if isinstance(alpha_range, list) and len(alpha_range) == 2:
                lo, hi = alpha_range
                if lo is not None and hi is not None and math.isfinite(float(lo)) and math.isfinite(float(hi)):
                    buckets[key]["alpha_min"].append(float(lo))
                    buckets[key]["alpha_max"].append(float(hi))
    rows = []
    for (concept, layer), values in sorted(buckets.items(), key=lambda x: str(x[0])):
        row = {"concept": concept, "layer": layer}
        for field in fields + ["alpha_min", "alpha_max"]:
            row[field] = stats(values.get(field, []))
        rows.append(row)
    return rows


def displacement_summary(records: list[dict]) -> list[dict]:
    buckets: dict[tuple, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for record in records:
        if record.get("status") != "success":
            continue
        for method, path in (record.get("paths") or {}).items():
            if not path:
                continue
            values = []
            for row in path:
                value = row.get("displacement_rel")
                if value is not None and math.isfinite(float(value)):
                    values.append(float(value))
            if not values:
                continue
            keys = [
                ("all", "all", method),
                (record.get("concept"), "all", method),
                ("all", record.get("layer"), method),
                (record.get("concept"), record.get("layer"), method),
            ]
            for key in keys:
                buckets[key]["final_displacement_rel"].append(values[-1])
                buckets[key]["max_displacement_rel"].append(max(values))
                buckets[key]["median_path_displacement_rel"].append(float(np.median(values)))
    rows = []
    for (concept, layer, method), values in sorted(buckets.items(), key=lambda x: str(x[0])):
        rows.append(
            {
                "concept": concept,
                "layer": layer,
                "method": method,
                **{field: _compact_numeric_stats(vals) for field, vals in values.items()},
            }
        )
    return rows


def context_selection_summary(concept_metadata: dict | None) -> list[dict]:
    if not concept_metadata:
        return []
    rows = []
    for concept, meta in sorted(concept_metadata.items()):
        cache_meta = meta.get("context_cache") or {}
        scanned = cache_meta.get("scanned_sequences")
        selected_train_base = cache_meta.get("selected_train_base") or cache_meta.get("n_train_base")
        selected_train_target = cache_meta.get("selected_train_target") or cache_meta.get("n_train_target")
        selected_test_base = cache_meta.get("selected_test_base") or cache_meta.get("n_test_base")
        selected_total = sum(
            int(x)
            for x in [selected_train_base, selected_train_target, selected_test_base]
            if x is not None and str(x).isdigit()
        )
        pass_rate = None
        if scanned is not None:
            try:
                pass_rate = selected_total / float(scanned)
            except Exception:
                pass_rate = None
        rows.append(
            {
                "concept": concept,
                "scanned_sequences": scanned,
                "selected_train_base": selected_train_base,
                "selected_train_target": selected_train_target,
                "selected_test_base": selected_test_base,
                "selected_total": selected_total,
                "selection_pass_rate_lower_bound": pass_rate,
                "selection_rule": cache_meta.get("selection_rule"),
                "context_source": cache_meta.get("context_source"),
            }
        )
    return rows


def target_hit_counts(records: list[dict], target_pws: Iterable[float]) -> list[dict]:
    counter = Counter()
    targets = [float(x) for x in target_pws]
    for r in records:
        if r.get("status") != "success":
            continue
        for method, method_hits in (r.get("target_hits") or {}).items():
            for target in targets:
                if target_key(target) in (method_hits or {}):
                    counter[(r.get("concept"), r.get("layer"), target, method)] += 1
                    counter[("all", "all", target, method)] += 1
    return [
        {"concept": c, "layer": l, "target_pw": float(t), "method": m, "hit_count": int(n)}
        for (c, l, t, m), n in sorted(counter.items(), key=lambda x: str(x[0]))
    ]


def spearman_correlations(samples: list[dict]) -> list[dict]:
    try:
        from scipy.stats import spearmanr
    except Exception:
        return []
    buckets: dict[tuple, list[tuple[float, float]]] = defaultdict(list)
    for s in samples:
        cond = s.get("condition_number")
        ratio = s.get("ratio")
        if cond is None or ratio is None:
            continue
        try:
            cond_f = float(cond)
            ratio_f = float(ratio)
        except (TypeError, ValueError):
            continue
        if not (math.isfinite(cond_f) and math.isfinite(ratio_f)) or cond_f <= 0 or ratio_f <= 0:
            continue
        keys = [
            ("all", "all", s["target_pw"], s["baseline"]),
            (s["concept"], "all", s["target_pw"], s["baseline"]),
            ("all", s["layer"], s["target_pw"], s["baseline"]),
            (s["concept"], s["layer"], s["target_pw"], s["baseline"]),
        ]
        for key in keys:
            buckets[key].append((cond_f, ratio_f))

    rows = []
    for (concept, layer, target, baseline), pairs in sorted(buckets.items(), key=lambda x: str(x[0])):
        xs = np.asarray([p[0] for p in pairs], dtype=np.float64)
        ys = np.asarray([p[1] for p in pairs], dtype=np.float64)
        if xs.size < 3 or np.unique(xs).size < 2 or np.unique(ys).size < 2:
            r = None
            p_value = None
        else:
            result = spearmanr(xs, ys)
            r = None if not math.isfinite(float(result.statistic)) else float(result.statistic)
            p_value = None if not math.isfinite(float(result.pvalue)) else float(result.pvalue)
        rows.append(
            {
                "concept": concept,
                "layer": layer,
                "target_pw": float(target),
                "baseline": baseline,
                "n": int(xs.size),
                "spearman_r_condition_vs_ratio": r,
                "p_value": p_value,
            }
        )
    return rows


def build_summary(records: list[dict], target_pws: Iterable[float], concept_metadata: dict | None = None) -> dict:
    target_pws = [float(x) for x in target_pws]
    samples = collect_comparison_samples(records, target_pws)
    rows = aggregate_samples(samples)
    return {
        "experiment_version": EXPERIMENT_VERSION,
        "n_records": len(records),
        "n_success_records": sum(1 for r in records if r.get("status") == "success"),
        "ratio_definition": "KL_baseline_offtarget / KL_FishBack_offtarget; values > 1 mean FishBack is better.",
        "targets": target_pws,
        "comparison_rows": rows,
        "status_counts": status_counts(records),
        "calibration_summary": calibration_summary(records),
        "method_calibration_summary": method_calibration_summary(records),
        "target_hit_counts": target_hit_counts(records, target_pws),
        "spectral_summary": spectral_summary(records),
        "fisher_path_diagnostics": fisher_path_diagnostics_summary(records),
        "displacement_summary": displacement_summary(records),
        "context_selection_summary": context_selection_summary(concept_metadata),
        "spectral_ratio_spearman": spearman_correlations(samples),
        "raw_comparison_sample_count": len(samples),
    }


def write_summary(summary: dict, json_path: Path, csv_path: Path) -> None:
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    rows = summary.get("comparison_rows") or []
    fields = [
        "concept",
        "layer",
        "target_pw",
        "baseline",
        "n",
        "median",
        "mean",
        "q25",
        "q75",
        "min",
        "max",
        "win_rate",
        "win_rate_20pct",
        "wins",
        "wins_20pct",
        "binomial_p_value",
        "wilcoxon_p_value",
        "wilcoxon_test_scale",
        "bh_corrected_p_value",
        "underpowered",
        "ratio_definition",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in fields})
    calibration_rows = summary.get("calibration_summary") or []
    calibration_csv_path = csv_path.with_name(csv_path.stem.replace("_summary", "_calibration_summary") + csv_path.suffix)
    calibration_fields = [
        "concept",
        "layer",
        "n_records",
        "n_euclid_calibration_success",
        "n_fisher_calibration_attempted",
        "n_fisher_calibration_success",
        "fisher_calibration_success_rate",
        "median_step_size_euclid",
        "median_step_size_fisher",
        "median_step_size_ratio",
        "n_decomp_calibration_attempted",
        "n_decomp_calibration_success",
        "decomp_calibration_success_rate",
        "median_eta_decomp",
        "median_eta_ratio",
    ]
    with calibration_csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=calibration_fields)
        writer.writeheader()
        for row in calibration_rows:
            writer.writerow({field: row.get(field) for field in calibration_fields})
    method_calibration_rows = summary.get("method_calibration_summary") or []
    method_calibration_csv_path = csv_path.with_name(csv_path.stem.replace("_summary", "_method_calibration_summary") + csv_path.suffix)
    method_calibration_fields = [
        "concept",
        "layer",
        "method",
        "n_cases",
        "n_calibration_attempted",
        "n_calibration_success",
        "calibration_success_rate",
        "median_step_size",
        "mean_step_size",
        "q25_step_size",
        "q75_step_size",
    ]
    with method_calibration_csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=method_calibration_fields)
        writer.writeheader()
        for row in method_calibration_rows:
            writer.writerow({field: row.get(field) for field in method_calibration_fields})
    fisher_diag_rows = summary.get("fisher_path_diagnostics") or []
    fisher_diag_csv_path = csv_path.with_name(csv_path.stem.replace("_summary", "_fisher_path_diagnostics") + csv_path.suffix)
    fisher_diag_fields = [
        "concept",
        "layer",
        "mean_concept_efficiency_median",
        "min_concept_efficiency_median",
        "degenerate_step_count_median",
        "degenerate_step_rate_median",
        "mean_alpha_used_median",
        "alpha_min_median",
        "alpha_max_median",
    ]
    with fisher_diag_csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fisher_diag_fields)
        writer.writeheader()
        for row in fisher_diag_rows:
            writer.writerow(
                {
                    "concept": row.get("concept"),
                    "layer": row.get("layer"),
                    "mean_concept_efficiency_median": (row.get("mean_concept_efficiency") or {}).get("median"),
                    "min_concept_efficiency_median": (row.get("min_concept_efficiency") or {}).get("median"),
                    "degenerate_step_count_median": (row.get("degenerate_step_count") or {}).get("median"),
                    "degenerate_step_rate_median": (row.get("degenerate_step_rate") or {}).get("median"),
                    "mean_alpha_used_median": (row.get("mean_alpha_used") or {}).get("median"),
                    "alpha_min_median": (row.get("alpha_min") or {}).get("median"),
                    "alpha_max_median": (row.get("alpha_max") or {}).get("median"),
                }
            )
    displacement_rows = summary.get("displacement_summary") or []
    displacement_csv_path = csv_path.with_name(csv_path.stem.replace("_summary", "_displacement_summary") + csv_path.suffix)
    displacement_fields = [
        "concept",
        "layer",
        "method",
        "final_displacement_rel_median",
        "final_displacement_rel_q25",
        "final_displacement_rel_q75",
        "max_displacement_rel_median",
        "max_displacement_rel_q25",
        "max_displacement_rel_q75",
    ]
    with displacement_csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=displacement_fields)
        writer.writeheader()
        for row in displacement_rows:
            final_stats = row.get("final_displacement_rel") or {}
            max_stats = row.get("max_displacement_rel") or {}
            writer.writerow(
                {
                    "concept": row.get("concept"),
                    "layer": row.get("layer"),
                    "method": row.get("method"),
                    "final_displacement_rel_median": final_stats.get("median"),
                    "final_displacement_rel_q25": final_stats.get("q25"),
                    "final_displacement_rel_q75": final_stats.get("q75"),
                    "max_displacement_rel_median": max_stats.get("median"),
                    "max_displacement_rel_q25": max_stats.get("q25"),
                    "max_displacement_rel_q75": max_stats.get("q75"),
                }
            )
    context_rows = summary.get("context_selection_summary") or []
    context_csv_path = csv_path.with_name(csv_path.stem.replace("_summary", "_context_selection_summary") + csv_path.suffix)
    context_fields = [
        "concept",
        "scanned_sequences",
        "selected_train_base",
        "selected_train_target",
        "selected_test_base",
        "selected_total",
        "selection_pass_rate_lower_bound",
        "selection_rule",
        "context_source",
    ]
    with context_csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=context_fields)
        writer.writeheader()
        for row in context_rows:
            writer.writerow({field: row.get(field) for field in context_fields})
