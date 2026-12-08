from __future__ import annotations

import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

import numpy as np

from config import EXPERIMENT_VERSION


BASELINE_METHODS = ["euclidean", "caa", "actadd", "iti", "rep_surgery", "reft_r1", "best_fixed"]
FIXED_BASELINES = ["caa", "actadd", "iti", "rep_surgery", "reft_r1"]


def target_key(target: float) -> str:
    return f"{float(target):g}"


def finite_positive(value, *, min_value: float = 1e-12) -> bool:
    try:
        x = float(value)
    except (TypeError, ValueError):
        return False
    return math.isfinite(x) and x > min_value


def finite_nonnegative(value) -> bool:
    try:
        x = float(value)
    except (TypeError, ValueError):
        return False
    return math.isfinite(x) and x >= 0.0


def binomial_p_value(wins: int, n: int, p0: float = 0.5) -> float | None:
    if n <= 0:
        return None
    total = 0.0
    for k in range(int(wins), int(n) + 1):
        total += math.comb(int(n), k) * (p0**k) * ((1.0 - p0) ** (int(n) - k))
    return min(1.0, float(total))


def _safe_wilcoxon_greater(diffs: np.ndarray) -> float | None:
    if diffs.size == 0:
        return None
    if np.allclose(diffs, 0.0):
        return 1.0
    try:
        from scipy.stats import wilcoxon

        p_value = float(wilcoxon(diffs, alternative="greater", zero_method="wilcox").pvalue)
        return p_value if math.isfinite(p_value) else None
    except Exception:
        return None


def wilcoxon_log_ratio_greater_p_value(values: list[float]) -> float | None:
    """One-sided Wilcoxon signed-rank test on log-ratio.

    The tested null is median(log(KL_baseline/KL_ours)) <= 0, with the
    one-sided alternative median log-ratio > 0. This is the primary paper
    statistic because KL ratios are multiplicative effect sizes [Appendix G].
    """
    arr = np.asarray(
        [float(v) for v in values if math.isfinite(float(v)) and float(v) > 0.0],
        dtype=np.float64,
    )
    if arr.size == 0:
        return None
    return _safe_wilcoxon_greater(np.log(arr))


def wilcoxon_raw_ratio_legacy_p_value(values: list[float]) -> float | None:
    """Legacy reference only: Wilcoxon on raw ratio minus 1."""
    arr = np.asarray([float(v) for v in values if math.isfinite(float(v))], dtype=np.float64)
    if arr.size == 0:
        return None
    return _safe_wilcoxon_greater(arr - 1.0)


def bh_adjust(p_values: list[float | None]) -> list[float | None]:
    """Benjamini-Hochberg correction within the Appendix-G test family."""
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
            "wilcoxon_raw_ratio_legacy_p_value": None,
            "log_ratio_median": None,
            "log_ratio_mean": None,
            "geometric_mean_ratio": None,
            "bh_corrected_p_value": None,
            "underpowered": True,
        }
    positive = arr[arr > 0.0]
    log_values = np.log(positive) if positive.size else np.asarray([], dtype=np.float64)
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
        "wilcoxon_p_value": wilcoxon_log_ratio_greater_p_value(arr.tolist()),
        "wilcoxon_test_scale": "log_ratio",
        "wilcoxon_raw_ratio_legacy_p_value": wilcoxon_raw_ratio_legacy_p_value(arr.tolist()),
        "log_ratio_median": float(np.median(log_values)) if log_values.size else None,
        "log_ratio_mean": float(np.mean(log_values)) if log_values.size else None,
        "geometric_mean_ratio": float(np.exp(np.mean(log_values))) if log_values.size else None,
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
        model = record.get("model_key") or record.get("model")
        concept = record.get("concept")
        layer = record.get("layer")
        context_id = record.get("context_id")
        spectral = record.get("spectral") or {}
        for target in target_pws:
            ours_hit = _get_hit(record, "ours", float(target)) or _get_hit(record, "fisher_iter", float(target))
            if not ours_hit or not finite_positive(ours_hit.get("kl_offtarget")):
                continue
            kl_ours = float(ours_hit["kl_offtarget"])
            for baseline in ["euclidean", "caa", "actadd", "iti", "rep_surgery", "reft_r1"]:
                hit = _get_hit(record, baseline, float(target))
                if not hit or not finite_positive(hit.get("kl_offtarget")):
                    continue
                kl_base = float(hit["kl_offtarget"])
                samples.append(
                    {
                        "model": model,
                        "concept": concept,
                        "layer": int(layer),
                        "context_id": int(context_id),
                        "target_pw": float(target),
                        "baseline": baseline,
                        "kl_baseline": kl_base,
                        "kl_ours": kl_ours,
                        "ratio": kl_base / kl_ours,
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
                        "model": model,
                        "concept": concept,
                        "layer": int(layer),
                        "context_id": int(context_id),
                        "target_pw": float(target),
                        "baseline": "best_fixed",
                        "best_fixed_method": best_name,
                        "kl_baseline": best_kl,
                        "kl_ours": kl_ours,
                        "ratio": best_kl / kl_ours,
                        "condition_number": spectral.get("condition_number"),
                        "effective_rank_over_d": spectral.get("effective_rank_over_d"),
                    }
                )
    return samples


def aggregate_samples(samples: list[dict]) -> list[dict]:
    groups: dict[tuple, list[float]] = defaultdict(list)
    for s in samples:
        keys = [
            ("all", "all", "all", s["target_pw"], s["baseline"]),
            (s["model"], "all", "all", s["target_pw"], s["baseline"]),
            (s["model"], s["concept"], "all", s["target_pw"], s["baseline"]),
            (s["model"], "all", s["layer"], s["target_pw"], s["baseline"]),
            (s["model"], s["concept"], s["layer"], s["target_pw"], s["baseline"]),
        ]
        for key in keys:
            groups[key].append(float(s["ratio"]))
    rows = []
    for (model, concept, layer, target, baseline), values in sorted(groups.items(), key=lambda x: str(x[0])):
        row = {
            "model": model,
            "concept": concept,
            "layer": layer,
            "target_pw": float(target),
            "baseline": baseline,
            "ratio_definition": "KL_baseline_offtarget / KL_ours_offtarget",
            "wilcoxon_definition": "one-sided Wilcoxon signed-rank on log(KL_baseline/KL_ours), H1: median log-ratio > 0",
            **stats(values),
        }
        rows.append(row)
    # Correct the full baseline x target family within every aggregate scope
    # (model, concept, layer), rather than only the pooled-all row.
    by_scope: dict[tuple, list[int]] = defaultdict(list)
    for idx, row in enumerate(rows):
        if row.get("wilcoxon_p_value") is not None:
            by_scope[(row.get("model"), row.get("concept"), row.get("layer"))].append(idx)
    for indices in by_scope.values():
        adjusted = bh_adjust([rows[idx].get("wilcoxon_p_value") for idx in indices])
        for idx, p_adj in zip(indices, adjusted):
            rows[idx]["bh_corrected_p_value"] = p_adj
    return rows


def status_counts(records: list[dict]) -> list[dict]:
    counter = Counter()
    for r in records:
        counter[(r.get("model_key", "unknown"), r.get("concept", "unknown"), r.get("layer", "unknown"), r.get("status", "unknown"))] += 1
        counter[("all", "all", "all", r.get("status", "unknown"))] += 1
    return [
        {"model": m, "concept": c, "layer": l, "status": s, "count": int(n)}
        for (m, c, l, s), n in sorted(counter.items(), key=lambda x: str(x[0]))
    ]


def _compact_numeric_stats(values: list[float]) -> dict:
    st = stats(values)
    return {k: st[k] for k in ["n", "median", "mean", "q25", "q75", "min", "max"]}


def method_calibration_summary(records: list[dict]) -> list[dict]:
    methods = ["euclidean", "caa", "actadd", "iti", "rep_surgery", "reft_r1", "ours"]
    buckets: dict[tuple, dict] = defaultdict(lambda: {"n_cases": 0, "attempted": 0, "success": 0, "steps": []})
    for record in records:
        if record.get("status") != "success":
            continue
        keys_base = [
            ("all", "all", "all"),
            (record.get("model_key", "unknown"), "all", "all"),
            (record.get("model_key", "unknown"), record.get("concept", "unknown"), "all"),
            (record.get("model_key", "unknown"), record.get("concept", "unknown"), record.get("layer", "unknown")),
        ]
        calibrations = record.get("calibrations") or {}
        for method in methods:
            cal = calibrations.get(method)
            step = cal.get("selected_step_size") if isinstance(cal, dict) else None
            attempted = cal is not None
            success = bool(cal and cal.get("success") and finite_positive(step, min_value=0.0))
            for model, concept, layer in keys_base:
                b = buckets[(model, concept, layer, method)]
                b["n_cases"] += 1
                b["attempted"] += int(attempted)
                b["success"] += int(success)
                if success:
                    b["steps"].append(float(step))
    rows = []
    for (model, concept, layer, method), b in sorted(buckets.items(), key=lambda x: str(x[0])):
        step_stats = _compact_numeric_stats(b["steps"])
        attempted = int(b["attempted"])
        rows.append(
            {
                "model": model,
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
                    counter[(r.get("model_key"), r.get("concept"), r.get("layer"), target, method)] += 1
                    counter[("all", "all", "all", target, method)] += 1
    return [
        {"model": m, "concept": c, "layer": l, "target_pw": float(t), "method": method, "hit_count": int(n)}
        for (m, c, l, t, method), n in sorted(counter.items(), key=lambda x: str(x[0]))
    ]


def _ours_hit(record: dict, target: float) -> dict | None:
    return _get_hit(record, "ours", target) or _get_hit(record, "fisher_iter", target)


def _hit_reachable(hit: dict | None) -> bool:
    if not isinstance(hit, dict):
        return False
    if "target_pw" in hit or "concept_prob" in hit:
        return True
    value = hit.get("kl_offtarget")
    try:
        return value is not None and math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _pw_init(record: dict) -> float | None:
    value = record.get("pw_init")
    if value is None:
        value = (record.get("initial") or {}).get("concept_prob")
    try:
        x = float(value)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def absolute_kl_summary(records: list[dict], target_pws: Iterable[float]) -> list[dict]:
    buckets: dict[tuple, dict[str, list[float]]] = defaultdict(lambda: {"ours": [], "euclidean": []})
    for record in records:
        if record.get("status") != "success":
            continue
        model = record.get("model_key") or record.get("model") or "unknown"
        concept = record.get("concept", "unknown")
        layer = record.get("layer", "unknown")
        keys_base = [
            ("all", "all", "all"),
            (model, "all", "all"),
            (model, concept, "all"),
            (model, "all", layer),
            (model, concept, layer),
        ]
        for target in target_pws:
            ours_hit = _ours_hit(record, float(target))
            euc_hit = _get_hit(record, "euclidean", float(target))
            ours_kl = None if not ours_hit else ours_hit.get("kl_offtarget")
            euc_kl = None if not euc_hit else euc_hit.get("kl_offtarget")
            for key_base in keys_base:
                key = (*key_base, float(target))
                if finite_nonnegative(ours_kl):
                    buckets[key]["ours"].append(float(ours_kl))
                if finite_nonnegative(euc_kl):
                    buckets[key]["euclidean"].append(float(euc_kl))

    rows = []
    for (model, concept, layer, target), values in sorted(buckets.items(), key=lambda x: str(x[0])):
        ours_stats = _compact_numeric_stats(values.get("ours", []))
        euc_stats = _compact_numeric_stats(values.get("euclidean", []))
        median_ratio = None
        if finite_positive(ours_stats.get("median"), min_value=0.0) and finite_positive(euc_stats.get("median"), min_value=0.0):
            denom = float(ours_stats["median"])
            median_ratio = None if denom <= 0.0 else float(euc_stats["median"] / denom)
        rows.append(
            {
                "model": model,
                "concept": concept,
                "layer": layer,
                "target_pw": float(target),
                "n_ours": ours_stats["n"],
                "kl_ours_median": ours_stats["median"],
                "kl_ours_mean": ours_stats["mean"],
                "kl_ours_q25": ours_stats["q25"],
                "kl_ours_q75": ours_stats["q75"],
                "n_euclidean": euc_stats["n"],
                "kl_euclidean_median": euc_stats["median"],
                "kl_euclidean_mean": euc_stats["mean"],
                "kl_euclidean_q25": euc_stats["q25"],
                "kl_euclidean_q75": euc_stats["q75"],
                "median_kl_ratio_euclidean_over_ours": median_ratio,
            }
        )
    return rows


def reachability_summary(records: list[dict], target_pws: Iterable[float]) -> list[dict]:
    buckets: dict[tuple, dict] = defaultdict(lambda: {"n": 0, "pw_init": []})
    totals: Counter = Counter()
    for record in records:
        if record.get("status") != "success":
            continue
        model = record.get("model_key") or record.get("model") or "unknown"
        concept = record.get("concept", "unknown")
        layer = record.get("layer", "unknown")
        pw = _pw_init(record)
        keys_base = [
            ("all", "all", "all"),
            (model, "all", "all"),
            (model, concept, "all"),
            (model, "all", layer),
            (model, concept, layer),
        ]
        for target in target_pws:
            ours_ok = _hit_reachable(_ours_hit(record, float(target)))
            euc_ok = _hit_reachable(_get_hit(record, "euclidean", float(target)))
            if ours_ok and euc_ok:
                group = "both_reachable"
            elif ours_ok and not euc_ok:
                group = "only_ours_reachable"
            elif euc_ok and not ours_ok:
                group = "only_euclidean_reachable"
            else:
                group = "neither_reachable"
            for key_base in keys_base:
                total_key = (*key_base, float(target))
                totals[total_key] += 1
                key = (*total_key, group)
                buckets[key]["n"] += 1
                if pw is not None:
                    buckets[key]["pw_init"].append(float(pw))

    rows = []
    for (model, concept, layer, target, group), values in sorted(buckets.items(), key=lambda x: str(x[0])):
        total = int(totals[(model, concept, layer, target)])
        pw_stats = _compact_numeric_stats(values["pw_init"])
        n = int(values["n"])
        rows.append(
            {
                "model": model,
                "concept": concept,
                "layer": layer,
                "target_pw": float(target),
                "reachability_group": group,
                "n": n,
                "n_total_cases": total,
                "share": None if total <= 0 else float(n / total),
                "pw_init_median": pw_stats["median"],
                "pw_init_mean": pw_stats["mean"],
                "pw_init_q25": pw_stats["q25"],
                "pw_init_q75": pw_stats["q75"],
            }
        )
    return rows


def spectral_summary(records: list[dict]) -> list[dict]:
    fields = ["condition_number", "effective_rank", "effective_rank_over_d", "euclidean_deviation", "lambda_max", "lambda_min_positive"]
    buckets: dict[tuple, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for r in records:
        if r.get("status") != "success":
            continue
        spec = r.get("spectral") or {}
        keys = [
            ("all", "all", "all"),
            (r.get("model_key"), "all", "all"),
            (r.get("model_key"), r.get("concept"), "all"),
            (r.get("model_key"), r.get("concept"), r.get("layer")),
        ]
        for key in keys:
            for field in fields:
                val = spec.get(field)
                if val is not None and math.isfinite(float(val)):
                    buckets[key][field].append(float(val))
    rows = []
    for (model, concept, layer), values in sorted(buckets.items(), key=lambda x: str(x[0])):
        row = {"model": model, "concept": concept, "layer": layer}
        for field in fields:
            row[field] = stats(values.get(field, []))
        rows.append(row)
    return rows


ALIGNMENT_FIELDS = [
    "Jq_Hz_alignment",
    "HJq_over_Jq",
    "qT_G_q",
    "random_median_vGv",
    "concept_over_random",
    "q_in_G_top_projection",
    "q_norm",
    "Jq_norm",
]


def alignment_summary(records: list[dict]) -> list[dict]:
    buckets: dict[tuple, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for r in records:
        if r.get("status") != "success":
            continue
        alignment = r.get("alignment") or {}
        keys = [
            ("all", "all", "all"),
            (r.get("model_key"), "all", "all"),
            (r.get("model_key"), r.get("concept"), "all"),
            (r.get("model_key"), r.get("concept"), r.get("layer")),
            (r.get("model_key"), "all", r.get("layer")),
        ]
        for key in keys:
            for field in ALIGNMENT_FIELDS:
                value = alignment.get(field)
                if value is not None and math.isfinite(float(value)):
                    buckets[key][field].append(float(value))
    rows = []
    for (model, concept, layer), values in sorted(buckets.items(), key=lambda x: str(x[0])):
        row = {"model": model, "concept": concept, "layer": layer}
        for field in ALIGNMENT_FIELDS:
            st = _compact_numeric_stats(values.get(field, []))
            for stat_name, stat_value in st.items():
                row[f"{field}_{stat_name}"] = stat_value
        rows.append(row)
    return rows


def _rankdata(values: list[float]) -> list[float]:
    indexed = sorted((float(v), idx) for idx, v in enumerate(values))
    ranks = [0.0] * len(indexed)
    i = 0
    while i < len(indexed):
        j = i
        while j + 1 < len(indexed) and indexed[j + 1][0] == indexed[i][0]:
            j += 1
        avg = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[indexed[k][1]] = avg
        i = j + 1
    return ranks


def _pearson(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) != len(ys) or len(xs) < 2:
        return None
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    vx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    vy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if vx <= 0.0 or vy <= 0.0:
        return None
    return float(sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / (vx * vy))


def _spearman(xs: list[float], ys: list[float]) -> dict:
    pairs = [(float(x), float(y)) for x, y in zip(xs, ys) if math.isfinite(float(x)) and math.isfinite(float(y))]
    if len(pairs) < 3:
        return {"n": len(pairs), "rho": None, "p_value": None}
    x_vals, y_vals = zip(*pairs)
    rho = _pearson(_rankdata(list(x_vals)), _rankdata(list(y_vals)))
    p_value = None
    try:
        from scipy.stats import spearmanr

        res = spearmanr(x_vals, y_vals)
        rho = None if math.isnan(float(res.statistic)) else float(res.statistic)
        p_value = None if math.isnan(float(res.pvalue)) else float(res.pvalue)
    except Exception:
        pass
    return {"n": len(pairs), "rho": rho, "p_value": p_value}


def alignment_kl_correlations(records: list[dict], target_pws: Iterable[float]) -> list[dict]:
    targets = [float(x) for x in target_pws]
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in records:
        if r.get("status") != "success":
            continue
        for key in [
            ("all", "all", "all"),
            (r.get("model_key"), "all", "all"),
            (r.get("model_key"), r.get("concept"), "all"),
            (r.get("model_key"), "all", r.get("layer")),
            (r.get("model_key"), r.get("concept"), r.get("layer")),
        ]:
            groups[key].append(r)
    rows = []
    for (model, concept, layer), rs in sorted(groups.items(), key=lambda x: str(x[0])):
        for target in targets:
            key_t = target_key(target)
            ratios = []
            align_values: dict[str, list[float]] = {field: [] for field in ALIGNMENT_FIELDS}
            for r in rs:
                fisher_kl = (r.get("kl_offtarget_fisher") or {}).get(key_t)
                euc_kl = (r.get("kl_offtarget_euclidean") or {}).get(key_t)
                if not finite_positive(fisher_kl) or not finite_positive(euc_kl):
                    continue
                ratio = float(euc_kl) / float(fisher_kl)
                alignment = r.get("alignment") or {}
                for field in ALIGNMENT_FIELDS:
                    value = alignment.get(field)
                    if value is not None and math.isfinite(float(value)):
                        align_values[field].append(float(value))
                    else:
                        align_values[field].append(float("nan"))
                ratios.append(ratio)
            for field in ALIGNMENT_FIELDS:
                corr = _spearman(align_values[field], ratios)
                rows.append(
                    {
                        "model": model,
                        "concept": concept,
                        "layer": layer,
                        "target_pw": float(target),
                        "alignment_metric": field,
                        "kl_ratio_definition": "KL_euclidean_offtarget / KL_ours_offtarget",
                        "n": corr["n"],
                        "spearman_rho": corr["rho"],
                        "spearman_p_value": corr["p_value"],
                    }
                )
    return rows


def build_summary(records: list[dict], target_pws: Iterable[float], concept_metadata: dict | None = None) -> dict:
    target_pws = [float(x) for x in target_pws]
    samples = collect_comparison_samples(records, target_pws)
    return {
        "experiment_version": EXPERIMENT_VERSION,
        "n_records": len(records),
        "n_success_records": sum(1 for r in records if r.get("status") == "success"),
        "ratio_definition": "KL_baseline_offtarget / KL_ours_offtarget; values > 1 mean our decomposed Fisher method is better.",
        "wilcoxon_definition": "Primary p-value is one-sided Wilcoxon signed-rank on log-ratio against 0.",
        "wilcoxon_test_scale": "log_ratio",
        "targets": target_pws,
        "comparison_rows": aggregate_samples(samples),
        "status_counts": status_counts(records),
        "method_calibration_summary": method_calibration_summary(records),
        "target_hit_counts": target_hit_counts(records, target_pws),
        "absolute_kl_summary": absolute_kl_summary(records, target_pws),
        "reachability_summary": reachability_summary(records, target_pws),
        "spectral_summary": spectral_summary(records),
        "alignment_summary": alignment_summary(records),
        "alignment_kl_correlations": alignment_kl_correlations(records, target_pws),
        "concept_metadata": concept_metadata or {},
        "raw_comparison_sample_count": len(samples),
    }


def write_summary(summary: dict, json_path: Path, csv_path: Path) -> None:
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    rows = summary.get("comparison_rows") or []
    fields = [
        "model",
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
        "wilcoxon_raw_ratio_legacy_p_value",
        "bh_corrected_p_value",
        "log_ratio_median",
        "log_ratio_mean",
        "geometric_mean_ratio",
        "underpowered",
        "ratio_definition",
        "wilcoxon_definition",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in fields})

    method_rows = summary.get("method_calibration_summary") or []
    method_csv = csv_path.with_name(csv_path.stem.replace("_summary", "_method_calibration_summary") + csv_path.suffix)
    method_fields = [
        "model",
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
    with method_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=method_fields)
        writer.writeheader()
        for row in method_rows:
            writer.writerow({field: row.get(field) for field in method_fields})

    absolute_rows = summary.get("absolute_kl_summary") or []
    absolute_csv = csv_path.with_name(csv_path.stem.replace("_summary", "_absolute_kl_summary") + csv_path.suffix)
    absolute_fields = [
        "model",
        "concept",
        "layer",
        "target_pw",
        "n_ours",
        "kl_ours_median",
        "kl_ours_mean",
        "kl_ours_q25",
        "kl_ours_q75",
        "n_euclidean",
        "kl_euclidean_median",
        "kl_euclidean_mean",
        "kl_euclidean_q25",
        "kl_euclidean_q75",
        "median_kl_ratio_euclidean_over_ours",
    ]
    with absolute_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=absolute_fields)
        writer.writeheader()
        for row in absolute_rows:
            writer.writerow({field: row.get(field) for field in absolute_fields})

    reachability_rows = summary.get("reachability_summary") or []
    reachability_csv = csv_path.with_name(csv_path.stem.replace("_summary", "_reachability_summary") + csv_path.suffix)
    reachability_fields = [
        "model",
        "concept",
        "layer",
        "target_pw",
        "reachability_group",
        "n",
        "n_total_cases",
        "share",
        "pw_init_median",
        "pw_init_mean",
        "pw_init_q25",
        "pw_init_q75",
    ]
    with reachability_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=reachability_fields)
        writer.writeheader()
        for row in reachability_rows:
            writer.writerow({field: row.get(field) for field in reachability_fields})

    alignment_rows = summary.get("alignment_summary") or []
    alignment_csv = csv_path.with_name(csv_path.stem.replace("_summary", "_alignment_summary") + csv_path.suffix)
    alignment_fields = ["model", "concept", "layer"]
    for field in ALIGNMENT_FIELDS:
        for stat_name in ["n", "median", "mean", "q25", "q75", "min", "max"]:
            alignment_fields.append(f"{field}_{stat_name}")
    with alignment_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=alignment_fields)
        writer.writeheader()
        for row in alignment_rows:
            writer.writerow({field: row.get(field) for field in alignment_fields})

    corr_rows = summary.get("alignment_kl_correlations") or []
    corr_csv = csv_path.with_name(csv_path.stem.replace("_summary", "_alignment_kl_correlations") + csv_path.suffix)
    corr_fields = [
        "model",
        "concept",
        "layer",
        "target_pw",
        "alignment_metric",
        "kl_ratio_definition",
        "n",
        "spearman_rho",
        "spearman_p_value",
    ]
    with corr_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=corr_fields)
        writer.writeheader()
        for row in corr_rows:
            writer.writerow({field: row.get(field) for field in corr_fields})
