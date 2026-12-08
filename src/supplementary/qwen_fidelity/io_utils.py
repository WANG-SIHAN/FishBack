"""Fixed inputs, scalar checkpoints and the two reported fidelity summaries."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from statistics import median

from metrics import METRICS

IDS = [2,4,6,7,8,12,14,15,16,20,23,24,29,34,57,58,68,75,81,98]
IDENTITIES = [(2,93,175),(4,214,256),(6,21,256),(7,148,256),(8,42,206),
              (12,76,256),(14,92,256),(15,186,256),(16,61,256),(20,23,201),
              (23,71,256),(24,229,256),(29,42,103),(34,96,256),(57,83,256),
              (58,236,256),(68,134,256),(75,11,256),(81,97,256),(98,124,190)]
PAIRS = {"base": [("base_actual_vs_topk","A","T"), ("base_actual_vs_full","A","B"), ("base_topk_vs_full","T","B")],
         "mid": [("actual_vs_frozen_full","A","B"), ("freeze_H_only","B","C"), ("freeze_J_only","C","D"),
                 ("freeze_G_full","B","D"), ("actual_vs_current_full","A","D")]}
CASE_FIELDS = ("context_id","layer_idx","checkpoint","checkpoint_t","status","failure_reason","position","seq_len",
               "pw","q_norm","alpha","topk_mass_base","q_out_fraction","q_out_rayleigh_over_alpha",
               "prefix_updates","executed_update_index","actual_update_executed","pw_before","pw_after",
               "selected_step_size","calibration_success","grid_rescue_used","euclidean_step_used",
               "path_degenerate_count","early_stopped","e_Jd","cos_Jd","residual_T","residual_B","residual_C","residual_D",
               "fallback_A","fallback_T","fallback_B","fallback_C","fallback_D","J0_seconds","Jt_seconds",
               "calibration_prefix_seconds","dense_reference_seconds","case_total_seconds","peak_allocated_gib")
COMP_FIELDS = ("context_id","checkpoint","checkpoint_t","pair_id","tested_label","reference_label","status",
               "failure_reason","fallback_tested","fallback_reference") + METRICS
TEXT = {"checkpoint","status","failure_reason","pair_id","tested_label","reference_label"}
BOOL = {"actual_update_executed","calibration_success","grid_rescue_used","euclidean_step_used","early_stopped",
        "fallback_A","fallback_T","fallback_B","fallback_C","fallback_D","fallback_tested","fallback_reference"}
INT = {"context_id","layer_idx","checkpoint_t","position","seq_len","prefix_updates","executed_update_index","path_degenerate_count"}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def atomic_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def load_inputs(contexts_path, protocol_path):
    archived = read_json(contexts_path)
    cases = archived["cases"]
    if archived.get("source_ids") != IDS or archived.get("source_array") != "test_base":
        raise ValueError("Expected the fixed twenty test_base indices")
    if [(c["context_id"], c["position"], len(c["input_ids"])) for c in cases] != IDENTITIES:
        raise ValueError("Context identity/position/length mismatch")
    if any(c["seq_len"] != len(c["input_ids"]) or not all(type(t) is int and t >= 0 for t in c["input_ids"]) for c in cases):
        raise ValueError("Invalid complete input_ids")
    protocol = read_json(protocol_path)
    if (protocol.get("version"), protocol.get("model_repo"), protocol.get("concept"), protocol.get("layer_idx")) != ("qwen_fidelity_protocol_v1", "Qwen/Qwen3-8B", "verb_third", 18):
        raise ValueError("Expected the Qwen3-8B layer-18 fidelity protocol")
    expected = [{"context_id": i, "position": p, "seq_len": n} for i, p, n in IDENTITIES]
    if protocol.get("ids") != IDS or protocol.get("identities") != expected:
        raise ValueError("Protocol cohort differs")
    token_pairs = protocol["token_pairs"]
    if len(token_pairs) != 100 or any(len(pair) != 2 or any(type(t) is not int or t < 0 for t in pair) for pair in token_pairs):
        raise ValueError("Expected the fixed 100 valid token pairs")
    groups = protocol["groups"]
    grouped = {}
    for a, b in token_pairs:
        grouped.setdefault(b, set()).add(a)
    if [(g["group_id"], g["base_token_ids"], g["target_token_ids"]) for g in groups] != [(i, sorted(a), [b]) for i, (b, a) in enumerate(grouped.items())]:
        raise ValueError("Protocol concept grouping differs")
    return cases, protocol, groups


def blank_case(case):
    rows, comparisons = [], []
    for checkpoint in ("base","mid"):
        row = dict.fromkeys(CASE_FIELDS)
        row.update(context_id=case["context_id"], layer_idx=18, checkpoint=checkpoint,
                   checkpoint_t=0 if checkpoint == "base" else None, position=case["position"], seq_len=case["seq_len"],
                   status="not_evaluated", failure_reason="case_not_attempted")
        rows.append(row)
        for pair,a,b in PAIRS[checkpoint]:
            comp = dict.fromkeys(COMP_FIELDS)
            comp.update(context_id=case["context_id"], checkpoint=checkpoint, checkpoint_t=row["checkpoint_t"],
                        pair_id=pair, tested_label=a, reference_label=b, status="not_evaluated", failure_reason="case_not_attempted")
            comparisons.append(comp)
    return rows, comparisons


def write_csv(path, rows, fields):
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: str(v).lower() if type(v) is bool else v for k,v in row.items()})
    temporary.replace(path)


def load_csv(path, fields):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames) != fields:
            raise ValueError("Resume schema differs")
        rows = list(reader)
    for row in rows:
        for key,value in row.items():
            if key in TEXT:
                continue
            if value == "":
                row[key] = None
            elif key in BOOL:
                if value not in {"true","false"}:
                    raise ValueError("Malformed boolean")
                row[key] = value == "true"
            else:
                row[key] = int(value) if key in INT else float(value)
                if not math.isfinite(row[key]):
                    raise ValueError("Nonfinite checkpoint scalar")
    return rows


def fmt(x):
    return "NA" if x is None else f"{x:.6g}"


def summary(rows, comparisons, config):
    lines = ["Qwen3-8B full-metric fidelity", f"Status: {config.get('status', 'unknown')}",
             f"Contexts attempted: {len(config.get('completed_ids', []))}/20"]
    for label, checkpoint, pair, metric in [
        ("Initial inverse-direction cosine", "base", "base_actual_vs_full", "cos_r"),
        ("Current-metric local quadratic-cost ratio", "mid", "actual_vs_current_full", "local_total_cost_ratio_d"),
    ]:
        values = [r[metric] for r in comparisons if r["checkpoint"] == checkpoint and r["pair_id"] == pair
                  and r["status"] in {"success", "partial_metrics"} and r[metric] is not None]
        value = fmt(median(values)) if values else "NA"
        lines.append(f"{label}: n={len(values)}, median={value}")
    return "\n".join(lines) + "\n"





def save_outputs(directory, rows, comparisons, config):
    directory.mkdir(parents=True, exist_ok=True)
    write_csv(directory / "case_results.csv", rows, CASE_FIELDS)
    write_csv(directory / "comparison_results.csv", comparisons, COMP_FIELDS)
    # Config completed_ids is the commit marker. On interruption before it is
    # replaced, the uncommitted case is reset and recomputed on resume.
    atomic_json(directory / "run_config.json", config)
    (directory / "summary.txt").write_text(summary(rows, comparisons, config), encoding="utf-8")
