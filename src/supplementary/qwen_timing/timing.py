"""Continuous synchronized timing; checkpoints contain only small scalar records."""

from __future__ import annotations

import csv
import math
import time
import traceback
from collections import Counter
from pathlib import Path
from statistics import median

import torch

from timing_data import TARGETS, save_json

STAGES = ("setup_s", "calibration_s", "trajectory_s", "crossing_s")
FIELDS = ("model", "layer", "context_id", "seq_len", "position", "method", "run_order", *STAGES, "total_s",
          "status", "n_targets_reached", "max_abs_target_error", "selected_step_size", "trajectory_steps", "fallback_used",
          "fisher_calibration_s", "euclidean_fallback_s", "euclidean_fallback_called", "euclidean_step_used",
          "grid_rescue_used", "n_rescue_candidates", "sign_policy")


class StageTimer:
    def __init__(self, device, *, synchronize=None, clock=time.perf_counter):
        self.sync = synchronize or (lambda: torch.cuda.synchronize(device))
        self.clock = clock
        self.sync()
        self.start = self.previous = clock()
        self.values, self.index = dict.fromkeys(STAGES, 0.), 0

    def mark(self, stage):
        if stage != STAGES[self.index]:
            raise ValueError("Timing phases must be ordered and contiguous")
        self.sync()
        now = self.clock()
        self.values[stage], self.previous = now-self.previous, now
        self.index += 1

    def stop_on_failure(self):
        try:
            self.sync()
        finally:
            now = self.clock()
            if self.index < 4:
                self.values[STAGES[self.index]] = now-self.previous
            self.previous = now

    def result(self):
        return {**self.values, "total_s": self.previous-self.start}


def measure(backend, case, method, order):
    row = dict.fromkeys(FIELDS)
    row.update(model=backend.key, layer=18, context_id=case["context_id"], seq_len=case["seq_len"], position=case["position"],
               method=method, run_order=order, status="incomplete", n_targets_reached=0, trajectory_steps=0,
               fallback_used=False, euclidean_fallback_called=False, euclidean_step_used=False,
               grid_rescue_used=False, n_rescue_candidates=0,
               sign_policy=backend.sign_policy if method == "CAA" else "analytic_fisher; legacy_eps_euclidean_if_needed")
    state, path, hits, meta = None, [], {}, {}
    timer = StageTimer(backend.device)
    try:
        state = backend.setup(case, method)
        timer.mark("setup_s")
        ok = backend.calibrate(state, method)
        timer.mark("calibration_s")
        if ok:
            path, meta = backend.trajectory(state, method)
        timer.mark("trajectory_s")
        hits = backend.crossings(state, path) if ok else {}
        timer.mark("crossing_s")
        errors = [abs(float(hits[f"{t:g}"]["concept_prob"])-t) for t in TARGETS if f"{t:g}" in hits]
        row["n_targets_reached"] = sum(math.isfinite(e) and e <= 1e-3 for e in errors)
        row["max_abs_target_error"] = max(errors) if errors and all(math.isfinite(e) for e in errors) else None
        row["trajectory_steps"] = max(0, len(path)-1)
        row["status"] = ("complete" if row["n_targets_reached"] == 4 else "incomplete_targets" if ok
                         else "calibration_failed: "+str(state.get("calibration", {}).get("failure_reason", "unavailable")))
    except Exception as exc:
        phase = STAGES[min(timer.index, 3)]
        if timer.index < 4:
            try:
                timer.stop_on_failure()
            except Exception:
                pass
        row["status"] = f"failed_{phase}: {type(exc).__name__}: {' '.join(str(exc).split())[:240]}"
        if phase == "trajectory_s":
            row["trajectory_steps"] = None
        if phase == "crossing_s":
            row["n_targets_reached"] = None
        traceback.print_exception(type(exc), exc, exc.__traceback__)
    row.update(timer.result())
    state = state or {}
    calibrations = state.get("calibrations", {})
    row.update(selected_step_size=state.get("step_size"),
               fallback_used=bool(state.get("fallback_used") or state.get("direction_fallback") or meta.get("degenerate_step_count", 0)),
               grid_rescue_used=any(c.get("grid_rescue_used", False) for c in calibrations.values()),
               n_rescue_candidates=sum(c.get("n_rescue_candidates", 0) for c in calibrations.values()))
    if method == "FishBack":
        for name in ("fisher_calibration_s", "euclidean_fallback_s", "euclidean_fallback_called", "euclidean_step_used"):
            row[name] = state.get(name, 0. if name.endswith("_s") else False)
    targets = state.get("crossing_diagnostics", {f"{t:g}": dict(target_pw=t, status="not_evaluated") for t in TARGETS})
    details = dict(row=row, calibrations=calibrations, target_hits=hits, target_diagnostics=targets)
    return details


def is_complete(row):
    error, duration = row.get("max_abs_target_error"), row.get("total_s")
    return (row.get("status") == "complete" and row.get("n_targets_reached") == 4
            and error is not None and math.isfinite(error) and error <= 1e-3
            and duration is not None and math.isfinite(duration) and duration > 0)


def summarize(rows):
    cases = {}
    for row in rows:
        if row["context_id"] in cases and row["method"] in cases[row["context_id"]]:
            raise ValueError("Duplicate measurement")
        cases.setdefault(row["context_id"], {})[row["method"]] = row
    pairs = [p for p in cases.values() if set(p) == {"FishBack", "CAA"} and all(is_complete(r) for r in p.values())]
    fish, caa = [p["FishBack"]["total_s"] for p in pairs], [p["CAA"]["total_s"] for p in pairs]
    fc = [p["FishBack"]["setup_s"]+p["FishBack"]["trajectory_s"] for p in pairs]
    cc = [p["CAA"]["setup_s"]+p["CAA"]["trajectory_s"] for p in pairs]
    med = lambda x: median(x) if x else None
    return dict(model="qwen3-8b", layer=18, n_attempted=len(cases), n_complete_pairs=len(pairs),
                n_complete_fishback=sum(is_complete(r) for r in rows if r["method"] == "FishBack"),
                n_complete_caa=sum(is_complete(r) for r in rows if r["method"] == "CAA"),
                median_fishback_s=med(fish), median_caa_s=med(caa), median_paired_time_ratio=med([f/c for f,c in zip(fish,caa)]),
                median_fishback_setup_trajectory_s=med(fc), median_caa_setup_trajectory_s=med(cc),
                median_paired_setup_trajectory_ratio=med([f/c for f,c in zip(fc,cc)]))


def write_csv(path, fields, rows):
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: str(row.get(k)).lower() if isinstance(row.get(k), bool) else row.get(k) for k in fields})
    temporary.replace(path)


def write_reports(output_dir, details, config):
    rows = [entry["row"] for entry in details.get("measurements", [])]
    output = Path(output_dir)
    summary = summarize(rows)
    write_csv(output / "timing_cases.csv", FIELDS, rows)
    write_csv(output / "timing_summary.csv", tuple(summary), [summary])
    save_json(output / "summary.json", {
        "model": "Qwen3-8B", "layer": 18,
        "attempted_contexts": summary["n_attempted"],
        "complete_pairs": summary["n_complete_pairs"],
        "median_fishback_seconds": summary["median_fishback_s"],
        "timed_stages": ["metric_setup", "calibration", "trajectory", "four_target_localization"],
        "prefitted_caa_training_included": False,
        "run_status": config.get("status"),
    })


