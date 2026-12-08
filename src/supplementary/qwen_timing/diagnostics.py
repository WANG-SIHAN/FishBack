"""Untimed equality check for eager and lazy calibration schedules."""
from __future__ import annotations

import random
import math
import numpy as np
import torch

def _rng_snapshot():
    return (random.getstate(), np.random.get_state(), torch.get_rng_state(), torch.cuda.get_rng_state_all())


def _restore_rng(state):
    random.setstate(state[0])
    np.random.set_state(state[1])
    torch.set_rng_state(state[2])
    torch.cuda.set_rng_state_all(state[3])


def check_equivalence(backend, case):
    """One shared discarded metric; timed cases always build a new one."""
    base = backend.setup(case, "FishBack")
    h0_copy = base["h0"].clone()
    rng = _rng_snapshot()
    records = {}
    for schedule in ("eager", "lazy"):
        _restore_rng(rng)
        state = dict(base)
        ok = backend.calibrate(state, "FishBack", schedule=schedule)
        path, meta = backend.trajectory(state, "FishBack") if ok else ([], {})
        hits = backend.crossings(state, path) if ok else {}
        records[schedule] = dict(ok=ok, state=state, path=path, hits=hits, meta=meta)
    eager, lazy = records["eager"], records["lazy"]
    flags = dict(both_calibrated=eager["ok"] and lazy["ok"],
                 same_step=eager["state"].get("step_size") == lazy["state"].get("step_size"),
                 same_fallback=eager["state"]["euclidean_step_used"] == lazy["state"]["euclidean_step_used"],
                 same_direction_fallback=bool(eager["state"].get("direction_fallback")) == bool(lazy["state"].get("direction_fallback")),
                 same_degenerate_step_count=eager["meta"].get("degenerate_step_count", 0) == lazy["meta"].get("degenerate_step_count", 0),
                 h0_unchanged=torch.equal(base["h0"], h0_copy),
                 same_path_length=len(eager["path"]) == len(lazy["path"]),
                 same_targets=set(eager["hits"]) == set(lazy["hits"]))
    max_h, max_metric, max_hit = 0., 0., 0.
    finite = True
    if flags["same_path_length"]:
        for a, b in zip(eager["path"], lazy["path"]):
            h_difference = float((a["h"]-b["h"]).abs().max().detach().cpu().item())
            finite = finite and math.isfinite(h_difference)
            max_h = max(max_h, h_difference)
            for key in ("concept_prob", "kl_offtarget"):
                difference = abs(float(a[key])-float(b[key]))
                finite = finite and math.isfinite(difference)
                max_metric = max(max_metric, difference)
    if flags["same_targets"]:
        for key in eager["hits"]:
            for metric in ("concept_prob", "kl_offtarget"):
                difference = abs(float(eager["hits"][key][metric])-float(lazy["hits"][key][metric]))
                finite = finite and math.isfinite(difference)
                max_hit = max(max_hit, difference)
    flags.update(finite_results=finite, path_h_close=max_h <= 1e-6,
                 path_metrics_close=max_metric <= 1e-6, target_metrics_close=max_hit <= 1e-6)
    output = dict(context_id=case["context_id"], passed=all(flags.values()), checks=flags,
                  max_abs_h_difference=max_h, max_abs_path_metric_difference=max_metric,
                  max_abs_target_metric_difference=max_hit, tolerance=1e-6,
                  same_calibration_policy=True, shared_metric_diagnostic_only=True)
    for schedule, record in records.items():
        s = record["state"]
        output[schedule] = dict(selected_step_size=s.get("step_size"), euclidean_step_used=s["euclidean_step_used"],
                                euclidean_fallback_called=s["euclidean_fallback_called"],
                                calibrations=s["calibrations"], targets=s.get("crossing_diagnostics", {}))
    _restore_rng(rng)
    return output
