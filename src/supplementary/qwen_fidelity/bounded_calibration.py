"""Original R2-v3 bounded iterative calibration, selected without fixed baselines."""
from __future__ import annotations
import math
import torch
POLICY = "legacy_then_bounded_fallback"
GRID = (0.3, 1.0, 3.0, 10.0, 30.0)
CAL_ARGS = dict(target_pw=0.9, n_steps=30, lo=0.1, hi=50.0, n_binary=15)

def resource_failure(error):
    message = str(error).lower()
    return any(s in message for s in ("out of memory", "outofmemoryerror", "cuda error", "illegal memory",
                                      "device-side assert", "cannot allocate memory", "resource exhausted"))

def failure(reason, error=None):
    return dict(success=False, selected_step_size=None, target_pw=0.9, initial_concept_prob=None,
                failure_reason=reason, error=None if error is None else str(error), evaluations=[],
                search_policy=POLICY, grid_rescue_used=False, n_rescue_candidates=0,
                calibration_rescue_used=False)

def feasible(row, target=0.9):
    try:
        return (bool(row.get("reached_target")) and not row.get("failure")
                and math.isfinite(float(row["max_concept_prob"]))
                and float(row["max_concept_prob"]) >= target
                and 0.1 <= float(row["step_size"]) <= 50.0)
    except (TypeError, ValueError, KeyError):
        return False

def legacy_then_bounded_fallback(legacy, scan):
    """Repair only a just-completed original call; never reuse earlier calls."""
    result = dict(legacy)
    evaluations = [dict(row) for row in legacy.get("evaluations", [])]
    result.update(evaluations=evaluations, search_policy=POLICY, grid_rescue_used=False,
                  n_rescue_candidates=0, calibration_rescue_used=False,
                  legacy_success=bool(legacy.get("success")))

    def evaluate(eta, rescue=False):
        row = scan(float(eta))
        evaluations.append(row)
        if rescue:
            result["n_rescue_candidates"] += 1
            result["grid_rescue_used"] = True
        return row

    def fatal(row):
        if row.get("fatal") or row.get("initial_direction_invalid"):
            result.update(success=False, selected_step_size=None,
                          failure_reason="resource_or_model_error" if row.get("fatal") else "invalid_initial_direction",
                          error=row.get("failure"), final_eval=row)
            return True
        return False

    for row in evaluations:
        if resource_failure(row.get("failure", "")):
            row["fatal"] = True
        if fatal(row):
            return result
    if legacy.get("failure_reason", "").startswith(("invalid_", "initial_", "direction_", "legacy_execution")):
        return result
    if (result.get("success") and feasible(result.get("final_eval", {}))
            and float(result["final_eval"]["step_size"]) == float(result["selected_step_size"])):
        return result

    result["success"] = False
    result["selected_step_size"] = None
    successful = [row for row in evaluations if feasible(row)]
    if successful:
        chosen = min(successful, key=lambda row: float(row["step_size"]))
        source = "existing_evaluation"
    else:
        chosen, source = None, "bounded_grid"
        for eta in GRID:
            prior = next((row for row in evaluations if float(row["step_size"]) == eta), None)
            row = prior if prior is not None else evaluate(eta, rescue=True)
            if fatal(row):
                return result
            if feasible(row):
                chosen = row
                break
    if chosen is not None:
        result.update(success=True, selected_step_size=float(chosen["step_size"]), final_eval=chosen,
                      calibration_rescue_used=True, rescue_source=source)
        result.pop("failure_reason", None)
    else:
        result.update(failure_reason="bounded_candidates_did_not_reach_target")
    return result

def scan_path(m, tail, h0, groups, eta, pw0, *, fixed_direction=None, direction_fn=None, trace=False):
    h = h0.detach().clone()
    best, best_step, reached, error, fatal, initial_invalid = float(pw0), 0, None, None, False, False
    norms, probabilities = [], []
    for step in range(1, 31):
        try:
            if fixed_direction is None:
                try:
                    d, _ = direction_fn(h)
                    d = m.gradient.normalize(d.float()).to(device=h.device, dtype=h.dtype)
                except Exception:
                    initial_invalid = step == 1
                    raise
                norms.append(float(torch.linalg.norm(d.float()).detach().cpu().item()))
            else:
                d = fixed_direction.to(device=h.device, dtype=h.dtype)
            h = h + float(eta) * d
            pw = m.calibrate.concept_prob_at_h(tail, h, groups)
            if not math.isfinite(pw):
                raise FloatingPointError("Non-finite candidate probability")
        except Exception as exc:
            error, fatal = repr(exc), resource_failure(exc)
            break
        if trace:
            probabilities.append(dict(step=step, concept_prob=pw))
        if pw > best:
            best, best_step = float(pw), step
        if pw >= .9:
            reached, best, best_step = step, float(pw), step
            break
    row = dict(step_size=float(eta), max_concept_prob=best, best_step=best_step,
               reached_target=reached is not None, reached_step=reached)
    if fixed_direction is None:
        row.update(failure=error, mean_direction_norm=float(torch.tensor(norms).mean().item()) if norms else None)
    if error is not None:
        row.update(failure=error, fatal=fatal, initial_direction_invalid=initial_invalid)
    if trace:
        row["probability_trace"] = probabilities
    return row

def calibrate_iterative(m, tail, h0, groups, direction_fn, method_name):
    if not bool(torch.isfinite(h0).all()):
        return failure("invalid_initial_probability", "Non-finite h0")
    try:
        legacy = m.calibrate.calibrate_iterative_step_size(
            tail, h0, groups, direction_fn, **CAL_ARGS, method_name=method_name)
    except Exception as exc:
        return failure("legacy_execution_error", repr(exc))
    pw0 = legacy.get("initial_concept_prob")
    if pw0 is None or not math.isfinite(float(pw0)):
        legacy.update(success=False, selected_step_size=None, failure_reason="invalid_initial_probability")
        return legacy
    low = next(iter(legacy.get("evaluations", [])), {})
    if low.get("failure") and low.get("mean_direction_norm") is None:
        legacy["failure_reason"] = "invalid_initial_direction"
    return legacy_then_bounded_fallback(legacy,
        lambda eta: scan_path(m, tail, h0, groups, eta, pw0, direction_fn=direction_fn))

