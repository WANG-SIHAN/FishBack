"""Original lazy calibration and a read-only observed FishBack path prefix."""
from types import SimpleNamespace

import torch

import qwen_original as original
import legacy_calibration as legacy
from bounded_calibration import calibrate_iterative, failure, resource_failure


def calibrate(tail, groups, base_ids, target_ids, values, vectors):
    m = SimpleNamespace(calibrate=legacy, gradient=original)
    diagnostics = dict(calibrations={}, euclidean_step_used=False, euclidean_fallback_called=False)

    def fisher(h):
        q, pw = original.compute_concept_gradient(tail, h, base_ids, target_ids)
        d, meta = original.fisher_decomposed_direction_lowrank(values, vectors, q, alpha_c=1., c_min=.5)
        return d, {"pw": pw, **meta}

    # Same initial validation and extra gradient call as Backend._fisher_calibration.
    try:
        q0, pw0 = original.compute_concept_gradient(tail, tail.h0, base_ids, target_ids)
        if not bool(torch.isfinite(q0).all()) or q0.norm() <= 0:
            cal = failure("invalid_initial_gradient")
        else:
            cal = calibrate_iterative(m, tail, tail.h0, groups, fisher, "ours")
            cal.update(initial_pw_from_grad_forward=float(pw0), q_grad_norm=float(q0.norm().cpu()))
    except Exception as exc:
        cal = failure("initial_fisher_direction_failed", repr(exc))
    diagnostics["calibrations"]["fisher"] = cal
    if cal.get("success"):
        diagnostics.update(success=True, selected_step_size=float(cal["selected_step_size"]))
    elif cal.get("failure_reason") == "resource_or_model_error" or resource_failure(cal.get("error", "")):
        diagnostics.update(success=False, selected_step_size=None)
    else:
        diagnostics["euclidean_fallback_called"] = True

        def euclidean(h):
            q, pw = original.compute_concept_gradient(tail, h, base_ids, target_ids)
            d, sign = legacy.sign_correct_direction(tail, h, original.normalize(q), groups, eps=1e-3)
            return d, {"pw": pw, "q_grad_norm": float(q.norm().cpu()), **sign}

        euc = calibrate_iterative(m, tail, tail.h0, groups, euclidean, "euclidean")
        diagnostics["calibrations"]["euclidean"] = euc
        diagnostics.update(success=bool(euc.get("success")),
                           selected_step_size=float(euc["selected_step_size"]) if euc.get("success") else None,
                           euclidean_step_used=bool(euc.get("success")))
    diagnostics["grid_rescue_used"] = any(c.get("grid_rescue_used", False) for c in diagnostics["calibrations"].values())
    return diagnostics


def run_prefix(tail, groups, base_ids, target_ids, values, vectors, step_size):
    """Exact original update order/early stop, retaining the USED q and d.

    Only evaluation metrics unrelated to stopping are omitted. No post-path
    gradient is substituted for a gradient actually used in an update.
    """
    h = tail.h0.detach().clone()
    updates = []
    for step in range(1, 12):
        q, pw = original.compute_concept_gradient(tail, h, base_ids, target_ids)
        direction, meta = original.fisher_decomposed_direction_lowrank(values, vectors, q, alpha_c=1., c_min=.5)
        direction = direction.to(device=h.device, dtype=h.dtype)
        h_prev = h.detach().clone()
        h = h + float(step_size) * direction
        pw_after = legacy.concept_prob_at_h(tail, h, groups)
        if not torch.isfinite(h).all() or not torch.isfinite(torch.tensor(pw_after)):
            raise ValueError("nonfinite_formal_prefix_update")
        updates.append(dict(h=h_prev, h_next=h.detach().clone(), q=q.detach(), d=direction.detach(),
                            pw_before=pw, pw_after=pw_after, step=step, direction_meta=meta))
        if pw_after >= .95:
            break
    L = len(updates)
    t = min(10, L-1) if L >= 2 else None
    meta = dict(prefix_updates=L, checkpoint_t=t, actual_update_executed=t is not None,
                executed_update_index=t+1 if t is not None else None,
                path_degenerate_count=sum(int(r["direction_meta"]["is_degenerate"]) for r in updates),
                early_stopped=L < 11, final_prefix_pw=updates[-1]["pw_after"])
    return (updates[t] if t is not None else None), meta
