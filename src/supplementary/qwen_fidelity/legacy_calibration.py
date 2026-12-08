"""Selected original Qwen calibration functions; arithmetic unchanged."""
from __future__ import annotations
from typing import Sequence
import torch
from qwen_original import normalize

def concept_probability_from_probs(p: torch.Tensor, groups: Sequence[dict]) -> tuple[float, float, float]:
    base_mass = torch.tensor(0.0, device=p.device)
    target_mass = torch.tensor(0.0, device=p.device)
    for group in groups:
        base_idx = torch.tensor(group["base_token_ids"], device=p.device, dtype=torch.long)
        target_idx = torch.tensor(group["target_token_ids"], device=p.device, dtype=torch.long)
        if base_idx.numel():
            base_mass = base_mass + torch.sum(p[base_idx])
        if target_idx.numel():
            target_mass = target_mass + torch.sum(p[target_idx])
    denom = (base_mass + target_mass).clamp_min(1e-30)
    return (
        float((target_mass / denom).detach().cpu().item()),
        float(base_mass.detach().cpu().item()),
        float(target_mass.detach().cpu().item()),
    )

@torch.no_grad()
def concept_prob_at_h(tail, h: torch.Tensor, groups: Sequence[dict]) -> float:
    logits, _ = tail.forward(h, grad=False)
    p = torch.softmax(logits.float(), dim=0)
    return concept_probability_from_probs(p, groups)[0]

def sign_correct_direction(
    tail,
    h: torch.Tensor,
    direction: torch.Tensor,
    groups: Sequence[dict],
    *,
    eps: float,
) -> tuple[torch.Tensor, dict]:
    direction = normalize(direction.float()).to(device=h.device, dtype=h.dtype)
    base = concept_prob_at_h(tail, h, groups)
    plus = concept_prob_at_h(tail, h + float(eps) * direction, groups)
    minus = concept_prob_at_h(tail, h - float(eps) * direction, groups)
    if minus > plus:
        return -direction, {"sign": -1, "pw_base": base, "pw_plus": plus, "pw_minus": minus, "eps": float(eps)}
    return direction, {"sign": 1, "pw_base": base, "pw_plus": plus, "pw_minus": minus, "eps": float(eps)}

def calibrate_iterative_step_size(
    tail,
    h_0: torch.Tensor,
    groups: Sequence[dict],
    direction_fn,
    *,
    target_pw: float,
    n_steps: int,
    lo: float,
    hi: float,
    n_binary: int,
    method_name: str,
) -> dict:
    """Calibrate methods whose direction is recomputed at every step.

    Fixed-direction calibration is valid for CAA/ActAdd/ITI-style baselines,
    but it mis-calibrates Euclidean and Fisher because their directions rotate
    along the path. This routine binary-searches the step size while simulating
    the actual iterative path used at evaluation time.
    """
    evaluations: list[dict] = []
    try:
        pw0 = concept_prob_at_h(tail, h_0, groups)
    except Exception as exc:
        return {
            "success": False,
            "selected_step_size": None,
            "target_pw": float(target_pw),
            "initial_concept_prob": None,
            "method_name": method_name,
            "failure_reason": "initial_concept_prob_failed",
            "error": repr(exc),
            "evaluations": evaluations,
        }

    def scan(step_size: float) -> dict:
        h_t = h_0.detach().clone()
        best_pw = float(pw0)
        best_step = 0
        reached_step = None
        failure = None
        direction_norms: list[float] = []
        for step in range(1, int(n_steps) + 1):
            try:
                direction, extra = direction_fn(h_t)
                direction = normalize(direction.float()).to(device=h_t.device, dtype=h_t.dtype)
                direction_norms.append(float(torch.linalg.norm(direction.float()).detach().cpu().item()))
                h_t = h_t + float(step_size) * direction
                pw = concept_prob_at_h(tail, h_t, groups)
            except Exception as exc:
                failure = repr(exc)
                break
            if pw > best_pw:
                best_pw = float(pw)
                best_step = step
            if pw >= target_pw:
                reached_step = step
                best_pw = float(pw)
                best_step = step
                break
        return {
            "step_size": float(step_size),
            "max_concept_prob": float(best_pw),
            "best_step": int(best_step),
            "reached_target": bool(reached_step is not None),
            "reached_step": None if reached_step is None else int(reached_step),
            "failure": failure,
            "mean_direction_norm": float(torch.tensor(direction_norms).mean().item()) if direction_norms else None,
        }

    lo_eval = scan(lo)
    hi_eval = scan(hi)
    evaluations.extend([lo_eval, hi_eval])
    common = {
        "target_pw": float(target_pw),
        "initial_concept_prob": float(pw0),
        "method_name": method_name,
        "calibration_type": "iterative_path_simulation",
    }
    if not hi_eval["reached_target"]:
        return {
            "success": False,
            "selected_step_size": None,
            **common,
            "failure_reason": "max_step_did_not_reach_target",
            "final_eval": hi_eval,
            "evaluations": evaluations,
        }

    left = float(lo)
    right = float(hi)
    for _ in range(int(n_binary)):
        mid = 0.5 * (left + right)
        mid_eval = scan(mid)
        evaluations.append(mid_eval)
        if mid_eval["reached_target"]:
            right = mid
        else:
            left = mid
    final_eval = scan(right)
    evaluations.append(final_eval)
    return {
        "success": True,
        "selected_step_size": float(right),
        **common,
        "final_eval": final_eval,
        "evaluations": evaluations,
    }

