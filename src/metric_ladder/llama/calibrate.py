from __future__ import annotations

from typing import Sequence

import torch

from gradient import compute_concept_gradient, concept_probability_from_probs, normalize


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


def calibrate_direction_step_size(
    tail,
    h_0: torch.Tensor,
    groups: Sequence[dict],
    direction: torch.Tensor,
    *,
    target_pw: float,
    n_steps: int,
    lo: float,
    hi: float,
    n_binary: int,
    sign_eps: float,
    direction_already_signed: bool = False,
) -> tuple[dict, torch.Tensor | None]:
    evaluations: list[dict] = []
    try:
        if direction_already_signed:
            direction_signed = normalize(direction.float()).to(device=h_0.device, dtype=h_0.dtype)
            sign_meta = {"sign": 1, "sign_correction_applied": False, "eps": float(sign_eps)}
        else:
            direction_signed, sign_meta = sign_correct_direction(tail, h_0, direction, groups, eps=sign_eps)
            direction_signed = normalize(direction_signed.float()).to(device=h_0.device, dtype=h_0.dtype)
        pw0 = concept_prob_at_h(tail, h_0, groups)
    except Exception as exc:
        return (
            {
                "success": False,
                "selected_step_size": None,
                "target_pw": float(target_pw),
                "initial_concept_prob": None,
                "failure_reason": "direction_sign_or_normalize_failed",
                "error": repr(exc),
                "evaluations": evaluations,
            },
            None,
        )

    def scan(step_size: float) -> dict:
        h_t = h_0.detach().clone()
        best_pw = float(pw0)
        best_step = 0
        reached_step = None
        for step in range(1, int(n_steps) + 1):
            h_t = h_t + float(step_size) * direction_signed.to(device=h_t.device, dtype=h_t.dtype)
            pw = concept_prob_at_h(tail, h_t, groups)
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
        }

    lo_eval = scan(lo)
    hi_eval = scan(hi)
    evaluations.extend([lo_eval, hi_eval])
    common = {
        "target_pw": float(target_pw),
        "initial_concept_prob": float(pw0),
        "direction_norm": float(torch.linalg.norm(direction_signed.float()).detach().cpu().item()),
        "sign_check": sign_meta,
    }
    if not hi_eval["reached_target"]:
        return (
            {
                "success": False,
                "selected_step_size": None,
                **common,
                "failure_reason": "max_step_did_not_reach_target",
                "final_eval": hi_eval,
                "evaluations": evaluations,
            },
            direction_signed,
        )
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
    return (
        {
            "success": True,
            "selected_step_size": float(right),
            **common,
            "final_eval": final_eval,
            "evaluations": evaluations,
        },
        direction_signed,
    )


def calibrate_euclidean_step_size(
    tail,
    h_0: torch.Tensor,
    base_ids: torch.Tensor,
    target_ids: torch.Tensor,
    groups: Sequence[dict],
    *,
    target_pw: float,
    n_steps: int,
    lo: float,
    hi: float,
    n_binary: int,
    sign_eps: float,
) -> tuple[dict, torch.Tensor | None]:
    try:
        q0, pw0 = compute_concept_gradient(tail, h_0, base_ids, target_ids)
        direction = normalize(q0)
    except Exception as exc:
        return (
            {
                "success": False,
                "selected_step_size": None,
                "target_pw": float(target_pw),
                "initial_concept_prob": None,
                "failure_reason": "initial_gradient_failed",
                "error": repr(exc),
                "evaluations": [],
            },
            None,
        )
    cal, signed = calibrate_direction_step_size(
        tail,
        h_0,
        groups,
        direction,
        target_pw=target_pw,
        n_steps=n_steps,
        lo=lo,
        hi=hi,
        n_binary=n_binary,
        sign_eps=sign_eps,
    )
    cal["q_grad_norm"] = float(torch.linalg.norm(q0).detach().cpu().item())
    cal["initial_pw_from_grad_forward"] = float(pw0)
    return cal, signed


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
