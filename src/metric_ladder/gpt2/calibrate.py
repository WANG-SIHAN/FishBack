from __future__ import annotations

from typing import Sequence

import torch

from fisher import adaptive_alpha_from_G, compute_H_z
from forward import forward_with_hook
from gradient import compute_concept_gradient, concept_probability_from_probs, normalize


@torch.no_grad()
def concept_prob_at_h(model, input_ids: torch.Tensor, layer_idx: int, h: torch.Tensor, position: int, groups: Sequence[dict]) -> float:
    logits, _ = forward_with_hook(model, input_ids, layer_idx, h, position)
    p = torch.softmax(logits.float(), dim=0)
    return concept_probability_from_probs(p, groups)[0]


def sign_correct_direction(
    model,
    input_ids: torch.Tensor,
    layer_idx: int,
    h: torch.Tensor,
    direction: torch.Tensor,
    position: int,
    groups: Sequence[dict],
    *,
    eps: float,
) -> tuple[torch.Tensor, dict]:
    direction = normalize(direction).to(h.device, h.dtype)
    base = concept_prob_at_h(model, input_ids, layer_idx, h, position, groups)
    plus = concept_prob_at_h(model, input_ids, layer_idx, h + float(eps) * direction, position, groups)
    minus = concept_prob_at_h(model, input_ids, layer_idx, h - float(eps) * direction, position, groups)
    if minus > plus:
        return -direction, {"sign": -1, "pw_base": base, "pw_plus": plus, "pw_minus": minus, "eps": float(eps)}
    return direction, {"sign": 1, "pw_base": base, "pw_plus": plus, "pw_minus": minus, "eps": float(eps)}


def calibrate_step_size(
    model,
    input_ids: torch.Tensor,
    layer_idx: int,
    h_0: torch.Tensor,
    position: int,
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
) -> dict:
    q0, pw0 = compute_concept_gradient(model, input_ids, layer_idx, h_0, position, base_ids, target_ids)
    direction, sign_meta = sign_correct_direction(
        model, input_ids, layer_idx, h_0, q0, position, groups, eps=sign_eps
    )

    def scan(step_size: float) -> dict:
        h_t = h_0.detach().clone()
        best_pw = float(pw0)
        best_step = 0
        reached_step = None
        for step in range(1, int(n_steps) + 1):
            h_t = h_t + float(step_size) * direction.to(h_t.device, h_t.dtype)
            pw = concept_prob_at_h(model, input_ids, layer_idx, h_t, position, groups)
            if pw > best_pw:
                best_pw = pw
                best_step = step
            if pw >= target_pw:
                reached_step = step
                best_pw = pw
                best_step = step
                break
        return {
            "step_size": float(step_size),
            "max_concept_prob": float(best_pw),
            "best_step": int(best_step),
            "reached_target": bool(reached_step is not None),
            "reached_step": None if reached_step is None else int(reached_step),
        }

    evaluations = []
    lo_eval = scan(lo)
    hi_eval = scan(hi)
    evaluations.extend([lo_eval, hi_eval])
    if not hi_eval["reached_target"]:
        return {
            "success": False,
            "selected_step_size": None,
            "target_pw": float(target_pw),
            "initial_concept_prob": float(pw0),
            "q_grad_norm": float(torch.linalg.norm(q0).detach().cpu().item()),
            "sign_check": sign_meta,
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
        "target_pw": float(target_pw),
        "initial_concept_prob": float(pw0),
        "q_grad_norm": float(torch.linalg.norm(q0).detach().cpu().item()),
        "sign_check": sign_meta,
        "final_eval": final_eval,
        "evaluations": evaluations,
    }


def calibrate_iterative_step_size(
    model,
    input_ids: torch.Tensor,
    layer_idx: int,
    h_0: torch.Tensor,
    position: int,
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
    """Binary-search a step size while replaying the method's rotating direction."""
    evaluations: list[dict] = []
    try:
        pw0 = concept_prob_at_h(model, input_ids, layer_idx, h_0, position, groups)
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
        for step in range(1, int(n_steps) + 1):
            try:
                direction, _ = direction_fn(h_t)
                direction = normalize(direction.float()).to(device=h_t.device, dtype=h_t.dtype)
                h_t = h_t + float(step_size) * direction
                pw = concept_prob_at_h(model, input_ids, layer_idx, h_t, position, groups)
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


def calibrate_fisher_step_size(
    model,
    input_ids: torch.Tensor,
    layer_idx: int,
    h_0: torch.Tensor,
    position: int,
    base_ids: torch.Tensor,
    target_ids: torch.Tensor,
    groups: Sequence[dict],
    W_U: torch.Tensor,
    J_0: torch.Tensor,
    *,
    alpha_c: float,
    target_pw: float,
    n_steps: int,
    lo: float,
    hi: float,
    n_binary: int,
    sign_eps: float,
    top_k: int,
) -> dict:
    """Calibrate a step size for the frozen initial Fisher direction.

    This mirrors ``calibrate_step_size`` but replaces the initial Euclidean
    gradient direction with ``(G_0 + alpha I)^-1 q_0``. The calibrated value is
    used only for the iterative Fisher method; fixed-direction baselines still
    inherit the Euclidean-calibrated step size.
    """
    evaluations: list[dict] = []
    try:
        q0, pw0 = compute_concept_gradient(model, input_ids, layer_idx, h_0, position, base_ids, target_ids)
        logits0, _ = forward_with_hook(model, input_ids, layer_idx, h_0, position)
        H0, H_meta = compute_H_z(logits0, W_U, top_k=top_k)
        G0 = J_0.float().T @ H0.float() @ J_0.float()
        G0 = 0.5 * (G0 + G0.T)
        alpha, alpha_meta = adaptive_alpha_from_G(G0, alpha_c=alpha_c)
        eye = torch.eye(G0.shape[0], device=G0.device, dtype=G0.dtype)
        rhs = q0.to(device=G0.device, dtype=G0.dtype)
        try:
            raw_direction = torch.linalg.solve(G0 + float(alpha) * eye, rhs)
            solve_status = "ok"
        except RuntimeError:
            raw_direction = torch.linalg.pinv(G0 + float(alpha) * eye) @ rhs
            solve_status = "pinv"
        raw_norm = torch.linalg.norm(raw_direction.float())
        direction = normalize(raw_direction.to(device=h_0.device, dtype=h_0.dtype))
        direction, sign_meta = sign_correct_direction(
            model, input_ids, layer_idx, h_0, direction, position, groups, eps=sign_eps
        )
    except Exception as exc:
        return {
            "success": False,
            "selected_step_size": None,
            "target_pw": float(target_pw),
            "initial_concept_prob": None,
            "failure_reason": "fisher_direction_failed",
            "error": repr(exc),
            "evaluations": evaluations,
        }

    def scan(step_size: float) -> dict:
        h_t = h_0.detach().clone()
        best_pw = float(pw0)
        best_step = 0
        reached_step = None
        for step in range(1, int(n_steps) + 1):
            h_t = h_t + float(step_size) * direction.to(h_t.device, h_t.dtype)
            pw = concept_prob_at_h(model, input_ids, layer_idx, h_t, position, groups)
            if pw > best_pw:
                best_pw = pw
                best_step = step
            if pw >= target_pw:
                reached_step = step
                best_pw = pw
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
        "q_grad_norm": float(torch.linalg.norm(q0).detach().cpu().item()),
        "raw_fisher_direction_norm": float(raw_norm.detach().cpu().item()),
        "alpha": float(alpha),
        "alpha_c": float(alpha_c),
        "alpha_meta": alpha_meta,
        "H_z": H_meta,
        "solve_status": solve_status,
        "sign_check": sign_meta,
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


def calibrate_decomposed_step_size(
    model,
    input_ids: torch.Tensor,
    layer_idx: int,
    h_0: torch.Tensor,
    position: int,
    base_ids: torch.Tensor,
    target_ids: torch.Tensor,
    groups: Sequence[dict],
    W_U: torch.Tensor,
    J_0: torch.Tensor,
    *,
    alpha_c: float,
    c_min: float,
    target_pw: float,
    n_steps: int,
    lo: float,
    hi: float,
    n_binary: int,
    top_k: int,
) -> dict:
    """Calibrate the frozen initial decomposed-Fisher direction.

    The search logic is intentionally identical to ``calibrate_fisher_step_size``.
    The only difference is that the initial direction is produced by
    ``fisher_decomposed_direction`` with the requested ``c_min``.
    """
    evaluations: list[dict] = []
    try:
        from steer import fisher_decomposed_direction

        q0, pw0 = compute_concept_gradient(model, input_ids, layer_idx, h_0, position, base_ids, target_ids)
        logits0, _ = forward_with_hook(model, input_ids, layer_idx, h_0, position)
        H0, H_meta = compute_H_z(logits0, W_U, top_k=top_k)
        G0 = J_0.float().T @ H0.float() @ J_0.float()
        G0 = 0.5 * (G0 + G0.T)
        direction, direction_meta = fisher_decomposed_direction(
            G0,
            q0,
            alpha_c=alpha_c,
            c_min=c_min,
        )
        if torch.dot(direction.float(), q0.float()) < 0:
            direction = -direction
        direction = normalize(direction.to(device=h_0.device, dtype=h_0.dtype))
    except Exception as exc:
        return {
            "success": False,
            "selected_step_size": None,
            "target_pw": float(target_pw),
            "initial_concept_prob": None,
            "c_min": float(c_min),
            "failure_reason": "decomposed_direction_failed",
            "error": repr(exc),
            "evaluations": evaluations,
        }

    def scan(step_size: float) -> dict:
        h_t = h_0.detach().clone()
        best_pw = float(pw0)
        best_step = 0
        reached_step = None
        for step in range(1, int(n_steps) + 1):
            h_t = h_t + float(step_size) * direction.to(h_t.device, h_t.dtype)
            pw = concept_prob_at_h(model, input_ids, layer_idx, h_t, position, groups)
            if pw > best_pw:
                best_pw = pw
                best_step = step
            if pw >= target_pw:
                reached_step = step
                best_pw = pw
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
        "q_grad_norm": float(torch.linalg.norm(q0).detach().cpu().item()),
        "c_min": float(c_min),
        "direction_meta": direction_meta,
        "H_z": H_meta,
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


def calibrate_fixed_direction_step_size(
    model,
    input_ids: torch.Tensor,
    layer_idx: int,
    h_0: torch.Tensor,
    position: int,
    groups: Sequence[dict],
    direction: torch.Tensor,
    *,
    target_pw: float,
    n_steps: int,
    lo: float,
    hi: float,
    n_binary: int,
    sign_eps: float,
) -> tuple[dict, torch.Tensor | None]:
    """Calibrate a per-case step size for one fixed-direction baseline.

    This is the same binary-search protocol used for Euclidean/FishBack, but
    applied to a baseline's own direction after per-case sign correction.  A
    failure means the direction cannot reach the target within the requested
    step budget and search bracket; it is not a shared-step-size artifact.
    """
    evaluations: list[dict] = []
    try:
        direction_signed, sign_meta = sign_correct_direction(
            model,
            input_ids,
            layer_idx,
            h_0,
            direction,
            position,
            groups,
            eps=sign_eps,
        )
        direction_signed = normalize(direction_signed.to(device=h_0.device, dtype=h_0.dtype))
        pw0 = concept_prob_at_h(model, input_ids, layer_idx, h_0, position, groups)
    except Exception as exc:
        return (
            {
                "success": False,
                "selected_step_size": None,
                "target_pw": float(target_pw),
                "initial_concept_prob": None,
                "failure_reason": "fixed_direction_sign_or_normalize_failed",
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
            pw = concept_prob_at_h(model, input_ids, layer_idx, h_t, position, groups)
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
