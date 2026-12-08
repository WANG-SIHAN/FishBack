from __future__ import annotations

from typing import Sequence

import torch

from calibrate import sign_correct_direction
from evaluate import evaluate_h_state
from fisher import adaptive_alpha_from_eigs
from gradient import compute_concept_gradient, compute_concept_gradient_and_logits, normalize
from output_fisher import output_fisher_direction


def _covector_at_h(tail, h, base_ids, target_ids, covector_fn=None):
    if covector_fn is not None:
        return covector_fn(h)
    return compute_concept_gradient_and_logits(tail, h, base_ids, target_ids)


def lowrank_solve(eig_vals: torch.Tensor, eig_vecs: torch.Tensor, q: torch.Tensor, alpha: float) -> torch.Tensor:
    q = q.float().to(device=eig_vecs.device)
    vals = torch.clamp(eig_vals.float().to(device=eig_vecs.device), min=0.0)
    U = eig_vecs.float().to(device=eig_vecs.device)
    inv_alpha_q = q / float(alpha)
    if vals.numel() == 0:
        return inv_alpha_q
    coeff = vals / (float(alpha) * (float(alpha) + vals).clamp_min(1e-30))
    return inv_alpha_q - U @ (coeff * (U.T @ q))


def fisher_decomposed_direction_lowrank(
    eig_vals: torch.Tensor,
    eig_vecs: torch.Tensor,
    q_t: torch.Tensor,
    *,
    alpha_c: float,
    c_min: float,
    eps: float = 1e-10,
) -> tuple[torch.Tensor, dict]:
    if not (0.0 <= float(c_min) <= 1.0):
        raise ValueError("c_min must lie in [0, 1].")
    q_float = q_t.float().to(device=eig_vecs.device)
    q_norm = torch.linalg.norm(q_float)
    if not torch.isfinite(q_norm) or float(q_norm.detach().cpu().item()) <= eps:
        raise RuntimeError("Cannot build Fisher direction from zero/non-finite q.")
    q_hat = q_float / q_norm.clamp_min(eps)
    alpha, alpha_meta = adaptive_alpha_from_eigs(eig_vals, alpha_c=alpha_c)
    delta_fisher = lowrank_solve(eig_vals, eig_vecs, q_float, alpha)
    parallel_coeff = torch.dot(delta_fisher, q_hat)
    delta_perp = delta_fisher - parallel_coeff * q_hat
    perp_norm = torch.linalg.norm(delta_perp)
    is_degenerate = bool((not torch.isfinite(perp_norm)) or float(perp_norm.detach().cpu().item()) < eps)
    if is_degenerate:
        delta = q_hat
        concept_efficiency = 1.0
    else:
        orth_weight = max(0.0, 1.0 - float(c_min) ** 2) ** 0.5
        delta = float(c_min) * q_hat + orth_weight * (delta_perp / perp_norm.clamp_min(eps))
        delta = normalize(delta)
        concept_efficiency = float(torch.dot(delta.float(), q_hat).detach().cpu().item())
        if concept_efficiency < 0:
            delta = -delta
            concept_efficiency = -concept_efficiency
    try:
        fisher_alignment = float(torch.dot(normalize(delta_fisher.float()), q_hat).detach().cpu().item())
    except RuntimeError:
        fisher_alignment = 0.0
    return delta.float(), {
        "alpha": float(alpha),
        "alpha_meta": alpha_meta,
        "solve_status": "woodbury_lowrank",
        "concept_efficiency": float(concept_efficiency),
        "requested_c_min": float(c_min),
        "is_degenerate": is_degenerate,
        "parallel_coeff": float(parallel_coeff.detach().cpu().item()),
        "perp_norm": float(perp_norm.detach().cpu().item()) if torch.isfinite(perp_norm) else None,
        "q_norm": float(q_norm.detach().cpu().item()),
        "fisher_alignment_with_q": fisher_alignment,
    }


def _append_h_row(
    path: list[dict],
    *,
    tail,
    h: torch.Tensor,
    h_prev: torch.Tensor,
    h0: torch.Tensor,
    p_orig: torch.Tensor,
    groups: Sequence[dict],
    step: int,
    step_size: float,
    extra: dict | None = None,
) -> None:
    row = evaluate_h_state(tail, h, h0, p_orig, groups, extra=extra)
    row["step"] = int(step)
    row["step_size"] = float(step_size)
    row["h"] = h.detach().clone()
    row["h_prev"] = h_prev.detach().clone()
    path.append(row)


def run_euclidean_gradient_path(
    tail,
    h0: torch.Tensor,
    base_ids: torch.Tensor,
    target_ids: torch.Tensor,
    p_orig: torch.Tensor,
    groups: Sequence[dict],
    step_size: float,
    n_steps: int,
    stop_prob: float,
    sign_eps: float,
    covector_fn=None,
) -> tuple[list[dict], dict]:
    path: list[dict] = []
    h = h0.detach().clone()
    _append_h_row(path, tail=tail, h=h, h_prev=h, h0=h0, p_orig=p_orig, groups=groups, step=0, step_size=0.0, extra={"direction_source": "grad_pw"})
    for step in range(1, int(n_steps) + 1):
        q, pw, _ = _covector_at_h(tail, h, base_ids, target_ids, covector_fn)
        direction = normalize(q)
        direction, sign_meta = sign_correct_direction(tail, h, direction, groups, eps=sign_eps)
        h_prev = h.detach().clone()
        h = h + float(step_size) * direction.to(device=h.device, dtype=h.dtype)
        _append_h_row(
            path,
            tail=tail,
            h=h,
            h_prev=h_prev,
            h0=h0,
            p_orig=p_orig,
            groups=groups,
            step=step,
            step_size=step_size,
            extra={"direction_source": "grad_pw", "q_grad_norm": float(torch.linalg.norm(q).detach().cpu()), "pw_before": float(pw), **sign_meta},
        )
        if path[-1]["concept_prob"] >= stop_prob:
            break
    return path, {"step_size": float(step_size), "n_path_steps": len(path) - 1}


def run_fixed_direction_path(
    tail,
    h0: torch.Tensor,
    p_orig: torch.Tensor,
    groups: Sequence[dict],
    direction: torch.Tensor,
    step_size: float,
    n_steps: int,
    stop_prob: float,
    direction_name: str,
    *,
    apply_sign_correction: bool = False,
    sign_eps: float = 1e-3,
) -> tuple[list[dict], dict]:
    path: list[dict] = []
    h = h0.detach().clone()
    direction = normalize(direction.detach().float()).to(device=h.device, dtype=h.dtype)
    if apply_sign_correction:
        direction, sign_meta = sign_correct_direction(tail, h, direction, groups, eps=sign_eps)
    else:
        sign_meta = {"sign": 1, "sign_correction_applied": False, "eps": float(sign_eps)}
    _append_h_row(path, tail=tail, h=h, h_prev=h, h0=h0, p_orig=p_orig, groups=groups, step=0, step_size=0.0, extra={"direction_source": direction_name, **sign_meta})
    for step in range(1, int(n_steps) + 1):
        h_prev = h.detach().clone()
        h = h + float(step_size) * direction.to(device=h.device, dtype=h.dtype)
        _append_h_row(path, tail=tail, h=h, h_prev=h_prev, h0=h0, p_orig=p_orig, groups=groups, step=step, step_size=step_size, extra={"direction_source": direction_name})
        if path[-1]["concept_prob"] >= stop_prob:
            break
    return path, {"step_size": float(step_size), "n_path_steps": len(path) - 1, **sign_meta}


def run_fisher_decomposed_path(
    tail,
    h0: torch.Tensor,
    base_ids: torch.Tensor,
    target_ids: torch.Tensor,
    p_orig: torch.Tensor,
    groups: Sequence[dict],
    eig_vals: torch.Tensor,
    eig_vecs: torch.Tensor,
    step_size: float,
    n_steps: int,
    stop_prob: float,
    alpha_c: float,
    c_min: float,
    covector_fn=None,
) -> tuple[list[dict], dict]:
    path: list[dict] = []
    h = h0.detach().clone()
    _append_h_row(
        path,
        tail=tail,
        h=h,
        h_prev=h,
        h0=h0,
        p_orig=p_orig,
        groups=groups,
        step=0,
        step_size=0.0,
        extra={"direction_source": "fisher_decomposed_lowrank", "alpha_c": float(alpha_c), "c_min": float(c_min)},
    )
    alpha_values: list[float] = []
    concept_efficiencies: list[float] = []
    degenerates = 0
    for step in range(1, int(n_steps) + 1):
        q, pw, _ = _covector_at_h(tail, h, base_ids, target_ids, covector_fn)
        direction, direction_meta = fisher_decomposed_direction_lowrank(eig_vals, eig_vecs, q, alpha_c=alpha_c, c_min=c_min)
        direction = direction.to(device=h.device, dtype=h.dtype)
        h_prev = h.detach().clone()
        h = h + float(step_size) * direction
        alpha_values.append(float(direction_meta["alpha"]))
        concept_efficiencies.append(float(direction_meta["concept_efficiency"]))
        degenerates += int(bool(direction_meta["is_degenerate"]))
        _append_h_row(
            path,
            tail=tail,
            h=h,
            h_prev=h_prev,
            h0=h0,
            p_orig=p_orig,
            groups=groups,
            step=step,
            step_size=step_size,
            extra={
                "direction_source": "fisher_decomposed_lowrank",
                "alpha": float(direction_meta["alpha"]),
                "alpha_c": float(alpha_c),
                "c_min": float(c_min),
                "concept_efficiency": float(direction_meta["concept_efficiency"]),
                "requested_c_min": float(c_min),
                "is_degenerate": bool(direction_meta["is_degenerate"]),
                "parallel_coeff": direction_meta["parallel_coeff"],
                "perp_norm": direction_meta["perp_norm"],
                "q_grad_norm": direction_meta["q_norm"],
                "fisher_alignment_with_q": direction_meta["fisher_alignment_with_q"],
                "solve_status": direction_meta["solve_status"],
                "pw_before": float(pw),
            },
        )
        if path[-1]["concept_prob"] >= stop_prob:
            break
    alpha_tensor = torch.tensor(alpha_values) if alpha_values else torch.tensor([])
    ce_tensor = torch.tensor(concept_efficiencies) if concept_efficiencies else torch.tensor([])
    meta = {
        "status": "ok",
        "fisher_variant": "decomposed_lowrank_frozen_G0",
        "step_size": float(step_size),
        "n_path_steps": len(path) - 1,
        "alpha_c": float(alpha_c),
        "c_min": float(c_min),
        "mean_concept_efficiency": float(ce_tensor.mean().item()) if ce_tensor.numel() else None,
        "min_concept_efficiency": float(ce_tensor.min().item()) if ce_tensor.numel() else None,
        "degenerate_step_count": int(degenerates),
        "degenerate_step_rate": float(degenerates / max(len(path) - 1, 1)),
        "mean_alpha_used": float(alpha_tensor.mean().item()) if alpha_tensor.numel() else None,
        "alpha_range": [float(alpha_tensor.min().item()), float(alpha_tensor.max().item())] if alpha_tensor.numel() else [None, None],
        "G_update_policy": "frozen_G0",
        "q_update_policy": (
            "frozen_J0_beta_updated_each_step"
            if covector_fn is not None
            else "full_gradient_updated_each_step"
        ),
    }
    return path, meta


def run_output_fisher_path(
    tail,
    h0: torch.Tensor,
    base_ids: torch.Tensor,
    target_ids: torch.Tensor,
    p_orig: torch.Tensor,
    groups: Sequence[dict],
    W_U: torch.Tensor,
    step_size: float,
    n_steps: int,
    stop_prob: float,
    alpha_c: float,
    top_k: int,
    c_min: float,
    solver: str,
    covector_fn=None,
) -> tuple[list[dict], dict]:
    path: list[dict] = []
    h = h0.detach().clone()
    _append_h_row(
        path,
        tail=tail,
        h=h,
        h_prev=h,
        h0=h0,
        p_orig=p_orig,
        groups=groups,
        step=0,
        step_size=0.0,
        extra={"direction_source": "output_fisher", "alpha_c": float(alpha_c), "c_min": float(c_min)},
    )
    alpha_values: list[float] = []
    residuals: list[float] = []
    solver_counts: dict[str, int] = {}
    degenerates = 0
    for step in range(1, int(n_steps) + 1):
        q, pw, logits = _covector_at_h(tail, h, base_ids, target_ids, covector_fn)
        direction, _, direction_meta = output_fisher_direction(
            logits,
            W_U,
            q,
            top_k=top_k,
            alpha_c=alpha_c,
            c_min=c_min,
            solver=solver,
        )
        direction = direction.to(device=h.device, dtype=h.dtype)
        h_prev = h.detach().clone()
        h = h + float(step_size) * direction
        solve_meta = direction_meta["solve"]
        solver_used = str(solve_meta["solver_used"])
        solver_counts[solver_used] = solver_counts.get(solver_used, 0) + 1
        alpha_values.append(float(direction_meta["alpha"]))
        residuals.append(float(solve_meta["relative_residual"]))
        degenerates += int(bool(direction_meta["is_degenerate"]))
        _append_h_row(
            path,
            tail=tail,
            h=h,
            h_prev=h_prev,
            h0=h0,
            p_orig=p_orig,
            groups=groups,
            step=step,
            step_size=step_size,
            extra={
                "direction_source": "output_fisher",
                "alpha": float(direction_meta["alpha"]),
                "alpha_c": float(alpha_c),
                "c_min": float(c_min),
                "concept_efficiency": float(direction_meta["concept_efficiency"]),
                "requested_c_min": float(c_min),
                "is_degenerate": bool(direction_meta["is_degenerate"]),
                "parallel_coeff": direction_meta["parallel_coeff"],
                "perp_norm": direction_meta["perp_norm"],
                "q_grad_norm": direction_meta["q_norm"],
                "pw_before": float(pw),
                "H_top_k_probability_mass": direction_meta["factor"]["top_k_probability_mass"],
                "output_fisher_solver": solver_used,
                "output_fisher_relative_residual": float(solve_meta["relative_residual"]),
            },
        )
        if path[-1]["concept_prob"] >= stop_prob:
            break
    return path, {
        "status": "ok",
        "metric": "H_at_intervention_coordinates_without_J_transport",
        "step_size": float(step_size),
        "n_path_steps": len(path) - 1,
        "alpha_c": float(alpha_c),
        "c_min": float(c_min),
        "H_update_policy": "recomputed_every_step",
        "q_update_policy": (
            "frozen_J0_beta_updated_each_step"
            if covector_fn is not None
            else "full_gradient_updated_each_step"
        ),
        "solver_requested": solver,
        "solver_counts": solver_counts,
        "mean_alpha_used": float(torch.tensor(alpha_values).mean().item()) if alpha_values else None,
        "alpha_range": [
            float(torch.tensor(alpha_values).min().item()),
            float(torch.tensor(alpha_values).max().item()),
        ]
        if alpha_values
        else [None, None],
        "max_relative_residual": max(residuals) if residuals else None,
        "degenerate_step_count": int(degenerates),
    }
