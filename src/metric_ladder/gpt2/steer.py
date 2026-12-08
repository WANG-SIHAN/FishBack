from __future__ import annotations

from typing import Sequence

import torch

from calibrate import sign_correct_direction
from evaluate import evaluate_h_state
from fisher import adaptive_alpha_from_G, compute_H_z
from forward import forward_with_hook
from gradient import compute_concept_gradient, compute_concept_gradient_and_logits, normalize
from output_fisher import output_fisher_direction


@torch.no_grad()
def _current_concept_prob(
    model,
    input_ids: torch.Tensor,
    layer_idx: int,
    h: torch.Tensor,
    position: int,
    groups: Sequence[dict],
) -> float:
    logits, _ = forward_with_hook(model, input_ids, layer_idx, h, position)
    p = logits.softmax(dim=-1)
    from gradient import concept_probability_from_probs

    return concept_probability_from_probs(p, groups)[0]


def _append_h_row(
    path: list[dict],
    *,
    model,
    input_ids: torch.Tensor,
    layer_idx: int,
    h: torch.Tensor,
    h_prev: torch.Tensor,
    h0: torch.Tensor,
    position: int,
    p_orig: torch.Tensor,
    groups: Sequence[dict],
    step: int,
    step_size: float,
    extra: dict | None = None,
) -> None:
    row = evaluate_h_state(
        model,
        input_ids,
        layer_idx,
        h,
        h0,
        position,
        p_orig,
        groups,
        extra=extra,
    )
    row["step"] = int(step)
    row["step_size"] = float(step_size)
    row["h"] = h.detach().clone()
    row["h_prev"] = h_prev.detach().clone()
    path.append(row)


def run_euclidean_gradient_path(
    model,
    input_ids: torch.Tensor,
    layer_idx: int,
    h0: torch.Tensor,
    position: int,
    base_ids: torch.Tensor,
    target_ids: torch.Tensor,
    p_orig: torch.Tensor,
    groups: Sequence[dict],
    step_size: float,
    n_steps: int,
    stop_prob: float,
    sign_eps: float,
) -> tuple[list[dict], dict]:
    path: list[dict] = []
    h = h0.detach().clone()
    _append_h_row(
        path,
        model=model,
        input_ids=input_ids,
        layer_idx=layer_idx,
        h=h,
        h_prev=h,
        h0=h0,
        position=position,
        p_orig=p_orig,
        groups=groups,
        step=0,
        step_size=0.0,
        extra={"direction_source": "grad_pw"},
    )

    for step in range(1, n_steps + 1):
        q, pw = compute_concept_gradient(model, input_ids, layer_idx, h, position, base_ids, target_ids)
        direction = normalize(q)
        direction, sign_meta = sign_correct_direction(
            model,
            input_ids,
            layer_idx,
            h,
            direction,
            position,
            groups,
            eps=sign_eps,
        )
        h_prev = h.detach().clone()
        h = h + float(step_size) * direction
        _append_h_row(
            path,
            model=model,
            input_ids=input_ids,
            layer_idx=layer_idx,
            h=h,
            h_prev=h_prev,
            h0=h0,
            position=position,
            p_orig=p_orig,
            groups=groups,
            step=step,
            step_size=step_size,
            extra={
                "direction_source": "grad_pw",
                "q_grad_norm": float(torch.linalg.norm(q).detach().cpu()),
                "pw_before": float(pw),
                **sign_meta,
            },
        )
        if path[-1]["concept_prob"] >= stop_prob:
            break
    return path, {"step_size": float(step_size), "n_path_steps": len(path) - 1}


def run_fixed_direction_path(
    model,
    input_ids: torch.Tensor,
    layer_idx: int,
    h0: torch.Tensor,
    position: int,
    p_orig: torch.Tensor,
    groups: Sequence[dict],
    direction: torch.Tensor,
    step_size: float,
    n_steps: int,
    stop_prob: float,
    sign_eps: float,
    direction_name: str,
    apply_sign_correction: bool = True,
) -> tuple[list[dict], dict]:
    path: list[dict] = []
    h = h0.detach().clone()
    direction = normalize(direction.detach().to(device=h.device, dtype=h.dtype))
    if apply_sign_correction:
        direction, sign_meta = sign_correct_direction(
            model,
            input_ids,
            layer_idx,
            h,
            direction,
            position,
            groups,
            eps=sign_eps,
        )
    else:
        sign_meta = {"sign": 1, "sign_correction_applied": False, "eps": float(sign_eps)}

    _append_h_row(
        path,
        model=model,
        input_ids=input_ids,
        layer_idx=layer_idx,
        h=h,
        h_prev=h,
        h0=h0,
        position=position,
        p_orig=p_orig,
        groups=groups,
        step=0,
        step_size=0.0,
        extra={"direction_source": direction_name, **sign_meta},
    )

    for step in range(1, n_steps + 1):
        h_prev = h.detach().clone()
        h = h + float(step_size) * direction
        _append_h_row(
            path,
            model=model,
            input_ids=input_ids,
            layer_idx=layer_idx,
            h=h,
            h_prev=h_prev,
            h0=h0,
            position=position,
            p_orig=p_orig,
            groups=groups,
            step=step,
            step_size=step_size,
            extra={"direction_source": direction_name},
        )
        if path[-1]["concept_prob"] >= stop_prob:
            break
    return path, {"step_size": float(step_size), "n_path_steps": len(path) - 1, **sign_meta}


def run_fisher_iter_path(
    model,
    input_ids: torch.Tensor,
    layer_idx: int,
    h0: torch.Tensor,
    position: int,
    base_ids: torch.Tensor,
    target_ids: torch.Tensor,
    p_orig: torch.Tensor,
    groups: Sequence[dict],
    J0: torch.Tensor,
    W_U: torch.Tensor,
    step_size: float,
    n_steps: int,
    stop_prob: float,
    sign_eps: float,
    alpha_c: float,
    top_k: int,
) -> tuple[list[dict], dict]:
    path: list[dict] = []
    h = h0.detach().clone()
    _append_h_row(
        path,
        model=model,
        input_ids=input_ids,
        layer_idx=layer_idx,
        h=h,
        h_prev=h,
        h0=h0,
        position=position,
        p_orig=p_orig,
        groups=groups,
        step=0,
        step_size=0.0,
        extra={"direction_source": "fisher_iter", "alpha_c": float(alpha_c)},
    )

    eye = torch.eye(J0.shape[1], device=J0.device, dtype=J0.dtype)
    alpha_values: list[float] = []
    for step in range(1, n_steps + 1):
        q, pw = compute_concept_gradient(model, input_ids, layer_idx, h, position, base_ids, target_ids)
        logits_t, _ = forward_with_hook(model, input_ids, layer_idx, h, position)
        H_t, h_meta = compute_H_z(logits_t, W_U, top_k=top_k)
        G_t = J0.T @ H_t @ J0
        alpha, alpha_meta = adaptive_alpha_from_G(G_t, alpha_c=alpha_c)
        alpha_values.append(float(alpha))
        try:
            direction = torch.linalg.solve(G_t + float(alpha) * eye, q.to(dtype=G_t.dtype))
            solve_status = "ok"
        except RuntimeError:
            direction = torch.linalg.pinv(G_t + float(alpha) * eye) @ q.to(dtype=G_t.dtype)
            solve_status = "pinv"
        direction = normalize(direction.to(dtype=h.dtype))
        direction, sign_meta = sign_correct_direction(
            model,
            input_ids,
            layer_idx,
            h,
            direction,
            position,
            groups,
            eps=sign_eps,
        )
        h_prev = h.detach().clone()
        h = h + float(step_size) * direction
        _append_h_row(
            path,
            model=model,
            input_ids=input_ids,
            layer_idx=layer_idx,
            h=h,
            h_prev=h_prev,
            h0=h0,
            position=position,
            p_orig=p_orig,
            groups=groups,
            step=step,
            step_size=step_size,
            extra={
                "direction_source": "fisher_iter",
                "alpha": float(alpha),
                "alpha_c": float(alpha_c),
                "alpha_meta": alpha_meta,
                "solve_status": solve_status,
                "q_grad_norm": float(torch.linalg.norm(q).detach().cpu()),
                "pw_before": float(pw),
                "H_top_k_probability_mass": h_meta.get("top_k_probability_mass"),
                **sign_meta,
            },
        )
        if path[-1]["concept_prob"] >= stop_prob:
            break
    meta = {
        "step_size": float(step_size),
        "n_path_steps": len(path) - 1,
        "alpha_c": float(alpha_c),
        "alpha_median": float(torch.tensor(alpha_values).median().item()) if alpha_values else None,
    }
    return path, meta


def fisher_decomposed_direction(
    G_t: torch.Tensor,
    q_t: torch.Tensor,
    *,
    alpha_c: float,
    c_min: float,
    eps: float = 1e-10,
) -> tuple[torch.Tensor, dict]:
    """Concept-orthogonal Fisher direction.

    The direction has a fixed positive projection ``c_min`` on the current
    concept gradient, while the orthogonal component is inherited from the
    Fisher-preconditioned solution.
    """
    if not (0.0 <= float(c_min) <= 1.0):
        raise ValueError("c_min must lie in [0, 1].")
    G_t = 0.5 * (G_t.float() + G_t.float().T)
    q_float = q_t.float()
    q_norm_value = torch.linalg.norm(q_float)
    q_finite = bool(torch.isfinite(q_norm_value).detach().cpu().item())
    if not q_finite or float(q_norm_value.detach().cpu()) <= eps:
        raise RuntimeError("Cannot build decomposed Fisher direction from zero or non-finite q_t.")
    q_hat = q_float / q_norm_value.clamp_min(eps)
    alpha, alpha_meta = adaptive_alpha_from_G(G_t, alpha_c=alpha_c)
    eye = torch.eye(G_t.shape[0], device=G_t.device, dtype=G_t.dtype)
    try:
        delta_fisher = torch.linalg.solve(G_t + float(alpha) * eye, q_float.to(device=G_t.device, dtype=G_t.dtype))
        solve_status = "ok"
    except RuntimeError:
        delta_fisher = torch.linalg.pinv(G_t + float(alpha) * eye) @ q_float.to(device=G_t.device, dtype=G_t.dtype)
        solve_status = "pinv"
    delta_fisher = delta_fisher.float()
    parallel_coeff = torch.dot(delta_fisher, q_hat)
    delta_perp = delta_fisher - parallel_coeff * q_hat
    perp_norm = torch.linalg.norm(delta_perp)
    perp_finite = bool(torch.isfinite(perp_norm).detach().cpu().item())
    is_degenerate = bool((not perp_finite) or float(perp_norm.detach().cpu()) < eps)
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
    return delta, {
        "alpha": float(alpha),
        "alpha_meta": alpha_meta,
        "solve_status": solve_status,
        "concept_efficiency": float(concept_efficiency),
        "requested_c_min": float(c_min),
        "is_degenerate": is_degenerate,
        "parallel_coeff": float(parallel_coeff.detach().cpu().item()),
        "perp_norm": float(perp_norm.detach().cpu().item()) if torch.isfinite(perp_norm) else None,
        "q_norm": float(q_norm_value.detach().cpu().item()),
        "fisher_alignment_with_q": fisher_alignment,
    }


def run_fisher_decomposed_path(
    model,
    input_ids: torch.Tensor,
    layer_idx: int,
    h0: torch.Tensor,
    position: int,
    base_ids: torch.Tensor,
    target_ids: torch.Tensor,
    p_orig: torch.Tensor,
    groups: Sequence[dict],
    J0: torch.Tensor,
    W_U: torch.Tensor,
    step_size: float,
    n_steps: int,
    stop_prob: float,
    alpha_c: float,
    top_k: int,
    c_min: float,
) -> tuple[list[dict], dict]:
    path: list[dict] = []
    h = h0.detach().clone()
    _append_h_row(
        path,
        model=model,
        input_ids=input_ids,
        layer_idx=layer_idx,
        h=h,
        h_prev=h,
        h0=h0,
        position=position,
        p_orig=p_orig,
        groups=groups,
        step=0,
        step_size=0.0,
        extra={"direction_source": "fisher_decomposed", "alpha_c": float(alpha_c), "c_min": float(c_min)},
    )

    alpha_values: list[float] = []
    concept_efficiencies: list[float] = []
    degenerates = 0
    solve_statuses: list[str] = []
    for step in range(1, n_steps + 1):
        q, pw = compute_concept_gradient(model, input_ids, layer_idx, h, position, base_ids, target_ids)
        logits_t, _ = forward_with_hook(model, input_ids, layer_idx, h, position)
        H_t, h_meta = compute_H_z(logits_t, W_U, top_k=top_k)
        G_t = J0.T @ H_t @ J0
        direction, direction_meta = fisher_decomposed_direction(
            G_t,
            q,
            alpha_c=alpha_c,
            c_min=c_min,
        )
        direction = direction.to(device=h.device, dtype=h.dtype)
        h_prev = h.detach().clone()
        h = h + float(step_size) * direction
        alpha_values.append(float(direction_meta["alpha"]))
        concept_efficiencies.append(float(direction_meta["concept_efficiency"]))
        degenerates += int(bool(direction_meta["is_degenerate"]))
        solve_statuses.append(str(direction_meta["solve_status"]))
        _append_h_row(
            path,
            model=model,
            input_ids=input_ids,
            layer_idx=layer_idx,
            h=h,
            h_prev=h_prev,
            h0=h0,
            position=position,
            p_orig=p_orig,
            groups=groups,
            step=step,
            step_size=step_size,
            extra={
                "direction_source": "fisher_decomposed",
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
                "H_top_k_probability_mass": h_meta.get("top_k_probability_mass"),
            },
        )
        if path[-1]["concept_prob"] >= stop_prob:
            break
    if alpha_values:
        alpha_tensor = torch.tensor(alpha_values)
        ce_tensor = torch.tensor(concept_efficiencies)
        alpha_range = [float(alpha_tensor.min().item()), float(alpha_tensor.max().item())]
        mean_alpha = float(alpha_tensor.mean().item())
        mean_ce = float(ce_tensor.mean().item())
        min_ce = float(ce_tensor.min().item())
    else:
        alpha_range = [None, None]
        mean_alpha = None
        mean_ce = None
        min_ce = None
    meta = {
        "status": "ok",
        "fisher_variant": "decomposed",
        "step_size": float(step_size),
        "n_path_steps": len(path) - 1,
        "alpha_c": float(alpha_c),
        "c_min": float(c_min),
        "mean_concept_efficiency": mean_ce,
        "min_concept_efficiency": min_ce,
        "degenerate_step_count": int(degenerates),
        "degenerate_step_rate": float(degenerates / max(len(path) - 1, 1)),
        "mean_alpha_used": mean_alpha,
        "alpha_range": alpha_range,
        "solve_status_counts": {status: solve_statuses.count(status) for status in sorted(set(solve_statuses))},
    }
    return path, meta


def run_output_fisher_path(
    model,
    input_ids: torch.Tensor,
    layer_idx: int,
    h0: torch.Tensor,
    position: int,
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
) -> tuple[list[dict], dict]:
    path: list[dict] = []
    h = h0.detach().clone()
    _append_h_row(
        path,
        model=model,
        input_ids=input_ids,
        layer_idx=layer_idx,
        h=h,
        h_prev=h,
        h0=h0,
        position=position,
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
        q, pw, logits = compute_concept_gradient_and_logits(
            model,
            input_ids,
            layer_idx,
            h,
            position,
            base_ids,
            target_ids,
        )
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
            model=model,
            input_ids=input_ids,
            layer_idx=layer_idx,
            h=h,
            h_prev=h_prev,
            h0=h0,
            position=position,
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
        "q_update_policy": "gradient_VJP_recomputed_every_step",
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


def run_methods_hspace(
    methods: list[str],
    *,
    model,
    input_ids: torch.Tensor,
    layer_idx: int,
    h0: torch.Tensor,
    position: int,
    base_ids: torch.Tensor,
    target_ids: torch.Tensor,
    p_orig: torch.Tensor,
    groups: Sequence[dict],
    step_size: float,
    n_steps: int,
    stop_prob: float,
    sign_eps: float,
    baseline_directions: dict[str, torch.Tensor],
    J0: torch.Tensor,
    W_U: torch.Tensor,
    fisher_alpha_c: float,
    top_k: int,
    fixed_step_sizes: dict[str, float] | None = None,
    skip_methods: set[str] | None = None,
    fisher_step_size: float | None = None,
    skip_fisher_iter: bool = False,
    fisher_variant: str = "iterative",
    decomposed_c_min: float = 0.3,
) -> tuple[dict[str, list[dict]], dict[str, dict]]:
    paths: dict[str, list[dict]] = {}
    method_meta: dict[str, dict] = {}
    fixed_step_sizes = fixed_step_sizes or {}
    skip_methods = skip_methods or set()

    if "euclidean" in methods:
        if "euclidean" in skip_methods:
            paths["euclidean"] = []
            method_meta["euclidean"] = {"status": "calibration_failed", "step_size": None}
        else:
            paths["euclidean"], method_meta["euclidean"] = run_euclidean_gradient_path(
                model,
                input_ids,
                layer_idx,
                h0,
                position,
                base_ids,
                target_ids,
                p_orig,
                groups,
                step_size,
                n_steps,
                stop_prob,
                sign_eps,
            )

    for name in ("caa", "actadd", "iti", "rep_surgery", "reft_r1"):
        if name in methods:
            if name in skip_methods:
                paths[name] = []
                method_meta[name] = {"status": "fixed_direction_calibration_failed", "step_size": None}
                continue
            direction = baseline_directions.get(name)
            if direction is None:
                method_meta[name] = {"status": "missing_direction"}
                continue
            method_step_size = float(fixed_step_sizes.get(name, step_size))
            paths[name], method_meta[name] = run_fixed_direction_path(
                model,
                input_ids,
                layer_idx,
                h0,
                position,
                p_orig,
                groups,
                direction,
                method_step_size,
                n_steps,
                stop_prob,
                sign_eps,
                name,
                apply_sign_correction=name not in fixed_step_sizes,
            )
            method_meta[name]["step_size_source"] = "fixed_direction_calibration" if name in fixed_step_sizes else "euclidean_shared"

    if "fisher_iter" in methods:
        if skip_fisher_iter:
            paths["fisher_iter"] = []
            method_meta["fisher_iter"] = {"status": "fisher_calibration_failed", "step_size": None}
        elif fisher_variant == "decomposed":
            paths["fisher_iter"], method_meta["fisher_iter"] = run_fisher_decomposed_path(
                model,
                input_ids,
                layer_idx,
                h0,
                position,
                base_ids,
                target_ids,
                p_orig,
                groups,
                J0,
                W_U,
                float(fisher_step_size if fisher_step_size is not None else step_size),
                n_steps,
                stop_prob,
                fisher_alpha_c,
                top_k,
                decomposed_c_min,
            )
        elif fisher_variant == "iterative":
            paths["fisher_iter"], method_meta["fisher_iter"] = run_fisher_iter_path(
                model,
                input_ids,
                layer_idx,
                h0,
                position,
                base_ids,
                target_ids,
                p_orig,
                groups,
                J0,
                W_U,
                float(fisher_step_size if fisher_step_size is not None else step_size),
                n_steps,
                stop_prob,
                sign_eps,
                fisher_alpha_c,
                top_k,
            )
        else:
            raise ValueError(f"Unknown fisher_variant={fisher_variant!r}.")

    return paths, method_meta
