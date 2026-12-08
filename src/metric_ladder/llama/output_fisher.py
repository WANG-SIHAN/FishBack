from __future__ import annotations

import math

import torch


def build_output_fisher_factor(
    logits: torch.Tensor,
    W_U: torch.Tensor,
    *,
    top_k: int,
    softcap: float | None = None,
) -> tuple[torch.Tensor, dict]:
    """Return W_tilde such that the truncated output Fisher is W_tilde.T @ W_tilde."""
    p = torch.softmax(logits.detach().float(), dim=0)
    k = min(int(top_k), int(p.numel()))
    top_values, top_indices = torch.topk(p, k)
    p_top = top_values / top_values.sum().clamp_min(1e-30)
    W_top = W_U.detach()[top_indices, :].to(device=logits.device, dtype=torch.float32)

    if softcap is not None and float(softcap) > 0.0:
        logits_top = logits.detach().float()[top_indices]
        derivative = 1.0 - (logits_top / float(softcap)) ** 2
        W_eff = derivative.clamp_min(1e-6).unsqueeze(1) * W_top
    else:
        W_eff = W_top

    mean_w = torch.sum(p_top.unsqueeze(1) * W_eff, dim=0)
    factor = torch.sqrt(p_top).unsqueeze(1) * (W_eff - mean_w.unsqueeze(0))
    trace = torch.sum(factor * factor)
    return factor.contiguous(), {
        "top_k": int(k),
        "top_k_probability_mass": float(top_values.sum().detach().cpu().item()),
        "space": "z_topk",
        "factor_shape": [int(factor.shape[0]), int(factor.shape[1])],
        "H_trace_from_factor": float(trace.detach().cpu().item()),
        "softcap": None if softcap is None else float(softcap),
    }


def adaptive_alpha_from_factor(
    factor: torch.Tensor,
    alpha_c: float,
    *,
    rel_threshold: float = 1e-10,
    return_gram: bool = False,
):
    """Use the median numerically-positive eigenvalue of factor.T @ factor."""
    factor = factor.float()
    if factor.shape[0] <= factor.shape[1]:
        gram = factor @ factor.T
        eig_space = "dual"
    else:
        gram = factor.T @ factor
        eig_space = "primal"
    gram = 0.5 * (gram + gram.T)
    eig_vals = torch.clamp(torch.linalg.eigvalsh(gram), min=0.0)
    if eig_vals.numel() == 0:
        result = (1e-12, {
            "n_positive_eigs": 0,
            "lambda_max": 0.0,
            "lambda_median_pos": None,
            "fallback": "empty",
            "eigenvalue_space": eig_space,
        })
        return (*result, gram) if return_gram else result

    lambda_max = eig_vals.max()
    threshold = float(rel_threshold) * torch.clamp(lambda_max, min=1e-30)
    positive = eig_vals[eig_vals > threshold]
    if positive.numel() == 0:
        fallback = float(eig_vals.mean().detach().cpu().item())
        alpha = max(float(alpha_c) * fallback, 1e-12)
        result = (alpha, {
            "n_positive_eigs": 0,
            "lambda_max": float(lambda_max.detach().cpu().item()),
            "lambda_median_pos": None,
            "fallback": "mean_eigenvalue",
            "eigenvalue_space": eig_space,
        })
        return (*result, gram) if return_gram else result

    median_eig = positive[positive.numel() // 2]
    alpha = max(float(alpha_c) * float(median_eig.detach().cpu().item()), 1e-12)
    result = (alpha, {
        "n_positive_eigs": int(positive.numel()),
        "lambda_max": float(lambda_max.detach().cpu().item()),
        "lambda_min_positive": float(positive.min().detach().cpu().item()),
        "lambda_median_pos": float(median_eig.detach().cpu().item()),
        "fallback": None,
        "eigenvalue_space": eig_space,
    })
    return (*result, gram) if return_gram else result


def _spd_solve(matrix: torch.Tensor, rhs: torch.Tensor) -> tuple[torch.Tensor, str, int]:
    chol, info = torch.linalg.cholesky_ex(matrix)
    info_value = int(info.max().detach().cpu().item())
    if info_value == 0:
        solution = torch.cholesky_solve(rhs.unsqueeze(1), chol).squeeze(1)
        return solution, "cholesky", info_value
    solution = torch.linalg.solve(matrix, rhs)
    return solution, "symmetric_solve_fallback", info_value


def solve_output_fisher(
    factor: torch.Tensor,
    q: torch.Tensor,
    alpha: float,
    *,
    solver: str = "auto",
    precomputed_gram: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict]:
    """Exactly solve (factor.T @ factor + alpha I) delta = q.

    ``auto`` uses the smaller algebraic system. For 8B models this is the
    requested dual Woodbury solve; for GPT-2 with K>d it is the equivalent
    exact primal solve and avoids an unnecessarily large K-by-K factorization.
    """
    if not math.isfinite(float(alpha)) or float(alpha) <= 0.0:
        raise ValueError(f"alpha must be finite and positive, got {alpha}.")
    factor = factor.float()
    q = q.detach().float().to(device=factor.device)
    if q.ndim != 1 or q.numel() != factor.shape[1]:
        raise ValueError(f"q shape {tuple(q.shape)} is incompatible with factor {tuple(factor.shape)}.")

    if solver not in {"auto", "woodbury", "direct"}:
        raise ValueError(f"Unknown Output Fisher solver: {solver}")
    selected = solver
    if selected == "auto":
        selected = "woodbury" if factor.shape[0] < factor.shape[1] else "direct"

    if selected == "woodbury":
        gram = (
            precomputed_gram
            if precomputed_gram is not None and tuple(precomputed_gram.shape) == (factor.shape[0], factor.shape[0])
            else factor @ factor.T
        )
        matrix = 0.5 * (gram + gram.T)
        matrix.diagonal().add_(float(alpha))
        y = factor @ q
        x, solve_status, chol_info = _spd_solve(matrix, y)
        delta = (q - factor.T @ x) / float(alpha)
        linear_system_dimension = int(factor.shape[0])
    else:
        H = (
            precomputed_gram
            if precomputed_gram is not None and tuple(precomputed_gram.shape) == (factor.shape[1], factor.shape[1])
            else factor.T @ factor
        )
        matrix = 0.5 * (H + H.T)
        matrix.diagonal().add_(float(alpha))
        delta, solve_status, chol_info = _spd_solve(matrix, q)
        linear_system_dimension = int(factor.shape[1])

    if not bool(torch.isfinite(delta).all().detach().cpu().item()):
        raise RuntimeError("Output Fisher solve returned non-finite values.")
    residual = float(alpha) * delta + factor.T @ (factor @ delta) - q
    rel_residual = torch.linalg.norm(residual) / torch.linalg.norm(q).clamp_min(1e-30)
    return delta.float(), {
        "solver_requested": solver,
        "solver_used": selected,
        "solve_status": solve_status,
        "cholesky_info": int(chol_info),
        "linear_system_dimension": linear_system_dimension,
        "relative_residual": float(rel_residual.detach().cpu().item()),
    }


def apply_c_min_decomposition(
    raw_direction: torch.Tensor,
    q: torch.Tensor,
    *,
    c_min: float,
    eps: float = 1e-10,
) -> tuple[torch.Tensor, dict]:
    if not (0.0 <= float(c_min) <= 1.0):
        raise ValueError("c_min must lie in [0, 1].")
    raw = raw_direction.float()
    q = q.float().to(device=raw.device)
    q_norm = torch.linalg.norm(q)
    if not bool(torch.isfinite(q_norm).detach().cpu().item()) or float(q_norm.detach().cpu().item()) <= eps:
        raise RuntimeError("Cannot decompose Output Fisher direction around a zero/non-finite q.")
    q_hat = q / q_norm.clamp_min(eps)
    parallel_coeff = torch.dot(raw, q_hat)
    perpendicular = raw - parallel_coeff * q_hat
    perp_norm = torch.linalg.norm(perpendicular)
    is_degenerate = (
        not bool(torch.isfinite(perp_norm).detach().cpu().item())
        or float(perp_norm.detach().cpu().item()) < eps
    )
    if is_degenerate:
        direction = q_hat
    else:
        orth_weight = max(0.0, 1.0 - float(c_min) ** 2) ** 0.5
        direction = float(c_min) * q_hat + orth_weight * perpendicular / perp_norm.clamp_min(eps)
        direction = direction / torch.linalg.norm(direction).clamp_min(eps)
        if float(torch.dot(direction, q_hat).detach().cpu().item()) < 0.0:
            direction = -direction
    concept_efficiency = float(torch.dot(direction, q_hat).detach().cpu().item())
    return direction.float(), {
        "requested_c_min": float(c_min),
        "concept_efficiency": concept_efficiency,
        "parallel_coeff": float(parallel_coeff.detach().cpu().item()),
        "perp_norm": None if is_degenerate else float(perp_norm.detach().cpu().item()),
        "is_degenerate": bool(is_degenerate),
        "q_norm": float(q_norm.detach().cpu().item()),
    }


def output_fisher_direction(
    logits: torch.Tensor,
    W_U: torch.Tensor,
    q: torch.Tensor,
    *,
    top_k: int,
    alpha_c: float,
    c_min: float,
    solver: str = "auto",
    softcap: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    factor, factor_meta = build_output_fisher_factor(
        logits,
        W_U,
        top_k=top_k,
        softcap=softcap,
    )
    alpha, alpha_meta, gram = adaptive_alpha_from_factor(
        factor,
        alpha_c=alpha_c,
        return_gram=True,
    )
    raw_direction, solve_meta = solve_output_fisher(
        factor,
        q,
        alpha,
        solver=solver,
        precomputed_gram=gram,
    )
    direction, decomposition_meta = apply_c_min_decomposition(raw_direction, q, c_min=c_min)
    return direction, raw_direction, {
        "alpha": float(alpha),
        "alpha_meta": alpha_meta,
        "factor": factor_meta,
        "solve": solve_meta,
        **decomposition_meta,
    }


def cosine_similarity(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-30) -> float:
    a = a.detach().float()
    b = b.detach().float().to(device=a.device)
    denom = torch.linalg.norm(a) * torch.linalg.norm(b)
    if not bool(torch.isfinite(denom).detach().cpu().item()) or float(denom.detach().cpu().item()) <= eps:
        raise RuntimeError("Cosine similarity received a zero/non-finite direction.")
    value = torch.dot(a, b) / denom
    return float(torch.clamp(value, min=-1.0, max=1.0).detach().cpu().item())


def validate_factor_against_matrix(factor: torch.Tensor, H: torch.Tensor) -> dict:
    reconstructed = factor.float().T @ factor.float()
    H = H.float().to(device=reconstructed.device)
    rel_error = torch.linalg.norm(reconstructed - H) / torch.linalg.norm(H).clamp_min(1e-30)
    return {
        "relative_error": float(rel_error.detach().cpu().item()),
        "passed": bool(float(rel_error.detach().cpu().item()) < 1e-6),
    }


def validate_woodbury_against_direct(
    factor: torch.Tensor,
    q: torch.Tensor,
    *,
    alpha_c: float,
    max_rows: int = 128,
) -> dict:
    """Audit both exact formulas on an actual GPT-2 factor subproblem."""
    k = min(int(max_rows), int(factor.shape[0]))
    factor64 = factor[:k].detach().to(dtype=torch.float64)
    q64 = q.detach().to(device=factor64.device, dtype=torch.float64)
    gram = factor64 @ factor64.T
    eig_vals = torch.clamp(torch.linalg.eigvalsh(0.5 * (gram + gram.T)), min=0.0)
    positive = eig_vals[eig_vals > 1e-10 * eig_vals.max().clamp_min(1e-30)]
    if positive.numel() == 0:
        raise RuntimeError("Woodbury validation subproblem has no positive eigenvalues.")
    alpha = max(float(alpha_c) * float(positive[positive.numel() // 2].detach().cpu().item()), 1e-12)

    d = factor64.shape[1]
    direct_matrix = factor64.T @ factor64 + alpha * torch.eye(d, device=factor64.device, dtype=torch.float64)
    direct = torch.linalg.solve(direct_matrix, q64)
    dual_matrix = factor64 @ factor64.T + alpha * torch.eye(k, device=factor64.device, dtype=torch.float64)
    dual = (q64 - factor64.T @ torch.linalg.solve(dual_matrix, factor64 @ q64)) / alpha
    rel_error = torch.linalg.norm(direct - dual) / torch.linalg.norm(direct).clamp_min(1e-30)
    value = float(rel_error.detach().cpu().item())
    return {
        "factor_rows_used": int(k),
        "hidden_dimension": int(d),
        "alpha": float(alpha),
        "relative_error": value,
        "threshold": 1e-6,
        "passed": bool(value < 1e-6),
    }
