from __future__ import annotations

from typing import Dict

import numpy as np
import torch

from fisher import true_kl_from_probs
from model import ToyParams, forward


RHO_OPT_VALUES = [0.1, 0.5, 1.0]


def orthogonal_complement(q: torch.Tensor) -> torch.Tensor:
    _, _, vh = torch.linalg.svd(q.reshape(1, -1), full_matrices=True)
    return vh[1:].T.contiguous()


def numerical_optimal_lbfgs(
    h0: torch.Tensor,
    q: torch.Tensor,
    rho: float,
    c: torch.Tensor,
    params: ToyParams,
    p0: torch.Tensor,
    *,
    max_iter: int = 80,
) -> Dict[str, object]:
    """Numerically solve the exact equal-concept KL problem.

    The affine parameterization enforces ``q^T delta_h = rho`` exactly.  This
    provides the nonlinear comparator for Theorem 2 in the Appendix-D
    synthetic study.
    """
    q_norm_sq = torch.dot(q, q).clamp_min(1e-30)
    P_perp = orthogonal_complement(q)
    delta_fixed = (rho / q_norm_sq) * q
    if P_perp.shape[1] == 0:
        delta_opt = delta_fixed
        lambda_new, _, _ = forward(h0 + delta_opt, c, params)
        kl = true_kl_from_probs(p0, torch.softmax(lambda_new, dim=0))
        return {
            "success": True,
            "direction": delta_opt / torch.linalg.norm(delta_opt).clamp_min(1e-30),
            "delta": delta_opt,
            "kl": float(kl.detach().cpu().item()),
            "iterations": 0,
            "final_grad_norm": 0.0,
        }

    t = torch.zeros(P_perp.shape[1], device=h0.device, dtype=h0.dtype, requires_grad=True)
    optimizer = torch.optim.LBFGS(
        [t],
        max_iter=max_iter,
        line_search_fn="strong_wolfe",
        tolerance_grad=1e-10,
        tolerance_change=1e-12,
    )

    log_p0 = torch.log(p0.clamp_min(1e-300)).detach()
    closure_calls = 0

    def closure():
        nonlocal closure_calls
        optimizer.zero_grad(set_to_none=True)
        delta_h = delta_fixed + P_perp @ t
        lambda_new, _, _ = forward(h0 + delta_h, c, params)
        log_p_new = torch.log_softmax(lambda_new, dim=0)
        kl = torch.sum(p0.detach() * (log_p0 - log_p_new))
        kl.backward()
        closure_calls += 1
        return kl

    optimizer.step(closure)
    with torch.no_grad():
        delta_opt = delta_fixed + P_perp @ t
        direction = delta_opt / torch.linalg.norm(delta_opt).clamp_min(1e-30)
        lambda_new, _, _ = forward(h0 + delta_opt, c, params)
        final_loss = true_kl_from_probs(p0, torch.softmax(lambda_new, dim=0))
        grad_norm = 0.0 if t.grad is None else float(torch.linalg.norm(t.grad).detach().cpu().item())
    return {
        "success": bool(torch.isfinite(final_loss).item()),
        "direction": direction.detach(),
        "delta": delta_opt.detach(),
        "kl": float(final_loss.detach().cpu().item()),
        "delta_norm": float(torch.linalg.norm(delta_opt).detach().cpu().item()),
        "constraint_value": float(torch.dot(q, delta_opt).detach().cpu().item()),
        "iterations": closure_calls,
        "final_grad_norm": grad_norm,
    }


def numerical_optimal_scipy(
    h0: torch.Tensor,
    q: torch.Tensor,
    rho: float,
    c: torch.Tensor,
    params: ToyParams,
    p0: torch.Tensor,
) -> Dict[str, object]:
    from scipy.optimize import minimize

    cpu = torch.device("cpu")
    cpu_params = ToyParams(
        W_Q=params.W_Q.detach().to(cpu),
        W_K=params.W_K.detach().to(cpu),
        W_V=params.W_V.detach().to(cpu),
        W_O=params.W_O.detach().to(cpu),
        W_U=params.W_U.detach().to(cpu),
        d_k=params.d_k,
    )
    h0_cpu = h0.detach().to(cpu)
    c_cpu = c.detach().to(cpu)
    p0_cpu = p0.detach().to(cpu)
    q_cpu = q.detach().to(cpu)
    q_np = q_cpu.numpy()
    q_norm_sq = float(np.dot(q_np, q_np))
    if q_norm_sq <= 1e-30:
        return {"success": False, "reason": "zero_q"}

    _, _, vh = np.linalg.svd(q_np.reshape(1, -1), full_matrices=True)
    P_perp = vh[1:].T
    delta_fixed = (rho / q_norm_sq) * q_np

    def objective(t):
        delta = torch.tensor(delta_fixed + P_perp @ t, dtype=h0_cpu.dtype)
        lambda_new, _, _ = forward(h0_cpu + delta, c_cpu, cpu_params)
        p_new = torch.softmax(lambda_new, dim=0)
        return float(true_kl_from_probs(p0_cpu, p_new).item())

    result = minimize(objective, np.zeros(P_perp.shape[1]), method="L-BFGS-B", options={"maxiter": 120})
    delta_opt = torch.tensor(delta_fixed + P_perp @ result.x, device=h0.device, dtype=h0.dtype)
    return {
        "success": bool(result.success),
        "direction": delta_opt / torch.linalg.norm(delta_opt).clamp_min(1e-30),
        "kl": float(result.fun),
        "message": str(result.message),
    }
