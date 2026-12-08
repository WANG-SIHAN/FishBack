from __future__ import annotations

from typing import Dict, List

import torch

from fisher import compute_softmax_and_fisher
from model import ToyParams, compute_jacobian, forward
from steering import evaluate_steering


def estimate_local_constants(
    h0: torch.Tensor,
    c: torch.Tensor,
    params: ToyParams,
    *,
    r: float = 0.1,
    n_samples: int = 16,
    eps_fd: float = 1e-4,
) -> Dict[str, float]:
    """Estimate local derivative constants used by Appendix D's KL bound."""
    d = h0.shape[0]
    K1 = 0.0
    for _ in range(n_samples):
        direction = torch.randn(d, device=h0.device, dtype=h0.dtype)
        direction = direction / torch.linalg.norm(direction).clamp_min(1e-30)
        J_sample = compute_jacobian(h0 + r * direction, c, params)
        K1 = max(K1, float(torch.linalg.norm(J_sample, ord=2).detach().cpu().item()))

    K2 = 0.0
    J0 = compute_jacobian(h0, c, params)
    for _ in range(n_samples):
        direction = torch.randn(d, device=h0.device, dtype=h0.dtype)
        direction = direction / torch.linalg.norm(direction).clamp_min(1e-30)
        J_perturbed = compute_jacobian(h0 + eps_fd * direction, c, params)
        D2f_v = (J_perturbed - J0) / eps_fd
        K2 = max(K2, float(torch.linalg.norm(D2f_v, ord=2).detach().cpu().item()))

    M_H = 0.25
    lambda0, _, _ = forward(h0, c, params)
    _, H0, _ = compute_softmax_and_fisher(lambda0)
    L_H = 0.0
    for _ in range(n_samples):
        direction = torch.randn(lambda0.shape[0], device=h0.device, dtype=h0.dtype)
        direction = direction / torch.linalg.norm(direction).clamp_min(1e-30)
        _, H_pert, _ = compute_softmax_and_fisher(lambda0 + eps_fd * direction)
        dH = (H_pert - H0) / eps_fd
        L_H = max(L_H, float(torch.linalg.norm(dH, ord=2).detach().cpu().item()))

    return {"K1": K1, "K2": K2, "M_H": M_H, "L_H": L_H}


def compute_critical_radius(
    K1: float,
    K2: float,
    M_H: float,
    L_H: float,
    m: float,
    *,
    r: float = 0.1,
    eta_KL: float = 0.1,
) -> Dict[str, float]:
    """Evaluate the critical-radius formula of Appendix D."""
    C_KL = (
        0.5 * M_H * K1 * K2
        + 0.125 * M_H * (K2**2) * r
        + (1.0 / 6.0) * L_H * ((K1 + 0.5 * K2 * r) ** 3)
    )
    if C_KL > 0 and m > 0:
        r_KL = eta_KL * m / (2.0 * C_KL)
    else:
        r_KL = float("inf")
    return {"r_crit": min(r, r_KL), "C_KL": C_KL, "r_KL": r_KL}


def validate_critical_step(
    h0: torch.Tensor,
    delta_nat: torch.Tensor,
    c: torch.Tensor,
    params: ToyParams,
    lambda0: torch.Tensor,
    p0: torch.Tensor,
    beta_W: torch.Tensor,
    G: torch.Tensor,
    q: torch.Tensor,
    *,
    eps_crit: float,
    n_points: int = 30,
) -> List[Dict[str, float]]:
    if not torch.isfinite(torch.tensor(eps_crit)) or eps_crit <= 0:
        return []
    rows: List[Dict[str, float]] = []
    factors = torch.logspace(-2, 1, steps=n_points, device=h0.device, dtype=h0.dtype)
    for factor in factors:
        eps = float((factor * eps_crit).detach().cpu().item())
        metrics = evaluate_steering(h0, delta_nat, eps, c, params, lambda0, p0, beta_W, G, q)
        true_kl = max(abs(metrics["true_kl"]), 1e-300)
        concept = max(abs(metrics["concept_change"]), 1e-300)
        rows.append(
            {
                "eps_over_eps_crit": float(factor.detach().cpu().item()),
                "epsilon": eps,
                "kl_relative_error": abs(metrics["true_kl"] - metrics["quad_kl"]) / true_kl,
                "concept_relative_error": abs(metrics["concept_change"] - metrics["concept_linear"]) / concept,
            }
        )
    return rows
