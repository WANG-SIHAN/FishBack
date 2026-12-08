from __future__ import annotations

from typing import Dict, Iterable, List

import torch

from fisher import true_kl_from_probs
from model import ToyParams, forward


EPSILONS = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0]
RHO_TARGETS = [0.1, 0.5, 1.0, 2.0, 5.0]


def normalized(vector: torch.Tensor, *, eps: float = 1e-30) -> torch.Tensor:
    return vector / torch.linalg.norm(vector).clamp_min(eps)


def compute_directions(G: torch.Tensor, q: torch.Tensor, *, alpha: float = 1e-6):
    """Return regularized Theorem-2 and Euclidean unit directions.

    The unconstrained scale in main-paper Eq. (6) is supplied later by the
    equal-concept target search.
    """
    d = G.shape[0]
    eye = torch.eye(d, device=G.device, dtype=G.dtype)
    delta_nat = torch.linalg.solve(G + alpha * eye, q)
    delta_euc = q.clone()
    return normalized(delta_nat), normalized(delta_euc)


def evaluate_steering(
    h0: torch.Tensor,
    delta: torch.Tensor,
    epsilon: float,
    c: torch.Tensor,
    params: ToyParams,
    lambda0: torch.Tensor,
    p0: torch.Tensor,
    beta_W: torch.Tensor,
    G: torch.Tensor,
    q: torch.Tensor,
) -> Dict[str, float]:
    dh = epsilon * delta
    lambda_new, _, _ = forward(h0 + dh, c, params)
    p_new = torch.softmax(lambda_new, dim=0)
    true_kl = true_kl_from_probs(p0, p_new)
    quad_kl = 0.5 * (dh @ G @ dh)
    concept_change = beta_W @ (lambda_new - lambda0)
    concept_linear = epsilon * (q @ delta)
    return {
        "epsilon": float(epsilon),
        "true_kl": float(true_kl.detach().cpu().item()),
        "quad_kl": float(quad_kl.detach().cpu().item()),
        "concept_change": float(concept_change.detach().cpu().item()),
        "concept_linear": float(concept_linear.detach().cpu().item()),
    }


def sweep_direction(
    h0: torch.Tensor,
    delta: torch.Tensor,
    c: torch.Tensor,
    params: ToyParams,
    lambda0: torch.Tensor,
    p0: torch.Tensor,
    beta_W: torch.Tensor,
    G: torch.Tensor,
    q: torch.Tensor,
    epsilons: Iterable[float] = EPSILONS,
) -> List[Dict[str, float]]:
    return [
        evaluate_steering(h0, delta, eps, c, params, lambda0, p0, beta_W, G, q)
        for eps in epsilons
    ]


def concept_change_for_epsilon(
    h0: torch.Tensor,
    delta: torch.Tensor,
    epsilon: float,
    c: torch.Tensor,
    params: ToyParams,
    lambda0: torch.Tensor,
    beta_W: torch.Tensor,
) -> float:
    lambda_new, _, _ = forward(h0 + epsilon * delta, c, params)
    return float((beta_W @ (lambda_new - lambda0)).detach().cpu().item())


def find_epsilon_for_target_concept(
    h0: torch.Tensor,
    delta: torch.Tensor,
    target_rho: float,
    c: torch.Tensor,
    params: ToyParams,
    lambda0: torch.Tensor,
    beta_W: torch.Tensor,
    *,
    initial_hi: float = 1.0,
    max_hi: float = 80.0,
    iters: int = 60,
) -> Dict[str, object]:
    slope_eps = 1e-6
    slope = concept_change_for_epsilon(h0, delta, slope_eps, c, params, lambda0, beta_W) / slope_eps
    if slope <= 0:
        return {"reached": False, "epsilon": None, "reason": "non_positive_initial_slope"}

    lo, hi = 0.0, initial_hi
    concept_hi = concept_change_for_epsilon(h0, delta, hi, c, params, lambda0, beta_W)
    while concept_hi < target_rho and hi < max_hi:
        hi *= 2.0
        concept_hi = concept_change_for_epsilon(h0, delta, hi, c, params, lambda0, beta_W)
    if concept_hi < target_rho:
        return {
            "reached": False,
            "epsilon": None,
            "reason": "target_not_bracketed",
            "max_concept": concept_hi,
        }

    previous = 0.0
    monotone_ok = True
    for grid_eps in torch.linspace(0.0, hi, steps=12, device=h0.device, dtype=h0.dtype)[1:]:
        concept = concept_change_for_epsilon(
            h0, delta, float(grid_eps.item()), c, params, lambda0, beta_W
        )
        if concept + 1e-9 < previous:
            monotone_ok = False
            break
        previous = concept
    if not monotone_ok:
        return {"reached": False, "epsilon": None, "reason": "non_monotone_bracket"}

    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        concept_mid = concept_change_for_epsilon(h0, delta, mid, c, params, lambda0, beta_W)
        if concept_mid < target_rho:
            lo = mid
        else:
            hi = mid
    return {"reached": True, "epsilon": 0.5 * (lo + hi), "reason": None}


def equal_concept_comparison(
    h0: torch.Tensor,
    delta_nat: torch.Tensor,
    delta_euc: torch.Tensor,
    c: torch.Tensor,
    params: ToyParams,
    lambda0: torch.Tensor,
    p0: torch.Tensor,
    beta_W: torch.Tensor,
    G: torch.Tensor,
    q: torch.Tensor,
    targets: Iterable[float] = RHO_TARGETS,
) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for rho in targets:
        eps_nat = find_epsilon_for_target_concept(h0, delta_nat, rho, c, params, lambda0, beta_W)
        eps_euc = find_epsilon_for_target_concept(h0, delta_euc, rho, c, params, lambda0, beta_W)
        row: Dict[str, object] = {"rho_target": float(rho), "nat_reached": eps_nat["reached"], "euc_reached": eps_euc["reached"]}
        if eps_nat["reached"] and eps_euc["reached"]:
            nat = evaluate_steering(h0, delta_nat, float(eps_nat["epsilon"]), c, params, lambda0, p0, beta_W, G, q)
            euc = evaluate_steering(h0, delta_euc, float(eps_euc["epsilon"]), c, params, lambda0, p0, beta_W, G, q)
            row.update(
                {
                    "eps_nat": nat["epsilon"],
                    "kl_nat": nat["true_kl"],
                    "eps_euc": euc["epsilon"],
                    "kl_euc": euc["true_kl"],
                    "kl_ratio": euc["true_kl"] / max(nat["true_kl"], 1e-300),
                    "concept_nat": nat["concept_change"],
                    "concept_euc": euc["concept_change"],
                }
            )
        else:
            row.update(
                {
                    "eps_nat": eps_nat["epsilon"],
                    "eps_euc": eps_euc["epsilon"],
                    "reason_nat": eps_nat["reason"],
                    "reason_euc": eps_euc["reason"],
                }
            )
        rows.append(row)
    return rows
