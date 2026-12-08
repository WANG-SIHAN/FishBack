from __future__ import annotations

from typing import Dict, List

import torch


def compute_softmax_and_fisher(lambda_vec: torch.Tensor):
    """Exact categorical Fisher ``diag(p) - p p^T`` in logit space."""
    p = torch.softmax(lambda_vec, dim=0)
    H = torch.diag(p) - torch.outer(p, p)
    phi = p.clone()
    return p, H, phi


def true_kl_from_probs(p0: torch.Tensor, p_new: torch.Tensor) -> torch.Tensor:
    return torch.sum(p0 * (torch.log(p0.clamp_min(1e-300)) - torch.log(p_new.clamp_min(1e-300))))


def pullback_metric(J: torch.Tensor, H: torch.Tensor) -> torch.Tensor:
    """Construct the pullback metric ``G = J^T H J`` (main Theorem 1)."""
    G = J.T @ H @ J
    return 0.5 * (G + G.T)


def tensor_list(tensor: torch.Tensor) -> List[float]:
    return [float(x) for x in tensor.detach().cpu().reshape(-1).tolist()]


def spectral_summary(G: torch.Tensor, *, tol_factor: float = 1e-10) -> Dict[str, object]:
    d = G.shape[0]
    eigs = torch.linalg.eigvalsh(0.5 * (G + G.T)).flip(0)
    lambda_max = float(torch.clamp(eigs[0], min=0.0).item()) if eigs.numel() else 0.0
    threshold = tol_factor * max(lambda_max, 1.0)
    positive = eigs[eigs > threshold]
    kernel_dim = int(d - positive.numel())
    if positive.numel() == 0:
        condition_number = float("inf")
        effective_rank = 0.0
        min_positive = 0.0
    else:
        min_positive = float(positive[-1].item())
        condition_number = float(lambda_max / min_positive) if min_positive > 0 else float("inf")
        weights = positive / positive.sum()
        effective_rank = float(torch.exp(-torch.sum(weights * torch.log(weights.clamp_min(1e-300)))).item())
    c_opt = torch.trace(G) / d
    denom = torch.linalg.norm(G).clamp_min(1e-30)
    deviation = float((torch.linalg.norm(G - c_opt * torch.eye(d, device=G.device, dtype=G.dtype)) / denom).item())
    return {
        "eigenvalues": tensor_list(eigs),
        "condition_number": condition_number,
        "effective_rank": effective_rank,
        "deviation_from_cI": deviation,
        "kernel_dim": kernel_dim,
        "min_positive_eigenvalue": min_positive,
        "max_eigenvalue": lambda_max,
    }
