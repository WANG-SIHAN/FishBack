from __future__ import annotations

from typing import Dict, List

import torch


def compute_pullback_fisher(J_z: torch.Tensor, H_z: torch.Tensor) -> torch.Tensor:
    """Compute ``G = J_z^T H_z J_z`` from main-paper Theorem 1."""
    G = J_z.T @ H_z @ J_z
    return 0.5 * (G + G.T)


def spectral_analysis(G: torch.Tensor, *, threshold_factor: float = 1e-8) -> Dict[str, object]:
    d = G.shape[0]
    eigs = torch.linalg.eigvalsh(G.float()).flip(0)
    lambda_max = float(torch.clamp(eigs[0], min=0.0).detach().cpu().item())
    threshold = threshold_factor * max(lambda_max, 1e-30)
    pos = eigs[eigs > threshold]
    if pos.numel() == 0:
        pos = eigs[eigs > 0]
    if pos.numel() == 0:
        lambda_min_pos = 0.0
        condition_number = float("inf")
        effective_rank = 0.0
        log_eigs: List[float] = []
        top5: List[float] = []
        bottom5: List[float] = []
    else:
        lambda_min_pos = float(pos[-1].detach().cpu().item())
        condition_number = float(lambda_max / lambda_min_pos) if lambda_min_pos > 0 else float("inf")
        weights = pos / pos.sum().clamp_min(1e-30)
        effective_rank = float(torch.exp(-torch.sum(weights * torch.log(weights.clamp_min(1e-30)))).detach().cpu().item())
        log_eigs = [float(x) for x in torch.log10(pos.clamp_min(1e-30)).detach().cpu().tolist()]
        top5 = [float(x) for x in pos[:5].detach().cpu().tolist()]
        bottom5 = [float(x) for x in pos[-5:].detach().cpu().tolist()]

    eye = torch.eye(d, device=G.device, dtype=G.dtype)
    c_opt = torch.trace(G) / d
    deviation = float((torch.linalg.norm(G - c_opt * eye) / torch.linalg.norm(G).clamp_min(1e-30)).detach().cpu().item())
    min_eig = float(eigs[-1].detach().cpu().item())
    negative_ratio = abs(min_eig) / max(lambda_max, 1e-30) if min_eig < 0 else 0.0
    return {
        "eigenvalues_log10": log_eigs,
        "condition_number": condition_number,
        "effective_rank": effective_rank,
        "kernel_dim": int(d - pos.numel()),
        "deviation_from_cI": deviation,
        "lambda_max": lambda_max,
        "lambda_min_pos": lambda_min_pos,
        "lambda_min_raw": min_eig,
        "negative_eigenvalue_ratio": float(negative_ratio),
        "top5_eigenvalues": top5,
        "bottom5_eigenvalues": bottom5,
        "n_positive_eigenvalues": int(pos.numel()),
    }
