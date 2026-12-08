from __future__ import annotations

import torch


def adaptive_alpha_from_eigs(eig_vals: torch.Tensor, alpha_c: float, *, rel_threshold: float = 1e-10) -> tuple[float, dict]:
    """Spectrum-adaptive ridge from Appendix D's scale-equivariance result.

    The rule is ``alpha = alpha_c * median(nonzero retained eigenvalues)``.
    """
    vals = torch.clamp(eig_vals.float(), min=0.0)
    if vals.numel() == 0:
        return 1e-12, {"n_positive_eigs": 0, "lambda_max": 0.0, "lambda_median_pos": None, "fallback": "empty"}
    lambda_max = vals.max()
    pos = vals[vals > rel_threshold * torch.clamp(lambda_max, min=1e-30)]
    if pos.numel() == 0:
        fallback = float(vals.mean().detach().cpu().item()) if vals.numel() else 1e-12
        return max(float(alpha_c) * fallback, 1e-12), {
            "n_positive_eigs": 0,
            "lambda_max": float(lambda_max.detach().cpu().item()),
            "lambda_median_pos": None,
            "fallback": "mean_lowrank_eig",
        }
    median_eig = pos[pos.numel() // 2]
    return max(float(alpha_c) * float(median_eig.detach().cpu().item()), 1e-12), {
        "n_positive_eigs": int(pos.numel()),
        "lambda_max": float(lambda_max.detach().cpu().item()),
        "lambda_median_pos": float(median_eig.detach().cpu().item()),
        "fallback": None,
    }


def spectral_analysis_lowrank(eig_vals: torch.Tensor, d: int) -> dict:
    eigs = torch.clamp(eig_vals.float(), min=0.0)
    if eigs.numel() == 0:
        return {
            "condition_number": 1.0,
            "effective_rank": 0.0,
            "effective_rank_over_d": 0.0,
            "participation_ratio": 0.0,
            "euclidean_deviation": 0.0,
            "lambda_max": 0.0,
            "lambda_min_positive": 0.0,
            "n_positive_eigs": 0,
            "trace_lowrank": 0.0,
            "rank": 0,
            "approximation": "randomized_lowrank",
        }
    pos = eigs[eigs > 1e-8 * torch.clamp(eigs.max(), min=1e-30)]
    if pos.numel() > 1:
        condition_number = float((pos.max() / pos.min().clamp_min(1e-30)).detach().cpu().item())
    else:
        condition_number = 1.0
    if pos.numel():
        normalized = pos / pos.sum().clamp_min(1e-30)
        effective_rank = float(torch.exp(-torch.sum(normalized * torch.log(normalized.clamp_min(1e-30)))).detach().cpu().item())
        lambda_min_pos = float(pos.min().detach().cpu().item())
        lambda_max_value = float(pos.max().detach().cpu().item())
    else:
        effective_rank = 0.0
        lambda_min_pos = 0.0
        lambda_max_value = 0.0
    denom = torch.sum(eigs**2).clamp_min(1e-30)
    participation_ratio = float(((torch.sum(eigs).clamp_min(0.0) ** 2) / denom).detach().cpu().item())
    deviation = float(max(0.0, 1.0 - participation_ratio / max(int(d), 1)) ** 0.5)
    return {
        "condition_number": condition_number,
        "effective_rank": effective_rank,
        "effective_rank_over_d": effective_rank / max(int(d), 1),
        "participation_ratio": participation_ratio,
        "euclidean_deviation": deviation,
        "lambda_max": lambda_max_value,
        "lambda_min_positive": lambda_min_pos,
        "n_positive_eigs": int(pos.numel()),
        "trace_lowrank": float(torch.sum(eigs).detach().cpu().item()),
        "rank": int(eigs.numel()),
        "approximation": "randomized_lowrank",
    }
