from __future__ import annotations

import torch


def compute_H_z(logits: torch.Tensor, W_U: torch.Tensor, *, top_k: int = 5000) -> tuple[torch.Tensor, dict]:
    """Return the centered top-K output Fisher in final-hidden-state space.

    If ``S`` is the retained vocabulary and ``p_S`` is renormalized on it,
    this evaluates

        H_z = W_S^T (diag(p_S) - p_S p_S^T) W_S.

    The subtraction of ``outer(phi, phi)`` is the centering term; omitting it
    would compute an uncentered second moment rather than a Fisher matrix.
    This is the "Fisher" pillar of Appendix E and the output metric pulled
    back in Theorem 1 of the main paper.
    """
    p = torch.softmax(logits.float(), dim=0)
    k = min(int(top_k), p.numel())
    top_values, top_indices = torch.topk(p, k)
    coverage = float(top_values.sum().detach().cpu().item())
    p_top = top_values / top_values.sum().clamp_min(1e-30)
    W_top = W_U[top_indices, :].float()
    scaled_W = torch.sqrt(p_top).unsqueeze(1) * W_top
    moment2 = scaled_W.T @ scaled_W
    phi = (p_top.unsqueeze(1) * W_top).sum(dim=0)
    H_z = moment2 - torch.outer(phi, phi)
    return 0.5 * (H_z + H_z.T), {"top_k": int(k), "top_k_probability_mass": coverage}


def compute_H_z_from_probs(p: torch.Tensor, W_U: torch.Tensor, *, top_k: int = 5000) -> torch.Tensor:
    k = min(int(top_k), p.numel())
    top_values, top_indices = torch.topk(p.float(), k)
    p_top = top_values / top_values.sum().clamp_min(1e-30)
    W_top = W_U[top_indices, :].float()
    scaled_W = torch.sqrt(p_top).unsqueeze(1) * W_top
    moment2 = scaled_W.T @ scaled_W
    phi = (p_top.unsqueeze(1) * W_top).sum(dim=0)
    H_z = moment2 - torch.outer(phi, phi)
    return 0.5 * (H_z + H_z.T)


def adaptive_alpha_from_G(G: torch.Tensor, alpha_c: float, *, rel_threshold: float = 1e-10) -> tuple[float, dict]:
    """Set ``alpha = alpha_c * median(nonzero spectrum(G))``.

    Scaling the regularizer with the local spectrum makes the regularized
    inverse equivariant to an overall rescaling of the metric
    (Appendix D, Proposition on scale equivariance).
    """
    G = 0.5 * (G.float() + G.float().T)
    eigs = torch.linalg.eigvalsh(G)
    lambda_max = torch.clamp(eigs[-1], min=0.0)
    pos = eigs[eigs > rel_threshold * torch.clamp(lambda_max, min=1e-30)]
    if pos.numel() == 0:
        fallback = float((torch.trace(G) / G.shape[0]).detach().cpu().item())
        return max(float(alpha_c) * fallback, 1e-12), {
            "n_positive_eigs": 0,
            "lambda_max": float(lambda_max.detach().cpu().item()),
            "lambda_median_pos": None,
            "fallback": "trace_over_d",
        }
    median_eig = pos[pos.numel() // 2]
    return max(float(alpha_c) * float(median_eig.detach().cpu().item()), 1e-12), {
        "n_positive_eigs": int(pos.numel()),
        "lambda_max": float(lambda_max.detach().cpu().item()),
        "lambda_median_pos": float(median_eig.detach().cpu().item()),
        "fallback": None,
    }


def spectral_analysis(G: torch.Tensor) -> dict:
    G = 0.5 * (G.float() + G.float().T)
    eigs = torch.linalg.eigvalsh(G)
    eigs_desc = torch.flip(eigs, dims=[0])
    lambda_max = torch.clamp(eigs_desc[0], min=0.0)
    pos = eigs_desc[eigs_desc > 1e-8 * torch.clamp(lambda_max, min=1e-30)]
    if pos.numel() > 1:
        condition_number = float((pos[0] / pos[-1].clamp_min(1e-30)).detach().cpu().item())
    else:
        condition_number = 1.0
    if pos.numel():
        normalized = pos / pos.sum().clamp_min(1e-30)
        effective_rank = float(torch.exp(-torch.sum(normalized * torch.log(normalized.clamp_min(1e-30)))).detach().cpu().item())
        lambda_min_pos = float(pos[-1].detach().cpu().item())
        lambda_max_value = float(pos[0].detach().cpu().item())
    else:
        effective_rank = 0.0
        lambda_min_pos = 0.0
        lambda_max_value = 0.0
    denom = torch.sum(eigs_desc**2).clamp_min(1e-30)
    participation_ratio = float(((torch.sum(eigs_desc).clamp_min(0.0) ** 2) / denom).detach().cpu().item())
    d = G.shape[0]
    deviation = float(max(0.0, 1.0 - participation_ratio / d) ** 0.5)
    return {
        "condition_number": condition_number,
        "effective_rank": effective_rank,
        "effective_rank_over_d": effective_rank / d,
        "participation_ratio": participation_ratio,
        "euclidean_deviation": deviation,
        "lambda_max": lambda_max_value,
        "lambda_min_pos": lambda_min_pos,
        "n_positive_eigs": int(pos.numel()),
        "trace": float(torch.trace(G).detach().cpu().item()),
        "fro_norm": float(torch.linalg.norm(G, ord="fro").detach().cpu().item()),
        "op_norm": float(torch.linalg.norm(G, ord=2).detach().cpu().item()),
    }
