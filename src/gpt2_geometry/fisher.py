from __future__ import annotations

from typing import Dict, Tuple

import torch


def compute_H_z(logits: torch.Tensor, W_U: torch.Tensor, *, top_k: int = 5000) -> Tuple[torch.Tensor, Dict[str, object]]:
    """Centered top-K final-state Fisher (Appendix E, Fisher pillar)."""
    p = torch.softmax(logits.float(), dim=0)
    k = min(top_k, p.numel())
    top_values, top_indices = torch.topk(p, k)
    coverage = float(top_values.sum().detach().cpu().item())
    p_top = top_values / top_values.sum().clamp_min(1e-30)
    W_top = W_U[top_indices, :].float()
    scaled_W = torch.sqrt(p_top).unsqueeze(1) * W_top
    moment2 = scaled_W.T @ scaled_W
    phi = (p_top.unsqueeze(1) * W_top).sum(dim=0)
    H_z = moment2 - torch.outer(phi, phi)
    H_z = 0.5 * (H_z + H_z.T)
    metadata = {
        "top_k": int(k),
        "top_k_probability_mass": coverage,
        "top_indices_head": [int(x) for x in top_indices[:10].detach().cpu().tolist()],
        "top_probs_head": [float(x) for x in top_values[:10].detach().cpu().tolist()],
    }
    return H_z, metadata
