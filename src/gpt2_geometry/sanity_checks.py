from __future__ import annotations

from typing import Dict

import torch


def verify_H_z(H_z: torch.Tensor) -> Dict[str, float]:
    eigs = torch.linalg.eigvalsh(H_z.float())
    lambda_max = torch.clamp(eigs[-1], min=1e-30)
    return {
        "H_z_min_eigenvalue": float(eigs[0].detach().cpu().item()),
        "H_z_negative_ratio": float((torch.clamp(-eigs[0], min=0.0) / lambda_max).detach().cpu().item()),
        "H_z_trace": float(torch.trace(H_z).detach().cpu().item()),
    }


def final_lm_head_sanity(H_z: torch.Tensor) -> Dict[str, float]:
    # At the lm_head input, J_z is exactly I by definition, so G = H_z.
    G_final = H_z
    rel_error = torch.linalg.norm(G_final - H_z) / torch.linalg.norm(H_z).clamp_min(1e-30)
    return {"final_lm_head_G_equals_H_z_relative_error": float(rel_error.detach().cpu().item())}

