from __future__ import annotations

from typing import Sequence

import torch

from forward import forward_with_hook_grad


def normalize(vec: torch.Tensor, eps: float = 1e-30) -> torch.Tensor:
    norm = torch.linalg.norm(vec.float())
    if not torch.isfinite(norm) or norm <= eps:
        raise RuntimeError("Cannot normalize zero or non-finite vector.")
    return vec / norm.to(device=vec.device, dtype=vec.dtype)


def build_concept_id_tensors(groups: Sequence[dict], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    base_ids = []
    target_ids = []
    for group in groups:
        base_ids.extend(int(x) for x in group["base_token_ids"])
        target_ids.extend(int(x) for x in group["target_token_ids"])
    if not base_ids or not target_ids:
        raise RuntimeError("Empty base/target concept ids.")
    return (
        torch.tensor(base_ids, device=device, dtype=torch.long),
        torch.tensor(target_ids, device=device, dtype=torch.long),
    )


def concept_probability_from_probs(p: torch.Tensor, groups: Sequence[dict]) -> tuple[float, float, float]:
    base_mass = torch.tensor(0.0, device=p.device)
    target_mass = torch.tensor(0.0, device=p.device)
    for group in groups:
        base_idx = torch.tensor(group["base_token_ids"], device=p.device, dtype=torch.long)
        target_idx = torch.tensor(group["target_token_ids"], device=p.device, dtype=torch.long)
        if base_idx.numel():
            base_mass = base_mass + torch.sum(p[base_idx])
        if target_idx.numel():
            target_mass = target_mass + torch.sum(p[target_idx])
    denom = (base_mass + target_mass).clamp_min(1e-30)
    return (
        float((target_mass / denom).detach().cpu().item()),
        float(base_mass.detach().cpu().item()),
        float(target_mass.detach().cpu().item()),
    )


def differentiable_concept_prob(logits: torch.Tensor, base_ids: torch.Tensor, target_ids: torch.Tensor) -> torch.Tensor:
    p = torch.softmax(logits.float(), dim=0)
    prob_base = torch.sum(p[base_ids])
    prob_target = torch.sum(p[target_ids])
    return prob_target / (prob_base + prob_target).clamp_min(1e-30)


def compute_concept_gradient(
    model,
    input_ids: torch.Tensor,
    layer_idx: int,
    h_current: torch.Tensor,
    position: int,
    base_ids: torch.Tensor,
    target_ids: torch.Tensor,
) -> tuple[torch.Tensor, float]:
    h = h_current.detach().clone().requires_grad_(True)
    logits, _ = forward_with_hook_grad(model, input_ids, layer_idx, h, position)
    pw = differentiable_concept_prob(logits, base_ids, target_ids)
    grad = torch.autograd.grad(pw, h, retain_graph=False, create_graph=False)[0]
    return grad.detach().float(), float(pw.detach().cpu().item())


def compute_concept_gradient_and_logits(
    model,
    input_ids: torch.Tensor,
    layer_idx: int,
    h_current: torch.Tensor,
    position: int,
    base_ids: torch.Tensor,
    target_ids: torch.Tensor,
) -> tuple[torch.Tensor, float, torch.Tensor]:
    """Compute q and retain the logits from the same VJP forward pass."""
    h = h_current.detach().clone().requires_grad_(True)
    logits, _ = forward_with_hook_grad(model, input_ids, layer_idx, h, position)
    pw = differentiable_concept_prob(logits, base_ids, target_ids)
    grad = torch.autograd.grad(pw, h, retain_graph=False, create_graph=False)[0]
    return (
        grad.detach().float(),
        float(pw.detach().cpu().item()),
        logits.detach().float(),
    )


def compute_z_concept_gradient(logits_from_z, z_current: torch.Tensor, base_ids: torch.Tensor, target_ids: torch.Tensor) -> tuple[torch.Tensor, float]:
    z = z_current.detach().clone().requires_grad_(True)
    logits = logits_from_z(z)
    pw = differentiable_concept_prob(logits, base_ids, target_ids)
    grad = torch.autograd.grad(pw, z, retain_graph=False, create_graph=False)[0]
    return grad.detach().float(), float(pw.detach().cpu().item())
