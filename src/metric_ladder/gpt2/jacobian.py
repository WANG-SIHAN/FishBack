from __future__ import annotations

import torch

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover
    def tqdm(iterable, **kwargs):
        return iterable

from forward import forward_with_hook_grad


def compute_jacobian_hook(
    model,
    input_ids: torch.Tensor,
    layer_idx: int,
    h_0: torch.Tensor,
    position: int,
    *,
    method: str = "row",
) -> tuple[torch.Tensor, str]:
    if method not in {"row", "auto"}:
        raise ValueError("Final v4 only supports hook row-wise Jacobian; use --jacobian-method row.")
    rows = []
    d = h_0.numel()
    for out_idx in tqdm(range(d), desc=f"Layer {layer_idx} hook J", leave=False):
        h = h_0.detach().clone().requires_grad_(True)
        _, z = forward_with_hook_grad(model, input_ids, layer_idx, h, position)
        grad = torch.autograd.grad(z[out_idx], h, retain_graph=False, create_graph=False)[0]
        rows.append(grad.detach())
    return torch.stack(rows, dim=0).float(), "hook_row"

