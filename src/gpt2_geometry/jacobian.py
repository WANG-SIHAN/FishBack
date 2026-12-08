from __future__ import annotations

from typing import Callable, Tuple

import torch

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover - dependency fallback
    def tqdm(iterable, **kwargs):
        return iterable


def build_tail_function(model, cached_hidden: torch.Tensor, layer_idx: int, *, pos: int) -> Callable[[torch.Tensor], torch.Tensor]:
    device = cached_hidden.device
    dtype = cached_hidden.dtype
    replacement_mask = torch.zeros_like(cached_hidden, device=device, dtype=dtype)
    replacement_mask[0, pos, :] = 1.0
    base_hidden = cached_hidden.detach()
    start_layer = layer_idx + 1
    n_layers = len(model.transformer.h)

    def block_hidden(output):
        if isinstance(output, (tuple, list)):
            return output[0]
        if hasattr(output, "hidden_states"):
            return output.hidden_states
        if hasattr(output, "last_hidden_state"):
            return output.last_hidden_state
        return output

    def f(h_input: torch.Tensor) -> torch.Tensor:
        h_view = h_input.view(1, 1, -1).to(dtype=base_hidden.dtype)
        hidden = base_hidden * (1.0 - replacement_mask) + h_view * replacement_mask
        for block_idx in range(start_layer, n_layers):
            hidden = block_hidden(model.transformer.h[block_idx](hidden, use_cache=False))
            if hidden.dim() != 3:
                raise RuntimeError(
                    f"GPT-2 block {block_idx} returned hidden with shape {tuple(hidden.shape)}; expected (batch, seq, hidden)."
                )
        z = model.transformer.ln_f(hidden)
        return z[0, pos, :]

    return f


def compute_jacobian_autograd(f: Callable[[torch.Tensor], torch.Tensor], h_ell: torch.Tensor, *, vectorize: bool = False) -> torch.Tensor:
    h = h_ell.detach().clone().requires_grad_(True)
    return torch.autograd.functional.jacobian(f, h, vectorize=vectorize, create_graph=False)


def compute_jacobian_jacrev(f: Callable[[torch.Tensor], torch.Tensor], h_ell: torch.Tensor) -> torch.Tensor:
    h = h_ell.detach().clone()
    return torch.func.jacrev(f)(h)


def compute_jacobian_row_by_row(f: Callable[[torch.Tensor], torch.Tensor], h_ell: torch.Tensor, *, desc: str = "Jacobian") -> torch.Tensor:
    d = h_ell.numel()
    rows = []
    for out_idx in tqdm(range(d), desc=desc, leave=False):
        h = h_ell.detach().clone().requires_grad_(True)
        z = f(h)
        grad = torch.autograd.grad(z[out_idx], h, retain_graph=False, create_graph=False)[0]
        rows.append(grad.detach())
    return torch.stack(rows, dim=0)


def compute_J_z(
    model,
    outputs,
    layer_idx: int,
    *,
    method: str = "auto",
    fallback: str = "row",
) -> Tuple[torch.Tensor, torch.Tensor, str]:
    cached_hidden = outputs.hidden_states[layer_idx + 1].detach()
    pos = cached_hidden.shape[1] - 1
    h_ell = cached_hidden[0, pos, :].detach().clone()
    f = build_tail_function(model, cached_hidden, layer_idx, pos=pos)

    # GPT-2's HuggingFace Conv1D/split path is often incompatible with
    # torch.func.jacrev and vectorized autograd on recent torch/transformers
    # builds. The non-vectorized autograd Jacobian is slower but much more
    # robust, and row-by-row is the final escape hatch.
    methods = [method] if method != "auto" else ["autograd", "row"]
    if fallback not in methods and fallback != "none":
        methods.append(fallback)
    last_error = None
    for candidate in methods:
        try:
            if candidate == "jacrev":
                J = compute_jacobian_jacrev(f, h_ell)
            elif candidate == "autograd":
                J = compute_jacobian_autograd(f, h_ell, vectorize=False)
            elif candidate == "row":
                J = compute_jacobian_row_by_row(f, h_ell, desc=f"Layer {layer_idx} Jacobian")
            else:
                raise ValueError(f"Unknown Jacobian method: {candidate}")
            return J.float(), h_ell.float(), candidate
        except Exception as exc:  # pragma: no cover - only used on AutoDL runtime failures
            last_error = exc
            torch.cuda.empty_cache()
    raise RuntimeError(f"All Jacobian methods failed for layer {layer_idx}. Last error: {last_error}") from last_error


def verify_jacobian_columns(
    model,
    outputs,
    layer_idx: int,
    J: torch.Tensor,
    *,
    n_cols: int = 10,
    eps: float = 1e-3,
) -> float:
    cached_hidden = outputs.hidden_states[layer_idx + 1].detach()
    pos = cached_hidden.shape[1] - 1
    h_ell = cached_hidden[0, pos, :].detach().clone().float()
    f = build_tail_function(model, cached_hidden.float(), layer_idx, pos=pos)
    d = h_ell.numel()
    generator = torch.Generator(device=h_ell.device)
    generator.manual_seed(1234 + layer_idx)
    cols = torch.randperm(d, device=h_ell.device, generator=generator)[: min(n_cols, d)]
    errors = []
    for col in cols:
        basis = torch.zeros_like(h_ell)
        basis[int(col.item())] = 1.0
        z_plus = f(h_ell + eps * basis)
        z_minus = f(h_ell - eps * basis)
        fd_col = (z_plus - z_minus) / (2.0 * eps)
        rel_error = torch.linalg.norm(J[:, int(col.item())] - fd_col) / torch.linalg.norm(fd_col).clamp_min(1e-10)
        errors.append(float(rel_error.detach().cpu().item()))
    return float(sum(errors) / len(errors))
