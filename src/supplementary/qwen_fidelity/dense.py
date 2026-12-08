"""One-graph exact Jacobian and same-state FP64 Fisher references."""

from __future__ import annotations

import math
import time

import torch


class ReferenceFailure(RuntimeError):
    pass


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def peak_gib(device):
    return torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else 0.


def resource_error(exc):
    return any(s in str(exc).lower() for s in
               ("out of memory", "cuda error", "illegal memory", "device-side assert"))


@torch.no_grad()
def actual_fisher(W, logits, top_k=1000):
    # The FP32 arithmetic/order of R2-v3 centered_H, exposing its own selection.
    p32 = logits.float().softmax(0)
    values, indices = p32.topk(min(top_k, p32.numel()))
    weights = values / values.sum().clamp_min(1e-30)
    rows = W[indices].float().to(logits.device)
    scaled = torch.sqrt(weights).unsqueeze(1) * rows
    mean = (weights.unsqueeze(1) * rows).sum(0)
    H = scaled.T @ scaled - torch.outer(mean, mean)
    return .5 * (H + H.T), p32, indices, weights


def jacobian_once(tail, h_eval, *, chunk_size=1, pilot_callback=None, progress=True):
    """Reuse one hooked forward graph for all rows; never vmap the full J.

    A final unbatched row frees the saved graph. Earlier small batches retain
    it, so a missing batching rule can fall back to row VJPs on that same graph.
    """
    device = h_eval.device
    sync(device)
    started = time.perf_counter()
    h = h_eval.detach().clone().float().requires_grad_(True)
    logits, z = tail.forward(h, grad=True)
    del logits
    d = h.numel()
    if z.shape != h.shape or d == 0 or chunk_size < 1:
        raise ValueError("Expected a nonempty d-to-d hooked z map and positive VJP chunk")
    J = torch.empty(d, d, device=device, dtype=torch.float32)
    meta = dict(forward_graphs=1, requested_chunk_size=chunk_size,
                batched_fallback=False, batched_error=None)
    pilot_end = min(32, d)
    use_batch = chunk_size > 1

    def notify(end):
        if end == pilot_end:
            sync(device)
            elapsed = time.perf_counter() - started
            pilot = dict(rows=end, seconds=elapsed, projected_jacobian_s=elapsed * d / end,
                         peak_allocated_gib=peak_gib(device), rows_reused=True)
            meta["pilot"] = pilot
            if pilot_callback:
                pilot_callback(pilot)
        if progress and (end == pilot_end or end % 256 == 0 or end == d):
            sync(device)
            print(f"  Exact J: {end}/{d} rows, {time.perf_counter()-started:.1f}s, "
                  f"peak allocated={peak_gib(device):.2f} GiB", flush=True)

    start = 0
    while start < d - 1:
        end = min(start + (chunk_size if use_batch else 1), d - 1)
        if start < pilot_end:
            end = min(end, pilot_end)
        count = end - start
        basis = torch.zeros(count, d, device=device, dtype=z.dtype)
        basis[torch.arange(count, device=device), torch.arange(start, end, device=device)] = 1
        if use_batch and count > 1:
            try:
                grad = torch.autograd.grad(z, h, grad_outputs=basis, retain_graph=True,
                                           create_graph=False, is_grads_batched=True)[0]
                J[start:end].copy_(grad.detach().float())
            except (RuntimeError, NotImplementedError) as exc:
                message = str(exc).lower()
                if resource_error(exc) or not any(s in message for s in ("vmap", "batch", "not implemented", "notimplemented")):
                    raise
                meta.update(batched_fallback=True, batched_error=repr(exc))
                use_batch = False
                print(f"  Batched VJP unsupported; continuing row VJPs on the same graph: {exc}", flush=True)
                continue
        else:
            grad = torch.autograd.grad(z, h, grad_outputs=basis[0], retain_graph=True, create_graph=False)[0]
            J[start].copy_(grad.detach().float())
        start = end
        notify(end)
    unit = torch.zeros_like(z)
    unit[-1] = 1
    last = torch.autograd.grad(z, h, grad_outputs=unit, retain_graph=False, create_graph=False)[0]
    J[-1].copy_(last.detach().float())
    del last, z, h
    notify(d)
    sync(device)
    meta["seconds"] = time.perf_counter() - started
    if not bool(torch.isfinite(J).all()):
        raise ReferenceFailure("nonfinite_explicit_J")
    return J, meta


def normalized_weights(weights):
    p = weights.detach().double()
    total = p.sum()
    if not bool(torch.isfinite(p).all()) or bool((p < 0).any()) or not torch.isfinite(total) or float(total) <= 0:
        raise ReferenceFailure("invalid_reference_probability_weights")
    return p / total


@torch.no_grad()
def covariance(W, weights, *, block_size=4096, indices=None):
    """Two passes, one GLOBAL mean; never center each block independently."""
    p = normalized_weights(weights)
    n, d = p.numel(), W.shape[1]
    if block_size < 1 or (indices is None and n != W.shape[0]) or (indices is not None and n != indices.numel()):
        raise ValueError("Covariance dimensions/block size mismatch")

    def block(start, end):
        return (W[start:end] if indices is None else W[indices[start:end]]).detach().double()

    mean = torch.zeros(d, device=W.device, dtype=torch.float64)
    for start in range(0, n, block_size):
        end = min(start + block_size, n)
        mean.add_(p[start:end] @ block(start, end))
    H = torch.zeros(d, d, device=W.device, dtype=torch.float64)
    for start in range(0, n, block_size):
        end = min(start + block_size, n)
        centered = block(start, end) - mean
        centered.mul_(p[start:end].sqrt().unsqueeze(1))
        H.addmm_(centered.T, centered)
    H = .5 * (H + H.T)
    if not bool(torch.isfinite(H).all()):
        raise ReferenceFailure("nonfinite_FP64_centered_covariance")
    return H


@torch.no_grad()
def pullback(J64, H64):
    G = J64.T @ H64 @ J64
    G = .5 * (G + G.T)
    if not bool(torch.isfinite(G).all()):
        raise ReferenceFailure("nonfinite_FP64_pullback")
    return G


@torch.no_grad()
def solve_reference(G, q, alpha):
    if not math.isfinite(alpha) or alpha <= 0:
        raise ReferenceFailure("invalid_shared_alpha")
    matrix = G.clone().double()
    matrix.diagonal().add_(alpha)
    rhs = q.detach().double()
    norm = rhs.norm()
    if not torch.isfinite(norm) or float(norm) <= 0:
        raise ReferenceFailure("invalid_reference_rhs")
    try:
        factor = torch.linalg.cholesky(matrix)
        r = torch.cholesky_solve(rhs[:, None], factor).flatten()
    except RuntimeError as exc:
        raise ReferenceFailure(f"FP64_direct_solve_failed: {exc}") from exc
    residual = float((matrix @ r - rhs).norm() / norm)
    if not bool(torch.isfinite(r).all()) or not math.isfinite(residual) or residual > 1e-6:
        raise ReferenceFailure(f"relative_solve_residual={residual}")
    return r, residual


def reference_direction(q, r):
    q = q.double()
    qnorm = q.norm()
    if not torch.isfinite(qnorm) or float(qnorm) <= 1e-10:
        raise ValueError("invalid_gradient")
    qhat = q / qnorm
    perp = r.double() - torch.dot(r.double(), qhat) * qhat
    norm = perp.norm()
    if not torch.isfinite(norm) or float(norm) < 1e-10:
        return qhat, True
    direction = .5 * qhat + math.sqrt(.75) * perp / norm
    direction = direction / direction.norm()
    if float(torch.dot(direction, qhat)) < 0:
        direction = -direction
    return direction, False


def relative_error(actual, reference):
    actual, reference = actual.double(), reference.double()
    norm = reference.norm()
    if not bool(torch.isfinite(actual).all()) or not torch.isfinite(norm) or float(norm) <= 0:
        return None
    value = float((actual - reference).norm() / norm)
    return value if math.isfinite(value) else None


def cosine(a, b):
    a, b = a.double(), b.double()
    denominator = a.norm() * b.norm()
    if not torch.isfinite(denominator) or float(denominator) <= 0:
        return None
    value = float(torch.dot(a, b) / denominator)
    return max(-1., min(1., value)) if math.isfinite(value) else None


def comparisons(q, r_actual, d_actual, r_topk, r_full):
    d_topk, fallback_topk = reference_direction(q, r_topk)
    d_full, fallback_full = reference_direction(q, r_full)
    return dict(e_rank=relative_error(r_actual, r_topk), e_full=relative_error(r_actual, r_full),
                e_topk=relative_error(r_topk, r_full), cos_rank=cosine(d_actual, d_topk),
                cos_full=cosine(d_actual, d_full), cos_topk=cosine(d_topk, d_full),
                fallback_topk_dense=fallback_topk, fallback_full_vocab_dense=fallback_full)
