from __future__ import annotations

import statistics

import torch
import torch.nn.functional as F
from tqdm import tqdm
from torch.func import jvp as torch_func_jvp


def compute_F_logits_matvec(logits: torch.Tensor, v_logits: torch.Tensor, *, top_k: int = 1000) -> torch.Tensor:
    """Top-k softmax Fisher-vector product in logit space."""
    p = torch.softmax(logits.float(), dim=0)
    k = min(int(top_k), p.numel())
    top_values, top_indices = torch.topk(p, k)
    p_k = top_values / top_values.sum().clamp_min(1e-30)
    v_k = v_logits[top_indices].float()
    Fv_k = p_k * v_k - p_k * torch.sum(p_k * v_k)
    Fv = torch.zeros_like(v_logits, dtype=torch.float32)
    Fv[top_indices] = Fv_k
    return Fv


def compute_H_z(
    z_0: torch.Tensor,
    W_U: torch.Tensor,
    logits_0: torch.Tensor,
    *,
    softcap: float | None = None,
    top_k: int = 1000,
) -> tuple[torch.Tensor, dict]:
    """Compute top-k output Fisher pulled back to final hidden-state z space.

    With retained, renormalized probabilities ``p_S``, the centered expression
    is ``W_S^T (diag(p_S)-p_S p_S^T) W_S``.  The ``outer(phi, phi)``
    subtraction below is essential.  This is Appendix E's Fisher pillar and
    the output-space metric in Theorem 1 of the main paper.
    """
    p = torch.softmax(logits_0.float(), dim=0)
    k = min(int(top_k), p.numel())
    top_values, top_indices = torch.topk(p, k)
    p_top = top_values / top_values.sum().clamp_min(1e-30)
    W_top = W_U[top_indices, :].float().to(device=z_0.device)
    if softcap is not None and float(softcap) > 0.0:
        logits_top = logits_0[top_indices].float().to(device=z_0.device)
        scale = 1.0 - (logits_top / float(softcap)) ** 2
        scale = torch.clamp(scale, min=1e-6)
        W_eff = scale.unsqueeze(1) * W_top
    else:
        W_eff = W_top
    scaled_W = torch.sqrt(p_top.to(device=z_0.device)).unsqueeze(1) * W_eff
    moment2 = scaled_W.T @ scaled_W
    phi = (p_top.to(device=z_0.device).unsqueeze(1) * W_eff).sum(dim=0)
    H_z = moment2 - torch.outer(phi, phi)
    H_z = 0.5 * (H_z + H_z.T)
    eigs = torch.linalg.eigvalsh(H_z.float())
    return H_z.float(), {
        "top_k": int(k),
        "top_k_probability_mass": float(top_values.sum().detach().cpu().item()),
        "softcap": None if softcap is None else float(softcap),
        "space": "z_topk",
        "z_norm": float(torch.linalg.norm(z_0.float()).detach().cpu().item()),
        "H_z_trace": float(torch.trace(H_z.float()).detach().cpu().item()),
        "H_z_lambda_min": float(eigs[0].detach().cpu().item()) if eigs.numel() else None,
        "H_z_lambda_max": float(eigs[-1].detach().cpu().item()) if eigs.numel() else None,
        "H_z_min_eig_clamped_psd_ok": bool(float(eigs[0].detach().cpu().item()) >= -1e-5) if eigs.numel() else None,
    }


def verify_z_logits_consistency(
    z_0: torch.Tensor,
    W_U: torch.Tensor,
    logits_0: torch.Tensor,
    *,
    softcap: float | None = None,
    bias: torch.Tensor | None = None,
) -> dict:
    """Check that captured z reproduces model logits through lm_head."""
    weight = W_U.detach()
    z_for_linear = z_0.detach().to(device=weight.device, dtype=weight.dtype).view(1, -1)
    bias_for_linear = None if bias is None else bias.detach().to(device=weight.device, dtype=weight.dtype)
    raw = F.linear(z_for_linear, weight, bias_for_linear)[0].float()
    if softcap is not None and float(softcap) > 0.0:
        reconstructed = float(softcap) * torch.tanh(raw / float(softcap))
    else:
        reconstructed = raw
    diff = reconstructed.to(device=logits_0.device).float() - logits_0.float()
    max_abs = torch.max(torch.abs(diff))
    rel = torch.linalg.norm(diff) / torch.linalg.norm(logits_0.float()).clamp_min(1e-30)
    return {
        "passed": bool(float(max_abs.detach().cpu().item()) < 0.1),
        "max_abs_diff": float(max_abs.detach().cpu().item()),
        "rel_error": float(rel.detach().cpu().item()),
        "softcap": None if softcap is None else float(softcap),
        "has_lm_head_bias": bias is not None,
    }


def parse_eps_fd(eps_fd) -> float | None:
    if eps_fd is None:
        return None
    if isinstance(eps_fd, str):
        text = eps_fd.strip().lower()
        if text in {"auto", "adaptive", "none", ""}:
            return None
        value = float(text)
    else:
        value = float(eps_fd)
    return None if value <= 0.0 else value


def compute_adaptive_eps(
    h_base: torch.Tensor,
    v: torch.Tensor,
    z_norm: float | torch.Tensor | None = None,
    model_dtype: torch.dtype | None = None,
    *,
    safety_factor: float = 50.0,
    eps_min: float = 1e-5,
    eps_max: float = 1e-1,
) -> float:
    if model_dtype == torch.float16:
        machine_eps = 5e-4
    elif model_dtype == torch.bfloat16:
        machine_eps = 4e-3
    else:
        machine_eps = 1.2e-7
    if z_norm is None:
        z_norm_value = float(torch.linalg.norm(h_base.float()).detach().cpu().item())
    elif isinstance(z_norm, torch.Tensor):
        z_norm_value = float(z_norm.detach().float().cpu().item())
    else:
        z_norm_value = float(z_norm)
    v_norm = float(torch.linalg.norm(v.float()).detach().cpu().item())
    eps = float(safety_factor) * (40.0 ** 0.5) * float(machine_eps) * z_norm_value / max(v_norm, 1e-30)
    return min(max(eps, float(eps_min)), float(eps_max))


def G_matvec(
    tail,
    h_base: torch.Tensor,
    logits_0: torch.Tensor,
    v: torch.Tensor,
    *,
    eps_fd,
    top_k: int,
) -> tuple[torch.Tensor, dict]:
    """Compute ``Gv = J_logits^T F_logits J_logits v`` through hooks."""
    v = v.detach().float().to(device=h_base.device)
    h0 = h_base.detach().float()
    fixed_eps = parse_eps_fd(eps_fd)
    eps = fixed_eps if fixed_eps is not None else compute_adaptive_eps(h0, v)
    with torch.no_grad():
        logits_plus, _ = tail.forward(h0 + float(eps) * v, grad=False)
        logits_minus, _ = tail.forward(h0 - float(eps) * v, grad=False)
    Jv = (logits_plus.float() - logits_minus.float()) / (2.0 * float(eps))
    FJv = compute_F_logits_matvec(logits_0.to(device=Jv.device), Jv, top_k=top_k)
    h_input = h0.detach().clone().requires_grad_(True)
    logits, _ = tail.forward(h_input, grad=True)
    grad = torch.autograd.grad(
        logits,
        h_input,
        grad_outputs=FJv.to(device=logits.device),
        retain_graph=False,
        create_graph=False,
    )[0]
    return grad.detach().float(), {
        "eps_fd_used": float(eps),
        "eps_fd_mode": "fixed" if fixed_eps is not None else "adaptive",
        "Jv_norm": float(torch.linalg.norm(Jv.float()).detach().cpu().item()),
        "FJv_norm": float(torch.linalg.norm(FJv.float()).detach().cpu().item()),
    }


def G_matvec_zspace(
    tail,
    h_base: torch.Tensor,
    H_z: torch.Tensor,
    v: torch.Tensor,
    *,
    eps_fd,
    z_norm: float | None,
) -> tuple[torch.Tensor, dict]:
    """Compute ``Gv = J_z^T H_z J_z v`` with finite differences in z space."""
    v = v.detach().float().to(device=h_base.device)
    h0 = h_base.detach().float()
    fixed_eps = parse_eps_fd(eps_fd)
    eps = fixed_eps if fixed_eps is not None else compute_adaptive_eps(
        h0,
        v,
        z_norm=z_norm,
        model_dtype=getattr(tail, "model_dtype", None),
    )
    with torch.no_grad():
        _, z_plus = tail.forward(h0 + float(eps) * v, grad=False)
        _, z_minus = tail.forward(h0 - float(eps) * v, grad=False)
    Jv_z = (z_plus.float() - z_minus.float()) / (2.0 * float(eps))
    HJv = H_z.to(device=Jv_z.device, dtype=torch.float32) @ Jv_z
    h_input = h0.detach().clone().requires_grad_(True)
    _, z = tail.forward(h_input, grad=True)
    grad = torch.autograd.grad(
        z,
        h_input,
        grad_outputs=HJv.to(device=z.device),
        retain_graph=False,
        create_graph=False,
    )[0]
    return grad.detach().float(), {
        "eps_fd_used": float(eps),
        "eps_fd_mode": "fixed" if fixed_eps is not None else "adaptive",
        "Jv_z_norm": float(torch.linalg.norm(Jv_z.float()).detach().cpu().item()),
        "HJv_norm": float(torch.linalg.norm(HJv.float()).detach().cpu().item()),
        "Gv_norm": float(torch.linalg.norm(grad.float()).detach().cpu().item()),
    }


def check_g_matvec_stability(
    tail,
    h_base: torch.Tensor,
    *,
    logits_0: torch.Tensor | None = None,
    H_z: torch.Tensor | None = None,
    fisher_space: str = "z",
    eps_fd,
    threshold: float,
    seed: int,
    top_k: int,
    n_tests: int = 3,
    symmetry_threshold: float = 0.15,
    z_norm: float | None = None,
) -> dict:
    gen = torch.Generator(device=h_base.device)
    try:
        gen.manual_seed(int(seed))
    except RuntimeError:
        torch.manual_seed(int(seed))
    tests = []
    passed_tests = True
    for _ in range(int(n_tests)):
        try:
            v = torch.randn(h_base.numel(), device=h_base.device, dtype=torch.float32, generator=gen)
        except RuntimeError:
            v = torch.randn(h_base.numel(), device=h_base.device, dtype=torch.float32)
        v = v / torch.linalg.norm(v).clamp_min(1e-30)
        if fisher_space == "z":
            if H_z is None:
                raise ValueError("H_z is required for z-space G-matvec stability.")
            g1, meta1 = G_matvec_zspace(tail, h_base, H_z, v, eps_fd=eps_fd, z_norm=z_norm)
        else:
            if logits_0 is None:
                raise ValueError("logits_0 is required for logits-space G-matvec stability.")
            g1, meta1 = G_matvec(tail, h_base, logits_0, v, eps_fd=eps_fd, top_k=top_k)
        eps2 = parse_eps_fd(eps_fd)
        eps2 = (eps2 * 2.0) if eps2 is not None else meta1["eps_fd_used"] * 2.0
        if fisher_space == "z":
            g2, meta2 = G_matvec_zspace(tail, h_base, H_z, v, eps_fd=eps2, z_norm=z_norm)
        else:
            g2, meta2 = G_matvec(tail, h_base, logits_0, v, eps_fd=eps2, top_k=top_k)
        rel = torch.linalg.norm(g1 - g2) / torch.linalg.norm(g1).clamp_min(1e-30)
        vtgv = torch.dot(v, g1).detach()
        rel_value = float(rel.detach().cpu().item())
        vtgv_value = float(vtgv.cpu().item())
        ok = bool(rel_value < float(threshold) and vtgv_value >= -1e-6)
        passed_tests = passed_tests and ok
        tests.append(
            {
                "rel_diff_vs_2x_eps": rel_value,
                "vT_G_v": vtgv_value,
                "Gv_norm": float(torch.linalg.norm(g1).detach().cpu().item()),
                "eps_default": meta1["eps_fd_used"],
                "eps_2x": meta2["eps_fd_used"],
                "passed": ok,
            }
        )
    try:
        v1 = torch.randn(h_base.numel(), device=h_base.device, dtype=torch.float32, generator=gen)
        v2 = torch.randn(h_base.numel(), device=h_base.device, dtype=torch.float32, generator=gen)
    except RuntimeError:
        v1 = torch.randn(h_base.numel(), device=h_base.device, dtype=torch.float32)
        v2 = torch.randn(h_base.numel(), device=h_base.device, dtype=torch.float32)
    if fisher_space == "z":
        if H_z is None:
            raise ValueError("H_z is required for z-space symmetry check.")
        g1, _ = G_matvec_zspace(tail, h_base, H_z, v1, eps_fd=eps_fd, z_norm=z_norm)
        g2, _ = G_matvec_zspace(tail, h_base, H_z, v2, eps_fd=eps_fd, z_norm=z_norm)
    else:
        if logits_0 is None:
            raise ValueError("logits_0 is required for logits-space symmetry check.")
        g1, _ = G_matvec(tail, h_base, logits_0, v1, eps_fd=eps_fd, top_k=top_k)
        g2, _ = G_matvec(tail, h_base, logits_0, v2, eps_fd=eps_fd, top_k=top_k)
    lhs = float(torch.dot(g1, v2).detach().cpu().item())
    rhs = float(torch.dot(g2, v1).detach().cpu().item())
    sym_rel = abs(lhs - rhs) / max(abs(lhs), abs(rhs), 1e-10)
    passed = bool(passed_tests and sym_rel < float(symmetry_threshold))
    return {
        "passed": passed,
        "tests": tests,
        "max_rel_diff": max((row["rel_diff_vs_2x_eps"] for row in tests), default=None),
        "min_vT_G_v": min((row["vT_G_v"] for row in tests), default=None),
        "symmetry_rel_diff": sym_rel,
        "symmetry_lhs": lhs,
        "symmetry_rhs": rhs,
        "eps_fd": "adaptive" if parse_eps_fd(eps_fd) is None else float(parse_eps_fd(eps_fd)),
        "threshold": float(threshold),
        "symmetry_threshold": float(symmetry_threshold),
        "fisher_space": "z_topk" if fisher_space == "z" else "logits_topk",
        "top_k": int(top_k),
    }


def randomized_G_svd(
    tail,
    h_base: torch.Tensor,
    *,
    logits_0: torch.Tensor | None = None,
    H_z: torch.Tensor | None = None,
    fisher_space: str = "z",
    rank: int = 50,
    oversampling: int = 10,
    eps_fd="auto",
    top_k: int = 1000,
    seed: int = 42,
    show_progress: bool = True,
    z_norm: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    d = int(h_base.numel())
    k = min(int(rank) + int(oversampling), d)
    gen = torch.Generator(device=h_base.device)
    try:
        gen.manual_seed(int(seed))
        Omega = torch.randn(d, k, device=h_base.device, dtype=torch.float32, generator=gen)
    except RuntimeError:
        torch.manual_seed(int(seed))
        Omega = torch.randn(d, k, device=h_base.device, dtype=torch.float32)
    iterator = range(k)
    if show_progress:
        iterator = tqdm(iterator, desc="G-SVD range", leave=False)
    eps_values: list[float] = []
    Y_cols = []
    for i in iterator:
        if fisher_space == "z":
            if H_z is None:
                raise ValueError("H_z is required for z-space randomized G-SVD.")
            gv, meta = G_matvec_zspace(tail, h_base, H_z, Omega[:, i], eps_fd=eps_fd, z_norm=z_norm)
        else:
            if logits_0 is None:
                raise ValueError("logits_0 is required for logits-space randomized G-SVD.")
            gv, meta = G_matvec(tail, h_base, logits_0, Omega[:, i], eps_fd=eps_fd, top_k=top_k)
        eps_values.append(float(meta["eps_fd_used"]))
        Y_cols.append(gv)
    Y = torch.stack(Y_cols, dim=1)
    Q, _ = torch.linalg.qr(Y, mode="reduced")
    iterator2 = range(Q.shape[1])
    if show_progress:
        iterator2 = tqdm(iterator2, desc="G-SVD small", leave=False)
    B_cols = []
    for i in iterator2:
        if fisher_space == "z":
            Gqi, meta = G_matvec_zspace(tail, h_base, H_z, Q[:, i], eps_fd=eps_fd, z_norm=z_norm)
        else:
            Gqi, meta = G_matvec(tail, h_base, logits_0, Q[:, i], eps_fd=eps_fd, top_k=top_k)
        eps_values.append(float(meta["eps_fd_used"]))
        B_cols.append(Q.T @ Gqi)
    B = torch.stack(B_cols, dim=1)
    B = 0.5 * (B + B.T)
    eig_vals, eig_vecs = torch.linalg.eigh(B)
    order = torch.argsort(eig_vals, descending=True)
    keep = order[: min(int(rank), eig_vals.numel())]
    vals = torch.clamp(eig_vals[keep].float(), min=0.0)
    vecs = (Q @ eig_vecs[:, keep]).float()
    trace = torch.trace(B.float())
    q_captured = float((torch.sum(vals) / torch.clamp(trace, min=1e-30)).detach().cpu().item()) if B.numel() else None
    meta = {
        "rank": int(rank),
        "oversampling": int(oversampling),
        "sketch_dim": int(k),
        "eps_fd": "adaptive" if parse_eps_fd(eps_fd) is None else float(parse_eps_fd(eps_fd)),
        "eps_fd_min_used": min(eps_values) if eps_values else None,
        "eps_fd_max_used": max(eps_values) if eps_values else None,
        "eps_fd_mean_used": float(torch.tensor(eps_values).mean().item()) if eps_values else None,
        "top_k": int(top_k),
        "seed": int(seed),
        "q_captured_ratio_proxy": q_captured,
        "n_g_matvec": int(2 * k),
        "method": "randomized_G_svd",
        "fisher_space": "z_topk" if fisher_space == "z" else "logits_topk",
    }
    return vals.detach(), vecs.detach(), meta


def _tail_z_grad(tail, h: torch.Tensor) -> torch.Tensor:
    return tail.forward(h.float(), grad=True)[1].float()


def _jvp_torch_func(f_hz, h: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    z, jv = torch_func_jvp(f_hz, (h.detach().clone(),), (v.detach().to(device=h.device, dtype=h.dtype),))
    return z.detach().float(), jv.detach().float()


def _jvp_double_backward(f_hz, h: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    h_req = h.detach().clone().requires_grad_(True)
    z = f_hz(h_req)
    u = torch.zeros_like(z, requires_grad=True)
    jtu = torch.autograd.grad(
        z,
        h_req,
        grad_outputs=u,
        create_graph=True,
        retain_graph=True,
        allow_unused=False,
    )[0]
    jv = torch.autograd.grad(
        jtu,
        u,
        grad_outputs=v.detach().to(device=h_req.device, dtype=jtu.dtype),
        retain_graph=False,
        allow_unused=False,
    )[0]
    return z.detach().float(), jv.detach().float()


def _jvp_z(f_hz, h: torch.Tensor, v: torch.Tensor, *, method: str = "auto") -> tuple[torch.Tensor, torch.Tensor, dict]:
    method = str(method).lower()
    if method not in {"auto", "torch_func", "double_backward"}:
        raise ValueError(f"Unsupported JVP method: {method}")
    if method in {"auto", "torch_func"}:
        try:
            z, jv = _jvp_torch_func(f_hz, h, v)
            return z, jv, {"jvp_method": "torch_func", "fallback_used": False}
        except Exception as exc:
            if method == "torch_func":
                raise
            torch_func_error = repr(exc)
    else:
        torch_func_error = None
    z, jv = _jvp_double_backward(f_hz, h, v)
    return z, jv, {
        "jvp_method": "double_backward",
        "fallback_used": bool(method == "auto"),
        "torch_func_error": torch_func_error,
    }


def G_matvec_jvp_zspace(
    tail,
    h_base: torch.Tensor,
    H_z: torch.Tensor,
    v: torch.Tensor,
    *,
    jvp_method: str = "auto",
) -> tuple[torch.Tensor, dict]:
    """Compute ``G @ v`` without materializing ``J`` or ``G``.

    Implements the three-stage factorization of Appendix E:
      1. ``J v`` by exact forward-mode JVP;
      2. ``H_z (J v)`` by the centered top-K Fisher;
      3. ``J^T u`` by reverse-mode VJP.

    Thus ``G = J^T H_z J`` is the pullback Fisher of Theorem 1, up to top-K
    truncation.  The archived 8B runs used exact JVP, not finite differences.
    """
    h0 = h_base.detach().float().to(device=v.device)
    v = v.detach().float().to(device=h0.device)
    H_z = H_z.detach().float()

    def f_hz(h):
        return _tail_z_grad(tail, h)

    _, Jv, jvp_meta = _jvp_z(f_hz, h0, v, method=jvp_method)
    Jv = Jv.float()
    HJv = H_z.to(device=Jv.device, dtype=torch.float32) @ Jv
    h_input = h0.detach().clone().requires_grad_(True)
    z = f_hz(h_input)
    Gv = torch.autograd.grad(
        z,
        h_input,
        grad_outputs=HJv.to(device=z.device, dtype=z.dtype),
        retain_graph=False,
        create_graph=False,
    )[0]
    return Gv.detach().float(), {
        "method": "jvp_zspace_exact",
        **jvp_meta,
        "Jv_norm": float(torch.linalg.norm(Jv).detach().cpu().item()),
        "HJv_norm": float(torch.linalg.norm(HJv).detach().cpu().item()),
        "Gv_norm": float(torch.linalg.norm(Gv.float()).detach().cpu().item()),
    }


def vjp_h_to_z(tail, h_base: torch.Tensor, u_z: torch.Tensor) -> torch.Tensor:
    h_input = h_base.detach().clone().float().requires_grad_(True)
    z = _tail_z_grad(tail, h_input)
    grad = torch.autograd.grad(
        z,
        h_input,
        grad_outputs=u_z.to(device=z.device, dtype=z.dtype).float(),
        retain_graph=False,
        create_graph=False,
    )[0]
    return grad.detach().float()


def check_jvp_preflight(
    tail,
    h_base: torch.Tensor,
    H_z: torch.Tensor,
    *,
    seed: int = 42,
    repeat_threshold: float = 1e-5,
    psd_floor: float = -1e-8,
    jvp_method: str = "auto",
) -> dict:
    d = int(h_base.numel())
    try:
        gen = torch.Generator(device=h_base.device).manual_seed(int(seed))
        v = torch.randn(d, device=h_base.device, dtype=torch.float32, generator=gen)
    except RuntimeError:
        torch.manual_seed(int(seed))
        v = torch.randn(d, device=h_base.device, dtype=torch.float32)
    v = v / torch.linalg.norm(v).clamp_min(1e-30)

    def f_hz(h):
        return _tail_z_grad(tail, h)

    try:
        _, Jv, jvp_meta = _jvp_z(f_hz, h_base.detach().float(), v, method=jvp_method)
        jvp_norm = float(torch.linalg.norm(Jv.float()).detach().cpu().item())
        g1, meta1 = G_matvec_jvp_zspace(tail, h_base, H_z, v, jvp_method=jvp_method)
        g2, meta2 = G_matvec_jvp_zspace(tail, h_base, H_z, v, jvp_method=jvp_method)
        rel = torch.linalg.norm(g1 - g2) / torch.linalg.norm(g1).clamp_min(1e-30)
        vtgv = torch.dot(v, g1).detach()
        rel_value = float(rel.cpu().item())
        vtgv_value = float(vtgv.cpu().item())
        passed = bool(jvp_norm > 1e-6 and rel_value < float(repeat_threshold) and vtgv_value >= float(psd_floor))
        return {
            "passed": passed,
            "jvp_success": True,
            **jvp_meta,
            "Jv_norm": jvp_norm,
            "repeat_rel_error": rel_value,
            "vT_G_v": vtgv_value,
            "repeat_threshold": float(repeat_threshold),
            "psd_floor": float(psd_floor),
            "matvec_meta_1": meta1,
            "matvec_meta_2": meta2,
        }
    except Exception as exc:
        return {
            "passed": False,
            "jvp_success": False,
            "error": repr(exc),
            "repeat_threshold": float(repeat_threshold),
            "psd_floor": float(psd_floor),
        }


def randomized_G_svd_augmented(
    tail,
    h_base: torch.Tensor,
    H_z: torch.Tensor,
    q_grad: torch.Tensor,
    *,
    rank: int = 50,
    oversampling: int = 20,
    n_hz_pullbacks: int = 20,
    seed: int = 42,
    show_progress: bool = True,
    jvp_method: str = "auto",
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """Randomized low-rank eigensystem of frozen ``G_0``.

    This is the Halko et al. (2011) range finder described in Appendix E,
    augmented with the concept covector and VJP pullbacks of leading ``H_z``
    eigenvectors.  Archived runs used rank 50, oversampling 20, and 20
    structured pullbacks; all three values are recorded in result metadata.
    """
    d = int(h_base.numel())
    h_base = h_base.detach().float()
    q = q_grad.detach().float().to(device=h_base.device)
    q_norm = torch.linalg.norm(q).clamp_min(1e-30)
    structured = [q / q_norm]

    eig_vals_H, eig_vecs_H = torch.linalg.eigh(H_z.detach().float().to(device=h_base.device))
    n_pull = min(int(n_hz_pullbacks), int(eig_vecs_H.shape[1]))
    pullback_norms: list[float] = []
    for i in range(n_pull):
        u_z = eig_vecs_H[:, -(i + 1)].detach().float()
        u_h = vjp_h_to_z(tail, h_base, u_z)
        norm = torch.linalg.norm(u_h.float())
        pullback_norms.append(float(norm.detach().cpu().item()))
        if torch.isfinite(norm) and float(norm.detach().cpu().item()) > 1e-10:
            structured.append(u_h / norm.clamp_min(1e-30))

    structured_mat = torch.stack(structured, dim=1)
    k = min(int(rank) + int(oversampling), d)
    n_rand = max(k - structured_mat.shape[1], 10)
    try:
        gen = torch.Generator(device=h_base.device).manual_seed(int(seed))
        rand = torch.randn(d, n_rand, device=h_base.device, dtype=torch.float32, generator=gen)
    except RuntimeError:
        torch.manual_seed(int(seed))
        rand = torch.randn(d, n_rand, device=h_base.device, dtype=torch.float32)
    Omega = torch.cat([structured_mat, rand], dim=1)

    Y_cols = []
    iterator = range(Omega.shape[1])
    if show_progress:
        iterator = tqdm(iterator, desc="JVP G-SVD range", leave=False)
    matvec_meta = []
    for i in iterator:
        gv, meta = G_matvec_jvp_zspace(tail, h_base, H_z, Omega[:, i], jvp_method=jvp_method)
        Y_cols.append(gv)
        matvec_meta.append(meta)
    Y = torch.stack(Y_cols, dim=1)
    Q, _ = torch.linalg.qr(Y, mode="reduced")

    B_cols = []
    iterator2 = range(Q.shape[1])
    if show_progress:
        iterator2 = tqdm(iterator2, desc="JVP G-SVD small", leave=False)
    for i in iterator2:
        gqi, meta = G_matvec_jvp_zspace(tail, h_base, H_z, Q[:, i], jvp_method=jvp_method)
        B_cols.append(Q.T @ gqi)
        matvec_meta.append(meta)
    B = torch.stack(B_cols, dim=1)
    B = 0.5 * (B + B.T)
    eig_vals, eig_vecs = torch.linalg.eigh(B)
    order = torch.argsort(eig_vals, descending=True)
    keep = order[: min(int(rank), eig_vals.numel())]
    vals = torch.clamp(eig_vals[keep].float(), min=0.0)
    vecs = (Q @ eig_vecs[:, keep]).float()

    q_hat = q / q_norm
    q_captured = torch.linalg.norm(vecs.T @ q_hat).pow(2) if vecs.numel() else torch.tensor(0.0, device=h_base.device)
    trace_proxy = torch.trace(B.float()).clamp_min(1e-30)
    meta = {
        "method": "randomized_G_svd_augmented_jvp_zspace",
        "rank": int(rank),
        "oversampling": int(oversampling),
        "sketch_dim": int(Omega.shape[1]),
        "n_structured_vectors": int(structured_mat.shape[1]),
        "n_hz_pullbacks_requested": int(n_hz_pullbacks),
        "n_hz_pullbacks_used": int(structured_mat.shape[1] - 1),
        "pullback_norms": pullback_norms,
        "n_g_matvec": int(Omega.shape[1] + Q.shape[1]),
        "seed": int(seed),
        "q_captured_ratio": float(q_captured.detach().cpu().item()),
        "captured_trace_proxy": float((torch.sum(vals) / trace_proxy).detach().cpu().item()) if vals.numel() else None,
        "lambda_max": float(vals[0].detach().cpu().item()) if vals.numel() else None,
        "lambda_min_kept": float(vals[-1].detach().cpu().item()) if vals.numel() else None,
        "matvec_jv_norm_median": statistics.median([m["Jv_norm"] for m in matvec_meta]) if matvec_meta else None,
        "requested_jvp_method": str(jvp_method),
        "actual_jvp_methods": sorted({str(m.get("jvp_method")) for m in matvec_meta if m.get("jvp_method")}),
        "fallback_matvec_count": int(sum(1 for m in matvec_meta if m.get("fallback_used"))),
        "fisher_space": "z_topk",
    }
    return vals.detach(), vecs.detach(), meta


def record_alignment_jvp(
    tail,
    h_base: torch.Tensor,
    H_z: torch.Tensor,
    q_grad: torch.Tensor,
    eig_vecs_G: torch.Tensor | None = None,
    *,
    n_active: int = 10,
    n_random: int = 8,
    seed: int = 123,
    jvp_method: str = "auto",
) -> dict:
    H_z = H_z.detach().float()
    q = q_grad.detach().float().to(device=h_base.device)
    q_norm = torch.linalg.norm(q).clamp_min(1e-30)
    q_hat = q / q_norm
    eig_vals_H, eig_vecs_H = torch.linalg.eigh(H_z)
    H_active = eig_vecs_H[:, -min(int(n_active), eig_vecs_H.shape[1]) :]

    def f_hz(h):
        return _tail_z_grad(tail, h)

    _, Jq, jvp_meta = _jvp_z(f_hz, h_base.detach().float(), q_hat, method=jvp_method)
    Jq = Jq.float()
    Jq_norm = torch.linalg.norm(Jq).clamp_min(1e-30)
    H_z_jq = H_z.to(device=Jq.device, dtype=torch.float32)
    HJq = H_z_jq @ Jq
    Jq_alignment = torch.linalg.norm(H_active.to(device=Jq.device, dtype=torch.float32).T @ Jq) / Jq_norm
    HJq_over_Jq = torch.linalg.norm(HJq) / Jq_norm
    Gq, _ = G_matvec_jvp_zspace(tail, h_base, H_z, q_hat, jvp_method=jvp_method)
    qGq = torch.dot(q_hat, Gq).detach()

    try:
        gen = torch.Generator(device=h_base.device).manual_seed(int(seed))
        rand = torch.randn(h_base.numel(), int(n_random), device=h_base.device, dtype=torch.float32, generator=gen)
    except RuntimeError:
        torch.manual_seed(int(seed))
        rand = torch.randn(h_base.numel(), int(n_random), device=h_base.device, dtype=torch.float32)
    rand_vgvs = []
    for i in range(rand.shape[1]):
        v = rand[:, i]
        v = v / torch.linalg.norm(v).clamp_min(1e-30)
        Gv, _ = G_matvec_jvp_zspace(tail, h_base, H_z, v, jvp_method=jvp_method)
        rand_vgvs.append(float(torch.dot(v, Gv).detach().cpu().item()))
    random_median = statistics.median(rand_vgvs) if rand_vgvs else 0.0

    q_in_G_top = None
    if eig_vecs_G is not None and eig_vecs_G.numel():
        U = eig_vecs_G.float().to(device=h_base.device)
        q_in_G_top = float((torch.linalg.norm(U.T @ q_hat) / torch.linalg.norm(q_hat).clamp_min(1e-30)).detach().cpu().item())

    return {
        "Jq_Hz_alignment": float(Jq_alignment.detach().cpu().item()),
        "HJq_over_Jq": float(HJq_over_Jq.detach().cpu().item()),
        "Jq_norm": float(Jq_norm.detach().cpu().item()),
        "HJq_norm": float(torch.linalg.norm(HJq).detach().cpu().item()),
        "q_norm": float(q_norm.detach().cpu().item()),
        "qT_G_q": float(qGq.cpu().item()),
        "random_vT_G_v": rand_vgvs,
        "random_median_vGv": float(random_median),
        "concept_over_random": float(qGq.cpu().item()) / (float(random_median) + 1e-30),
        "q_in_G_top_projection": q_in_G_top,
        "Hz_active_dim": int(H_active.shape[1]),
        "n_random": int(n_random),
        "alignment_method": "exact_jvp_zspace",
        "requested_jvp_method": str(jvp_method),
        **jvp_meta,
    }
