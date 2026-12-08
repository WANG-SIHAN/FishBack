"""Verbatim selected final Qwen/R2-v3 functions; no calibration or legacy FD code."""
from __future__ import annotations

import statistics
from typing import Optional, Sequence

import torch
from torch.func import jvp as torch_func_jvp
from tqdm import tqdm


# Source: R2-v3 vendor/qwen3/forward.py


def load_model_and_tokenizer(
    model_name: str,
    *,
    dtype: torch.dtype,
    cache_dir: Optional[str] = None,
    device_map: str = "auto",
    device: torch.device | None = None,
    attn_implementation: str = "eager",
    local_files_only: bool = False,
):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        cache_dir=cache_dir,
        trust_remote_code=True,
        local_files_only=local_files_only,
    )
    kwargs = {
        "cache_dir": cache_dir,
        "torch_dtype": dtype,
        "trust_remote_code": True,
        "local_files_only": local_files_only,
    }
    if device_map and device_map != "none":
        kwargs["device_map"] = device_map
    if attn_implementation != "default":
        kwargs["attn_implementation"] = attn_implementation
    try:
        model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
    except TypeError:
        kwargs.pop("attn_implementation", None)
        model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
    if not device_map or device_map == "none":
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device)
    model.eval()
    try:
        model.config.use_cache = False
    except Exception:
        pass
    if attn_implementation != "default":
        try:
            model.config._attn_implementation = attn_implementation
            for module in model.modules():
                if hasattr(module, "config"):
                    module.config._attn_implementation = attn_implementation
        except Exception:
            pass
    for param in model.parameters():
        param.requires_grad_(False)
    if getattr(tokenizer, "pad_token", None) is None:
        tokenizer.pad_token = tokenizer.eos_token
    return model, tokenizer


def get_backbone(model):
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model
    raise RuntimeError("Expected a Qwen3-style model with model.layers.")


def replace_position(hidden: torch.Tensor, h_new: torch.Tensor, position: int) -> torch.Tensor:
    mask = torch.zeros_like(hidden)
    mask[:, int(position), :] = 1.0
    h_view = h_new.view(1, 1, -1).to(device=hidden.device, dtype=hidden.dtype)
    return hidden * (1.0 - mask) + h_view * mask


def block_hidden(output):
    if isinstance(output, (tuple, list)):
        return output[0]
    if hasattr(output, "hidden_states"):
        return output.hidden_states
    if hasattr(output, "last_hidden_state"):
        return output.last_hidden_state
    return output


def replace_block_output(output, h_new: torch.Tensor, position: int):
    if isinstance(output, tuple):
        hidden = replace_position(output[0], h_new, position)
        return (hidden, *output[1:])
    if isinstance(output, list):
        hidden = replace_position(output[0], h_new, position)
        return [hidden, *output[1:]]
    return replace_position(output, h_new, position)


class LLMTail:
    """Full-model layer-hook intervention for Qwen3.

    The older implementation manually replayed the model suffix after
    ``hidden_states[layer_idx + 1]``. This hook-based version keeps RoPE,
    masks, RMSNorm, QK-Norm, lm_head, and any Transformers implementation
    details on the model's original forward path.
    """

    def __init__(self, model, input_ids: torch.Tensor, layer_idx: int, position: int):
        self.model = model
        self.backbone = get_backbone(model)
        self.input_ids = input_ids
        self.layer_idx = int(layer_idx)
        self.position = int(position)
        self.device = input_ids.device
        self.seq_len = int(input_ids.shape[1])
        self.attention_mask_2d = torch.ones_like(input_ids, dtype=torch.bool, device=input_ids.device)
        captured: dict[str, torch.Tensor] = {}

        def capture_layer_hook(_module, _inputs, output):
            captured["layer_output"] = block_hidden(output).detach()

        handle = self.backbone.layers[self.layer_idx].register_forward_hook(capture_layer_hook)
        with torch.no_grad():
            try:
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=self.attention_mask_2d,
                    output_hidden_states=False,
                    use_cache=False,
                )
            finally:
                handle.remove()
        if "layer_output" not in captured:
            raise RuntimeError(f"Failed to capture decoder layer {self.layer_idx} output.")
        self.logits_full = outputs.logits[0, self.position, :].detach().float()
        self.cached_hidden = captured["layer_output"]
        self.h0 = self.cached_hidden[0, self.position, :].detach().float()
        self.model_dtype = self.cached_hidden.dtype
        self.h0_source = "target_decoder_layer_forward_hook_output"

    def _run_with_hook(self, h_new: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        captured: dict[str, torch.Tensor] = {}

        def steer_hook(_module, _inputs, output):
            return replace_block_output(output, h_new, self.position)

        def norm_hook(_module, _inputs, output):
            captured["z"] = output[0, self.position, :]

        h1 = self.backbone.layers[self.layer_idx].register_forward_hook(steer_hook)
        h2 = self.backbone.norm.register_forward_hook(norm_hook)
        try:
            outputs = self.model(
                input_ids=self.input_ids,
                attention_mask=self.attention_mask_2d,
                output_hidden_states=False,
                use_cache=False,
            )
        finally:
            h1.remove()
            h2.remove()
        logits = outputs.logits[0, self.position, :].float()
        z = captured.get("z")
        if z is None:
            z = torch.zeros(self.h0.shape, device=logits.device, dtype=logits.dtype)
        return logits, z.float()

    def forward(self, h_new: torch.Tensor, *, grad: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        if grad:
            return self._run_with_hook(h_new)
        with torch.no_grad():
            logits, z = self._run_with_hook(h_new)
            return logits.detach().float(), z.detach().float()

    def sanity_check(self, *, threshold: float) -> dict:
        logits_hook, z = self.forward(self.h0, grad=False)
        diff = logits_hook.float() - self.logits_full.float()
        rel = torch.linalg.norm(diff) / torch.linalg.norm(self.logits_full.float()).clamp_min(1e-30)
        max_abs = torch.max(torch.abs(diff))
        return {
            "passed": bool(float(max_abs.detach().cpu().item()) < float(threshold)),
            "max_abs_diff": float(max_abs.detach().cpu().item()),
            "rel_error": float(rel.detach().cpu().item()),
            "threshold": float(threshold),
            "z_norm": float(torch.linalg.norm(z.float()).detach().cpu().item()),
            "forward_mode": "full_model_layer_hook",
            "intervention_layer": int(self.layer_idx),
            "h0_source": self.h0_source,
        }


# Source: R2-v3 vendor/qwen3/gradient.py


def normalize(vec: torch.Tensor, eps: float = 1e-30) -> torch.Tensor:
    norm = torch.linalg.norm(vec.float())
    if not torch.isfinite(norm) or float(norm.detach().cpu().item()) <= eps:
        raise RuntimeError("Cannot normalize zero or non-finite vector.")
    return vec / norm.to(device=vec.device, dtype=vec.dtype)


def build_concept_id_tensors(groups: Sequence[dict], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    base_ids: list[int] = []
    target_ids: list[int] = []
    for group in groups:
        base_ids.extend(int(x) for x in group["base_token_ids"])
        target_ids.extend(int(x) for x in group["target_token_ids"])
    if not base_ids or not target_ids:
        raise RuntimeError("Empty base/target concept ids.")
    return (
        torch.tensor(base_ids, device=device, dtype=torch.long),
        torch.tensor(target_ids, device=device, dtype=torch.long),
    )


def differentiable_concept_prob(logits: torch.Tensor, base_ids: torch.Tensor, target_ids: torch.Tensor) -> torch.Tensor:
    p = torch.softmax(logits.float(), dim=0)
    base_ids = base_ids.to(device=p.device)
    target_ids = target_ids.to(device=p.device)
    prob_base = torch.sum(p[base_ids])
    prob_target = torch.sum(p[target_ids])
    return prob_target / (prob_base + prob_target).clamp_min(1e-30)


def compute_concept_gradient(tail, h_current: torch.Tensor, base_ids: torch.Tensor, target_ids: torch.Tensor) -> tuple[torch.Tensor, float]:
    h = h_current.detach().clone().float().requires_grad_(True)
    logits, _ = tail.forward(h, grad=True)
    pw = differentiable_concept_prob(logits, base_ids, target_ids)
    grad = torch.autograd.grad(pw, h, retain_graph=False, create_graph=False)[0]
    return grad.detach().float(), float(pw.detach().cpu().item())


# Source: R2-v3 vendor/qwen3/fisher.py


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


# Source: R2-v3 vendor/qwen3/gsvd.py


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


# Source: R2-v3 vendor/qwen3/steering.py


def lowrank_solve(eig_vals: torch.Tensor, eig_vecs: torch.Tensor, q: torch.Tensor, alpha: float) -> torch.Tensor:
    """Evaluate ``(G_hat + alpha I)^-1 q`` by the Woodbury identity.

    This regularizes Theorem 2 / main-paper Eq. (6) without a dense solve.
    """
    q = q.float().to(device=eig_vecs.device)
    vals = torch.clamp(eig_vals.float().to(device=eig_vecs.device), min=0.0)
    U = eig_vecs.float().to(device=eig_vecs.device)
    inv_alpha_q = q / float(alpha)
    if vals.numel() == 0:
        return inv_alpha_q
    coeff = vals / (float(alpha) * (float(alpha) + vals).clamp_min(1e-30))
    return inv_alpha_q - U @ (coeff * (U.T @ q))


def fisher_decomposed_direction_lowrank(
    eig_vals: torch.Tensor,
    eig_vecs: torch.Tensor,
    q_t: torch.Tensor,
    *,
    alpha_c: float,
    c_min: float,
    eps: float = 1e-10,
) -> tuple[torch.Tensor, dict]:
    """Reassemble concept-parallel and Fisher-orthogonal components.

    The unit direction has projection ``c_min`` on ``q_hat`` and takes its
    orthogonal component from the regularized Fisher solution
    [Appendix E, Eq. (E.6), ``eq:app:cmin``].
    """
    if not (0.0 <= float(c_min) <= 1.0):
        raise ValueError("c_min must lie in [0, 1].")
    q_float = q_t.float().to(device=eig_vecs.device)
    q_norm = torch.linalg.norm(q_float)
    if not torch.isfinite(q_norm) or float(q_norm.detach().cpu().item()) <= eps:
        raise RuntimeError("Cannot build Fisher direction from zero/non-finite q.")
    q_hat = q_float / q_norm.clamp_min(eps)
    alpha, alpha_meta = adaptive_alpha_from_eigs(eig_vals, alpha_c=alpha_c)
    delta_fisher = lowrank_solve(eig_vals, eig_vecs, q_float, alpha)
    parallel_coeff = torch.dot(delta_fisher, q_hat)
    delta_perp = delta_fisher - parallel_coeff * q_hat
    perp_norm = torch.linalg.norm(delta_perp)
    is_degenerate = bool((not torch.isfinite(perp_norm)) or float(perp_norm.detach().cpu().item()) < eps)
    if is_degenerate:
        delta = q_hat
        concept_efficiency = 1.0
    else:
        orth_weight = max(0.0, 1.0 - float(c_min) ** 2) ** 0.5
        delta = float(c_min) * q_hat + orth_weight * (delta_perp / perp_norm.clamp_min(eps))
        delta = normalize(delta)
        concept_efficiency = float(torch.dot(delta.float(), q_hat).detach().cpu().item())
        if concept_efficiency < 0:
            delta = -delta
            concept_efficiency = -concept_efficiency
    try:
        fisher_alignment = float(torch.dot(normalize(delta_fisher.float()), q_hat).detach().cpu().item())
    except RuntimeError:
        fisher_alignment = 0.0
    return delta.float(), {
        "alpha": float(alpha),
        "alpha_meta": alpha_meta,
        "solve_status": "woodbury_lowrank",
        "concept_efficiency": float(concept_efficiency),
        "requested_c_min": float(c_min),
        "is_degenerate": is_degenerate,
        "parallel_coeff": float(parallel_coeff.detach().cpu().item()),
        "perp_norm": float(perp_norm.detach().cpu().item()) if torch.isfinite(perp_norm) else None,
        "q_norm": float(q_norm.detach().cpu().item()),
        "fisher_alignment_with_q": fisher_alignment,
    }


# Source: R2-v3 vendor/qwen3/data.py


def build_concept_groups(valid_pairs: Sequence[dict]) -> list[dict]:
    by_target: dict[int, dict] = {}
    for pair in valid_pairs:
        target_id = int(pair["token_id_1"])
        group = by_target.setdefault(
            target_id,
            {
                "group_id": len(by_target),
                "base_token_ids": set(),
                "target_token_ids": set(),
                "pairs": [],
            },
        )
        group["base_token_ids"].add(int(pair["token_id_0"]))
        group["target_token_ids"].add(target_id)
        group["pairs"].append(
            {
                "word0": pair["word0"],
                "word1": pair["word1"],
                "token_id_0": int(pair["token_id_0"]),
                "token_id_1": target_id,
            }
        )
    groups = []
    for group in by_target.values():
        groups.append(
            {
                "group_id": int(group["group_id"]),
                "base_token_ids": sorted(int(x) for x in group["base_token_ids"]),
                "target_token_ids": sorted(int(x) for x in group["target_token_ids"]),
                "pairs": group["pairs"],
            }
        )
    return groups


