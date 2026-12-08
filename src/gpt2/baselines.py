from __future__ import annotations

from typing import Sequence

import numpy as np
import torch

from forward import capture_block_output
from gradient import normalize


@torch.no_grad()
def collect_layer_reps(model, contexts: Sequence[dict], layer_idx: int, *, device: torch.device) -> torch.Tensor:
    reps = []
    for ctx in contexts:
        input_ids = torch.tensor([ctx["input_ids"]], device=device, dtype=torch.long)
        hidden = capture_block_output(model, input_ids, layer_idx)
        reps.append(hidden[0, int(ctx["position"]), :].float().detach())
    return torch.stack(reps, dim=0)


def compute_caa_vector(h_base: torch.Tensor, h_target: torch.Tensor) -> torch.Tensor:
    return h_target.mean(dim=0) - h_base.mean(dim=0)


def compute_actadd_vector(h_base: torch.Tensor, h_target: torch.Tensor) -> torch.Tensor:
    if h_base.numel() == 0 or h_target.numel() == 0:
        raise RuntimeError("Cannot compute ActAdd with empty training activations.")
    return h_target[0] - h_base[0]


def compute_iti_direction(
    h_base: torch.Tensor,
    h_target: torch.Tensor,
    *,
    n_heads: int,
    top_k_heads: int,
) -> tuple[torch.Tensor, dict]:
    try:
        from sklearn.linear_model import LogisticRegression
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("ITI baseline requires scikit-learn in the environment.") from exc
    d = h_base.shape[1]
    head_dim = d // int(n_heads)
    X = torch.cat([h_base, h_target], dim=0).detach().cpu().numpy()
    y = np.concatenate([np.zeros(h_base.shape[0], dtype=np.int64), np.ones(h_target.shape[0], dtype=np.int64)])
    head_scores = {}
    head_dirs = {}
    for head_idx in range(int(n_heads)):
        start = head_idx * head_dim
        end = (head_idx + 1) * head_dim
        clf = LogisticRegression(max_iter=1000, solver="lbfgs")
        clf.fit(X[:, start:end], y)
        head_scores[head_idx] = float(clf.score(X[:, start:end], y))
        head_dirs[head_idx] = torch.tensor(clf.coef_[0], dtype=torch.float32, device=h_base.device)
    selected = sorted(head_scores, key=head_scores.get, reverse=True)[: min(int(top_k_heads), int(n_heads))]
    full = torch.zeros(d, dtype=torch.float32, device=h_base.device)
    for head_idx in selected:
        start = head_idx * head_dim
        end = (head_idx + 1) * head_dim
        full[start:end] = normalize(head_dirs[head_idx])
    return full, {
        "selected_heads": [int(x) for x in selected],
        "head_accuracies": {str(idx): float(head_scores[idx]) for idx in selected},
        "iti_top_k_heads": int(top_k_heads),
        "iti_note": "GPT-2 residual stream split into attention-head-sized slices; logistic-regression direction per selected head.",
    }


def compute_rep_surgery_direction(
    h_base: torch.Tensor,
    h_target: torch.Tensor,
    *,
    covariance_reg_scale: float = 0.01,
) -> tuple[torch.Tensor, dict]:
    """Representation Surgery / covariance-whitened mean difference.

    Direction: ``(Sigma + alpha I)^-1 (mu_target - mu_base)``, where
    ``alpha = covariance_reg_scale * mean(diag(Sigma))``.
    """
    if h_base.numel() == 0 or h_target.numel() == 0:
        raise RuntimeError("Cannot compute Rep Surgery with empty training activations.")
    h_base = h_base.float()
    h_target = h_target.float()
    delta_mu = h_target.mean(dim=0) - h_base.mean(dim=0)
    h_all = torch.cat([h_base, h_target], dim=0)
    centered = h_all - h_all.mean(dim=0, keepdim=True)
    denom = max(int(h_all.shape[0]) - 1, 1)
    sigma = (centered.T @ centered) / float(denom)
    diag_mean = torch.mean(torch.diag(sigma)).clamp_min(1e-12)
    alpha = float(covariance_reg_scale) * diag_mean
    eye = torch.eye(sigma.shape[0], device=sigma.device, dtype=sigma.dtype)
    try:
        direction = torch.linalg.solve(sigma + alpha * eye, delta_mu)
        solve_status = "ok"
    except RuntimeError:
        direction = torch.linalg.pinv(sigma + alpha * eye) @ delta_mu
        solve_status = "pinv"
    return direction.float(), {
        "rep_surgery_covariance_reg_scale": float(covariance_reg_scale),
        "rep_surgery_alpha": float(alpha.detach().cpu().item()),
        "rep_surgery_delta_mu_norm": float(torch.linalg.norm(delta_mu).detach().cpu().item()),
        "rep_surgery_direction_norm": float(torch.linalg.norm(direction).detach().cpu().item()),
        "rep_surgery_solve_status": solve_status,
    }


def train_reft_r1_direction(
    h_base: torch.Tensor,
    h_target: torch.Tensor,
    *,
    lambda_l1: float = 0.01,
    lr: float = 0.01,
    n_steps: int = 1000,
    seed: int = 42,
) -> tuple[torch.Tensor, dict]:
    """Rank-1 ReFT-style learned direction from frozen activations."""
    if h_base.numel() == 0 or h_target.numel() == 0:
        raise RuntimeError("Cannot train ReFT-r1 with empty training activations.")
    device = h_base.device
    x = torch.cat([h_base.float(), h_target.float()], dim=0).detach()
    y = torch.cat(
        [
            torch.zeros(h_base.shape[0], device=device, dtype=torch.float32),
            torch.ones(h_target.shape[0], device=device, dtype=torch.float32),
        ],
        dim=0,
    )
    generator = torch.Generator(device=device)
    try:
        generator.manual_seed(int(seed))
        w_init = torch.randn(x.shape[1], device=device, dtype=torch.float32, generator=generator)
    except RuntimeError:
        torch.manual_seed(int(seed))
        w_init = torch.randn(x.shape[1], device=device, dtype=torch.float32)
    w = torch.nn.Parameter(w_init / torch.linalg.norm(w_init).clamp_min(1e-12))
    optimizer = torch.optim.Adam([w], lr=float(lr))
    last_loss = None
    for _ in range(int(n_steps)):
        with torch.no_grad():
            w.copy_(w / torch.linalg.norm(w).clamp_min(1e-12))
        logits = x @ w
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, y)
        loss = loss + float(lambda_l1) * torch.sum(torch.abs(w))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        last_loss = float(loss.detach().cpu().item())
    with torch.no_grad():
        w.copy_(w / torch.linalg.norm(w).clamp_min(1e-12))
        scores = x @ w
        preds = (scores > 0).float()
        acc_direct = float((preds == y).float().mean().detach().cpu().item())
        acc_flipped = float(((1.0 - preds) == y).float().mean().detach().cpu().item())
        if acc_flipped > acc_direct:
            w.copy_(-w)
            train_acc = acc_flipped
        else:
            train_acc = acc_direct
        direction = w.detach().clone()
    return direction.float(), {
        "reft_r1_lambda_l1": float(lambda_l1),
        "reft_r1_lr": float(lr),
        "reft_r1_n_steps": int(n_steps),
        "reft_r1_seed": int(seed),
        "reft_r1_train_accuracy": float(train_acc),
        "reft_r1_final_loss": last_loss,
        "reft_r1_direction_norm": float(torch.linalg.norm(direction).detach().cpu().item()),
    }


def compute_layer_baselines(
    model,
    train_base: Sequence[dict],
    train_target: Sequence[dict],
    layer_idx: int,
    *,
    device: torch.device,
    iti_top_k_heads: int,
    include_rep_surgery: bool = False,
    include_reft_r1: bool = False,
    rep_surgery_reg_scale: float = 0.01,
    reft_lambda_l1: float = 0.01,
    reft_lr: float = 0.01,
    reft_steps: int = 1000,
    reft_seed: int = 42,
) -> tuple[dict[str, torch.Tensor], dict]:
    h_base = collect_layer_reps(model, train_base, layer_idx, device=device)
    h_target = collect_layer_reps(model, train_target, layer_idx, device=device)
    caa = compute_caa_vector(h_base, h_target)
    actadd = compute_actadd_vector(h_base, h_target)
    iti, iti_meta = compute_iti_direction(h_base, h_target, n_heads=model.config.n_head, top_k_heads=iti_top_k_heads)
    directions = {"caa": caa.float(), "actadd": actadd.float(), "iti": iti.float()}
    extra_meta = {}
    if include_rep_surgery:
        rep_surgery, rep_meta = compute_rep_surgery_direction(
            h_base,
            h_target,
            covariance_reg_scale=rep_surgery_reg_scale,
        )
        directions["rep_surgery"] = rep_surgery.float()
        extra_meta.update(rep_meta)
    if include_reft_r1:
        reft_r1, reft_meta = train_reft_r1_direction(
            h_base,
            h_target,
            lambda_l1=reft_lambda_l1,
            lr=reft_lr,
            n_steps=reft_steps,
            seed=reft_seed,
        )
        directions["reft_r1"] = reft_r1.float()
        extra_meta.update(reft_meta)
    meta = {
        **iti_meta,
        **extra_meta,
        "n_train_base_layer": int(h_base.shape[0]),
        "n_train_target_layer": int(h_target.shape[0]),
        "caa_vector_norm": float(torch.linalg.norm(caa).detach().cpu().item()),
        "actadd_vector_norm": float(torch.linalg.norm(actadd).detach().cpu().item()),
        "iti_vector_norm": float(torch.linalg.norm(iti).detach().cpu().item()),
        "rep_surgery_vector_norm": (
            float(torch.linalg.norm(directions["rep_surgery"]).detach().cpu().item()) if "rep_surgery" in directions else None
        ),
        "reft_r1_vector_norm": (
            float(torch.linalg.norm(directions["reft_r1"]).detach().cpu().item()) if "reft_r1" in directions else None
        ),
        "activation_source": "hook_captured_block_output",
    }
    return directions, meta
