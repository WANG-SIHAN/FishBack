from __future__ import annotations

import torch

from evaluate import evaluate_z_state
from gradient import compute_z_concept_gradient, concept_probability_from_probs, normalize


def _concept_prob_from_logits(logits: torch.Tensor, groups: list[dict]) -> float:
    p = logits.softmax(dim=-1)
    return concept_probability_from_probs(p, groups)[0]


def _sign_correct_z_direction(
    logits_from_z,
    z: torch.Tensor,
    direction: torch.Tensor,
    groups: list[dict],
    eps: float,
) -> tuple[torch.Tensor, dict]:
    direction = normalize(direction)
    with torch.no_grad():
        plus = _concept_prob_from_logits(logits_from_z(z + eps * direction), groups)
        minus = _concept_prob_from_logits(logits_from_z(z - eps * direction), groups)
    sign = 1.0 if plus >= minus else -1.0
    return sign * direction, {"sign": sign, "probe_plus": plus, "probe_minus": minus}


def _append_z_row(
    path: list[dict],
    *,
    logits_from_z,
    z: torch.Tensor,
    z_prev: torch.Tensor,
    z0: torch.Tensor,
    p_orig: torch.Tensor,
    groups: list[dict],
    step: int,
    step_size: float,
    extra: dict | None = None,
) -> None:
    row = evaluate_z_state(
        logits_from_z,
        z,
        z0,
        p_orig,
        groups,
        extra=extra,
    )
    row["step"] = int(step)
    row["step_size"] = float(step_size)
    row["z"] = z.detach().clone()
    row["z_prev"] = z_prev.detach().clone()
    path.append(row)


def run_park_dual_path(
    *,
    logits_from_z,
    z0: torch.Tensor,
    H0: torch.Tensor,
    base_ids: torch.Tensor,
    target_ids: torch.Tensor,
    p_orig: torch.Tensor,
    groups: list[dict],
    lr: float,
    alpha_reg: float,
    n_steps: int,
    stop_prob: float,
    sign_eps: float,
) -> tuple[list[dict], dict]:
    path: list[dict] = []
    z = z0.detach().clone()
    _append_z_row(
        path,
        logits_from_z=logits_from_z,
        z=z,
        z_prev=z,
        z0=z0,
        p_orig=p_orig,
        groups=groups,
        step=0,
        step_size=0.0,
        extra={"direction_source": "park_dual", "alpha_reg": float(alpha_reg)},
    )

    eye = torch.eye(H0.shape[0], device=H0.device, dtype=H0.dtype)
    solve_statuses: list[str] = []
    for step in range(1, n_steps + 1):
        q_z, pw = compute_z_concept_gradient(logits_from_z, z, base_ids, target_ids)
        try:
            direction = torch.linalg.solve(H0 + float(alpha_reg) * eye, q_z.to(dtype=H0.dtype))
            solve_status = "ok"
        except RuntimeError:
            direction = torch.linalg.pinv(H0 + float(alpha_reg) * eye) @ q_z.to(dtype=H0.dtype)
            solve_status = "pinv"
        solve_statuses.append(solve_status)
        direction = normalize(direction.to(dtype=z.dtype))
        direction, sign_meta = _sign_correct_z_direction(
            logits_from_z,
            z,
            direction,
            groups,
            eps=sign_eps,
        )
        z_prev = z.detach().clone()
        z = z + float(lr) * direction
        _append_z_row(
            path,
            logits_from_z=logits_from_z,
            z=z,
            z_prev=z_prev,
            z0=z0,
            p_orig=p_orig,
            groups=groups,
            step=step,
            step_size=lr,
            extra={
                "direction_source": "park_dual",
                "alpha_reg": float(alpha_reg),
                "q_z_norm": float(torch.linalg.norm(q_z).detach().cpu()),
                "pw_before": float(pw),
                "solve_status": solve_status,
                **sign_meta,
            },
        )
        if path[-1]["concept_prob"] >= stop_prob:
            break

    meta = {
        "lr": float(lr),
        "alpha_reg": float(alpha_reg),
        "n_path_steps": len(path) - 1,
        "solve_statuses": sorted(set(solve_statuses)),
    }
    return path, meta
