from __future__ import annotations

from typing import Callable, Sequence

import torch

from forward import forward_with_hook
from gradient import concept_probability_from_probs


def finite_number(value) -> bool:
    return isinstance(value, (int, float)) and torch.isfinite(torch.tensor(float(value))).item()


def pz_distribution(p: torch.Tensor, groups: Sequence[dict]) -> torch.Tensor:
    concept_ids: set[int] = set()
    group_vals = []
    for group in groups:
        ids = [int(x) for x in group["base_token_ids"]] + [int(x) for x in group["target_token_ids"]]
        concept_ids.update(ids)
        idx = torch.tensor(ids, device=p.device, dtype=torch.long)
        group_vals.append(torch.sum(p[idx]))
    mask = torch.ones(p.numel(), device=p.device, dtype=torch.bool)
    if concept_ids:
        mask[torch.tensor(sorted(concept_ids), device=p.device, dtype=torch.long)] = False
    if group_vals:
        return torch.cat([torch.stack(group_vals), p[mask]], dim=0)
    return p[mask]


def weighted_rank_diff(pz_orig: torch.Tensor, pz_steered: torch.Tensor) -> float:
    sorted_orig = torch.argsort(pz_orig, descending=True)
    cumsum = torch.cumsum(pz_orig[sorted_orig], dim=0)
    top99_count = int((cumsum < 0.99).sum().detach().cpu().item()) + 1
    top99_count = min(top99_count, pz_orig.numel())
    rank_orig = torch.zeros(pz_orig.numel(), device=pz_orig.device)
    rank_steered = torch.zeros(pz_steered.numel(), device=pz_steered.device)
    orig_order = torch.argsort(pz_orig, descending=True)
    steered_order = torch.argsort(pz_steered, descending=True)
    rank_values = torch.arange(1, top99_count + 1, device=pz_orig.device, dtype=pz_orig.dtype)
    rank_orig[orig_order[:top99_count]] = rank_values
    rank_steered[steered_order[:top99_count]] = rank_values
    valid = (rank_orig > 0) & (rank_steered > 0)
    if not torch.any(valid):
        return 0.0
    diff = torch.abs(1.0 / rank_steered[valid] - 1.0 / rank_orig[valid])
    return float(torch.sum(pz_orig[valid] * diff).detach().cpu().item())


def compute_park_metrics(p_orig: torch.Tensor, p_steered: torch.Tensor, groups: Sequence[dict]) -> dict:
    """Compute concept mass and the off-target divergence of main-paper Eq. (4).

    Concept-token alternatives are first collapsed pairwise into ``P^Z``.
    The KL is then evaluated after renormalizing this collapsed distribution,
    so equal-target comparisons measure collateral probability movement rather
    than residual differences in the requested concept change.
    """
    eps = 1e-30
    concept_prob, prob_base, prob_target = concept_probability_from_probs(p_steered, groups)
    pz_orig = pz_distribution(p_orig.float(), groups)
    pz_steered = pz_distribution(p_steered.float(), groups)
    counterfactual_mass_orig = float(torch.sum(pz_orig[: len(groups)]).detach().cpu().item()) if groups else 0.0
    counterfactual_mass_steered = float(torch.sum(pz_steered[: len(groups)]).detach().cpu().item()) if groups else 0.0
    pz_orig_norm = (pz_orig + eps) / (pz_orig.sum() + eps * pz_orig.numel())
    pz_steered_norm = (pz_steered + eps) / (pz_steered.sum() + eps * pz_steered.numel())
    kl_offtarget = torch.sum(pz_orig_norm * torch.log(pz_orig_norm / pz_steered_norm))
    p_o = (p_orig.float() + eps) / (p_orig.float().sum() + eps * p_orig.numel())
    p_s = (p_steered.float() + eps) / (p_steered.float().sum() + eps * p_steered.numel())
    total_kl = torch.sum(p_o * torch.log(p_o / p_s))
    return {
        "concept_prob": concept_prob,
        "prob_base": prob_base,
        "prob_target": prob_target,
        "counterfactual_mass_orig": counterfactual_mass_orig,
        "counterfactual_mass_steered": counterfactual_mass_steered,
        "counterfactual_mass_ratio": counterfactual_mass_steered / (counterfactual_mass_orig + eps),
        "kl_offtarget": max(float(kl_offtarget.detach().cpu().item()), 0.0),
        "weighted_rank_diff": weighted_rank_diff(pz_orig_norm, pz_steered_norm),
        "total_kl": max(float(total_kl.detach().cpu().item()), 0.0),
    }


@torch.no_grad()
def evaluate_h_state(
    model,
    input_ids: torch.Tensor,
    layer_idx: int,
    h: torch.Tensor,
    h0: torch.Tensor,
    position: int,
    p_orig: torch.Tensor,
    groups: Sequence[dict],
    *,
    step: int | None = None,
    step_size: float | None = None,
    extra: dict | None = None,
) -> dict:
    logits, _ = forward_with_hook(model, input_ids, layer_idx, h, position)
    p = torch.softmax(logits.float(), dim=0)
    diff = torch.linalg.norm(h.float() - h0.float())
    h0_norm = torch.linalg.norm(h0.float()).clamp_min(1e-30)
    row = {
        **compute_park_metrics(p_orig, p, groups),
        "displacement_abs": float(diff.detach().cpu().item()),
        "displacement_rel": float((diff / h0_norm).detach().cpu().item()),
    }
    if step is not None:
        row["step"] = int(step)
    if step_size is not None:
        row["epsilon_total"] = float(step * step_size) if step is not None else float(step_size)
    if extra:
        row.update(extra)
    return row


@torch.no_grad()
def evaluate_z_state(
    logits_from_z: Callable[[torch.Tensor], torch.Tensor],
    z: torch.Tensor,
    z0: torch.Tensor,
    p_orig: torch.Tensor,
    groups: Sequence[dict],
    *,
    step: int | None = None,
    step_size: float | None = None,
    extra: dict | None = None,
) -> dict:
    logits = logits_from_z(z)
    p = torch.softmax(logits.float(), dim=0)
    diff = torch.linalg.norm(z.float() - z0.float())
    z0_norm = torch.linalg.norm(z0.float()).clamp_min(1e-30)
    row = {
        **compute_park_metrics(p_orig, p, groups),
        "displacement_abs": float(diff.detach().cpu().item()),
        "displacement_rel": float((diff / z0_norm).detach().cpu().item()),
    }
    if step is not None:
        row["step"] = int(step)
    if step_size is not None:
        row["epsilon_total"] = float(step * step_size) if step is not None else float(step_size)
    if extra:
        row.update(extra)
    return row


def _crossed(p0: float, p1: float, target: float, tol: float) -> bool:
    if abs(p0 - target) <= tol or abs(p1 - target) <= tol:
        return True
    return (p0 - target) * (p1 - target) < 0


def find_exact_h_crossings(
    model,
    input_ids: torch.Tensor,
    layer_idx: int,
    path: list[dict],
    h0: torch.Tensor,
    position: int,
    p_orig: torch.Tensor,
    groups: Sequence[dict],
    *,
    target_pws: Sequence[float],
    tolerance: float,
    max_bisect: int,
) -> dict[str, dict]:
    hits = {}
    for target in target_pws:
        key = f"{float(target):g}"
        for i in range(len(path) - 1):
            p0 = float(path[i]["concept_prob"])
            p1 = float(path[i + 1]["concept_prob"])
            if not _crossed(p0, p1, float(target), tolerance):
                continue
            h_left = path[i]["h"]
            h_right = path[i + 1]["h"]
            hit = _bisect_h_target(
                model,
                input_ids,
                layer_idx,
                h_left,
                h_right,
                h0,
                position,
                p_orig,
                groups,
                target=float(target),
                tolerance=tolerance,
                max_bisect=max_bisect,
            )
            hit.update({"segment_start_step": int(path[i]["step"]), "segment_end_step": int(path[i + 1]["step"])})
            hits[key] = hit
            break
    return hits


def _bisect_h_target(
    model,
    input_ids: torch.Tensor,
    layer_idx: int,
    h_left: torch.Tensor,
    h_right: torch.Tensor,
    h0: torch.Tensor,
    position: int,
    p_orig: torch.Tensor,
    groups: Sequence[dict],
    *,
    target: float,
    tolerance: float,
    max_bisect: int,
) -> dict:
    """Localize an exact equal-target crossing in activation space.

    This is the bisection protocol of Appendix F.  It searches only inside a
    pair of adjacent trajectory states already known to bracket the target,
    and therefore compares methods at the same ``P^W`` up to ``tolerance``.
    """
    def eval_pw(h):
        row = evaluate_h_state(model, input_ids, layer_idx, h, h0, position, p_orig, groups)
        return float(row["concept_prob"]), row

    p_left, row_left = eval_pw(h_left)
    p_right, row_right = eval_pw(h_right)
    if abs(p_left - target) <= tolerance:
        row_left.update({"target_pw": target, "target_error": abs(p_left - target), "segment_fraction": 0.0})
        return row_left
    if abs(p_right - target) <= tolerance:
        row_right.update({"target_pw": target, "target_error": abs(p_right - target), "segment_fraction": 1.0})
        return row_right
    lo, hi = 0.0, 1.0
    increasing = p_right >= p_left
    best_row = row_right
    best_err = abs(p_right - target)
    best_s = 1.0
    for _ in range(int(max_bisect)):
        mid = 0.5 * (lo + hi)
        h_mid = h_left + mid * (h_right - h_left)
        p_mid, row_mid = eval_pw(h_mid)
        err = abs(p_mid - target)
        if err < best_err:
            best_row = row_mid
            best_err = err
            best_s = mid
        if err <= tolerance:
            best_row = row_mid
            best_err = err
            best_s = mid
            break
        if increasing:
            if p_mid < target:
                lo = mid
            else:
                hi = mid
        else:
            if p_mid > target:
                lo = mid
            else:
                hi = mid
    best_row.update({"target_pw": target, "target_error": best_err, "segment_fraction": float(best_s)})
    return best_row


def find_exact_z_crossings(
    logits_from_z: Callable[[torch.Tensor], torch.Tensor],
    path: list[dict],
    z0: torch.Tensor,
    p_orig: torch.Tensor,
    groups: Sequence[dict],
    *,
    target_pws: Sequence[float],
    tolerance: float,
    max_bisect: int,
) -> dict[str, dict]:
    hits = {}
    for target in target_pws:
        key = f"{float(target):g}"
        for i in range(len(path) - 1):
            p0 = float(path[i]["concept_prob"])
            p1 = float(path[i + 1]["concept_prob"])
            if not _crossed(p0, p1, float(target), tolerance):
                continue
            hit = _bisect_z_target(
                logits_from_z,
                path[i]["z"],
                path[i + 1]["z"],
                z0,
                p_orig,
                groups,
                target=float(target),
                tolerance=tolerance,
                max_bisect=max_bisect,
            )
            hit.update({"segment_start_step": int(path[i]["step"]), "segment_end_step": int(path[i + 1]["step"])})
            hits[key] = hit
            break
    return hits


def _bisect_z_target(
    logits_from_z: Callable[[torch.Tensor], torch.Tensor],
    z_left: torch.Tensor,
    z_right: torch.Tensor,
    z0: torch.Tensor,
    p_orig: torch.Tensor,
    groups: Sequence[dict],
    *,
    target: float,
    tolerance: float,
    max_bisect: int,
) -> dict:
    """Output-space counterpart of Appendix-F exact crossing bisection."""
    def eval_pw(z):
        row = evaluate_z_state(logits_from_z, z, z0, p_orig, groups)
        return float(row["concept_prob"]), row

    p_left, row_left = eval_pw(z_left)
    p_right, row_right = eval_pw(z_right)
    if abs(p_left - target) <= tolerance:
        row_left.update({"target_pw": target, "target_error": abs(p_left - target), "segment_fraction": 0.0})
        return row_left
    if abs(p_right - target) <= tolerance:
        row_right.update({"target_pw": target, "target_error": abs(p_right - target), "segment_fraction": 1.0})
        return row_right
    lo, hi = 0.0, 1.0
    increasing = p_right >= p_left
    best_row = row_right
    best_err = abs(p_right - target)
    best_s = 1.0
    for _ in range(int(max_bisect)):
        mid = 0.5 * (lo + hi)
        z_mid = z_left + mid * (z_right - z_left)
        p_mid, row_mid = eval_pw(z_mid)
        err = abs(p_mid - target)
        if err < best_err:
            best_row = row_mid
            best_err = err
            best_s = mid
        if err <= tolerance:
            best_row = row_mid
            best_err = err
            best_s = mid
            break
        if increasing:
            if p_mid < target:
                lo = mid
            else:
                hi = mid
        else:
            if p_mid > target:
                lo = mid
            else:
                hi = mid
    best_row.update({"target_pw": target, "target_error": best_err, "segment_fraction": float(best_s)})
    return best_row


def strip_tensors_from_path(path: list[dict]) -> list[dict]:
    return [{k: v for k, v in row.items() if k not in {"h", "h_prev", "z", "z_prev"}} for row in path]
