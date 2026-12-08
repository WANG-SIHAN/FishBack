"""FP64 scalar diagnostics; undefined quantities remain empty, with reasons."""
from __future__ import annotations

import math
import torch

from dense import ReferenceFailure

METRICS = ("cos_r", "cos_d", "cos_perp", "e_l2", "norm_ratio", "e_energy",
           "regularized_cost_excess_r", "local_total_cost_ratio_d")


class FactoredReference:
    """One factorization per matrix, reusable for the base and current RHS."""
    def __init__(self, G, alpha):
        if not math.isfinite(alpha) or alpha <= 0:
            raise ReferenceFailure("invalid_shared_alpha")
        self.G = .5 * (G.double() + G.double().T)
        self.alpha = alpha
        self.M = self.G.clone()
        self.M.diagonal().add_(alpha)
        try:
            self.L = torch.linalg.cholesky(self.M)
        except RuntimeError as exc:
            raise ReferenceFailure(f"FP64_direct_factor_failed: {exc}") from exc

    def solve(self, q):
        q = q.detach().double()
        if not bool(torch.isfinite(q).all()) or float(q.norm()) <= 0:
            raise ReferenceFailure("invalid_reference_rhs")
        r = torch.cholesky_solve(q[:, None], self.L).flatten()
        residual = float((self.M @ r - q).norm() / q.norm())
        if not bool(torch.isfinite(r).all()) or not math.isfinite(residual) or residual > 1e-6:
            raise ReferenceFailure(f"relative_solve_residual={residual}")
        return r, residual

    def energy(self, x):
        return (self.L.T @ x.double()).square().sum()


def cosine(a, b):
    denom = a.double().norm() * b.double().norm()
    if not torch.isfinite(denom) or float(denom) <= 0:
        raise ValueError("zero_or_nonfinite_cosine_denominator")
    value = float(torch.dot(a.double(), b.double()) / denom)
    if not math.isfinite(value) or abs(value) > 1 + 1e-12:
        raise ValueError("nonfinite_or_nonroundoff_cosine_out_of_range")
    return max(-1., min(1., value))


def positive(value, name):
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError("nonpositive_or_nonfinite_" + name)
    return value


@torch.no_grad()
def compare(q, a, b, d_a, d_b, reference, G_current, *, fallback_a=False, fallback_b=False):
    q, a, b, d_a, d_b = [x.detach().double() for x in (q, a, b, d_a, d_b)]
    result = dict.fromkeys(METRICS)
    reasons = {}

    def record(key, function):
        try:
            value = float(function())
            if not math.isfinite(value):
                raise ValueError("nonfinite_value")
            result[key] = value
        except (ValueError, ZeroDivisionError) as exc:
            reasons[key] = str(exc)

    record("cos_r", lambda: cosine(a, b))
    record("cos_d", lambda: cosine(d_a, d_b))
    qhat = q / positive(q.norm(), "q_norm")
    a_perp, b_perp = a - torch.dot(a, qhat) * qhat, b - torch.dot(b, qhat) * qhat

    def perp_cos():
        if fallback_a or fallback_b or float(a_perp.norm()) < 1e-10 or float(b_perp.norm()) < 1e-10:
            raise ValueError("perpendicular_direction_degenerate")
        return cosine(a_perp, b_perp)

    record("cos_perp", perp_cos)
    record("e_l2", lambda: (a-b).norm() / positive(b.norm(), "reference_norm"))
    record("norm_ratio", lambda: a.norm() / positive(b.norm(), "reference_norm"))
    record("e_energy", lambda: torch.sqrt(reference.energy(a-b) / positive(reference.energy(b), "reference_energy")))

    def excess():
        qa, qb = positive(torch.dot(q, a), "q_dot_tested"), positive(torch.dot(q, b), "q_dot_reference")
        ratio = qb * positive(reference.energy(a), "tested_energy") / qa**2
        value = ratio - 1
        if value < -1e-10 * max(1., abs(ratio)):
            raise ValueError("negative_cost_excess_beyond_roundoff")
        return max(0., value)

    def local_cost_ratio():
        qa = positive(torch.dot(q, d_a), "q_dot_tested_direction")
        qb = positive(torch.dot(q, d_b), "q_dot_reference_direction")
        ca = positive(torch.dot(d_a, G_current @ d_a), "tested_current_KL_cost") / qa**2
        cb = positive(torch.dot(d_b, G_current @ d_b), "reference_current_KL_cost") / qb**2
        return ca / cb

    record("regularized_cost_excess_r", excess)
    record("local_total_cost_ratio_d", local_cost_ratio)
    result.update(status="partial_metrics" if reasons else "success",
                  failure_reason="; ".join(f"{k}: {v}" for k, v in reasons.items()))
    return result


@torch.no_grad()
def outside_subspace(q, U, G_current, alpha):
    q, U = q.double(), U.double()
    qout = q - U @ (U.T @ q)
    values = {"q_out_fraction": None, "q_out_rayleigh_over_alpha": None}
    reasons = []
    try:
        values["q_out_fraction"] = float(qout.norm() / positive(q.norm(), "q_norm"))
        norm2 = positive(torch.dot(qout, qout), "q_out_squared_norm")
        rayleigh = float(torch.dot(qout, G_current @ qout)) / (positive(alpha, "alpha") * norm2)
        if not math.isfinite(rayleigh) or rayleigh < -1e-10:
            raise ValueError("invalid_q_out_curvature")
        values["q_out_rayleigh_over_alpha"] = max(0., rayleigh)
    except ValueError as exc:
        reasons.append(str(exc))
    return values, reasons


@torch.no_grad()
def jacobian_action(J0, Jt, d):
    a, b = J0 @ d.double(), Jt @ d.double()
    result, notes = dict(e_Jd=None, cos_Jd=None), []
    try:
        result["e_Jd"] = float((b-a).norm() / positive(b.norm(), "current_Jd_norm"))
    except ValueError as exc:
        notes.append("e_Jd: " + str(exc))
    try:
        result["cos_Jd"] = cosine(a, b)
    except ValueError as exc:
        notes.append("cos_Jd: " + str(exc))
    return result, notes
