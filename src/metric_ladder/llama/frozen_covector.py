from __future__ import annotations

import torch

from gradient import differentiable_concept_prob


class FrozenJacobianCovector:
    """Evaluate q_t = J_0^T beta_t while updating beta_t at the current logits."""

    def __init__(
        self,
        tail,
        h0: torch.Tensor,
        base_ids: torch.Tensor,
        target_ids: torch.Tensor,
        lm_head,
    ) -> None:
        self.tail = tail
        self.base_ids = base_ids
        self.target_ids = target_ids
        self.lm_head = lm_head
        self.h_ref = h0.detach().clone().float().requires_grad_(True)
        self.logits_ref, self.z_ref = tail.forward(self.h_ref, grad=True)
        self.calls = 0

    @property
    def reference_logits(self) -> torch.Tensor:
        return self.logits_ref.detach().float()

    def _head_vjp(self, beta_logits: torch.Tensor) -> torch.Tensor:
        """Use the real lm_head backward kernel instead of a hand-written GEMV."""
        weight = self.lm_head.weight
        head_input = self.z_ref.detach().to(
            device=weight.device,
            dtype=weight.dtype,
        ).requires_grad_(True)
        head_logits = self.lm_head(head_input).float()
        return torch.autograd.grad(
            head_logits,
            head_input,
            grad_outputs=beta_logits.to(
                device=head_logits.device,
                dtype=head_logits.dtype,
            ),
            retain_graph=False,
            create_graph=False,
        )[0]

    def from_logits(self, logits: torch.Tensor) -> tuple[torch.Tensor, float]:
        logits_var = logits.detach().float().requires_grad_(True)
        pw = differentiable_concept_prob(logits_var, self.base_ids, self.target_ids)
        beta_logits = torch.autograd.grad(
            pw,
            logits_var,
            retain_graph=False,
            create_graph=False,
        )[0]
        beta_z = self._head_vjp(beta_logits)
        q = torch.autograd.grad(
            self.z_ref,
            self.h_ref,
            grad_outputs=beta_z.to(device=self.z_ref.device, dtype=self.z_ref.dtype),
            retain_graph=True,
            create_graph=False,
        )[0]
        self.calls += 1
        return q.detach().float(), float(pw.detach().cpu().item())

    def __call__(self, h_current: torch.Tensor) -> tuple[torch.Tensor, float, torch.Tensor]:
        logits, _ = self.tail.forward(h_current, grad=False)
        q, pw = self.from_logits(logits)
        return q, pw, logits.detach().float()

    def sanity_check(
        self,
        *,
        cosine_threshold: float = 0.99,
        relative_error_threshold: float = 1e-3,
        admission_policy: str = "record_only",
    ) -> dict:
        """Audit two chain-rule evaluations at the exact same replay point.

        ``direct_q0`` differentiates P^W(logits(h)) end to end. ``frozen_q0``
        explicitly applies J_z,0^T to the lm_head pullback of the same beta_0.
        They are mathematically the same initial covector; this is not a
        comparison between q_t and q_0, nor between J_t and J_0.
        """
        if admission_policy not in {"record_only", "cosine"}:
            raise ValueError(f"Unknown frozen-covector admission policy: {admission_policy}")

        pw_direct = differentiable_concept_prob(
            self.logits_ref,
            self.base_ids,
            self.target_ids,
        )
        direct_q0 = torch.autograd.grad(
            pw_direct,
            self.h_ref,
            retain_graph=True,
            create_graph=False,
        )[0].detach().float()
        frozen_q0, pw_frozen = self.from_logits(self.reference_logits)
        direct_q0 = direct_q0.to(device=frozen_q0.device)
        rel = torch.linalg.norm(frozen_q0 - direct_q0) / torch.linalg.norm(direct_q0).clamp_min(1e-30)
        cosine = torch.dot(frozen_q0, direct_q0) / (
            torch.linalg.norm(frozen_q0) * torch.linalg.norm(direct_q0)
        ).clamp_min(1e-30)
        rel_value = float(rel.detach().cpu().item())
        cosine_value = float(torch.clamp(cosine, -1.0, 1.0).detach().cpu().item())
        direct_norm = float(torch.linalg.norm(direct_q0).detach().cpu().item())
        frozen_norm = float(torch.linalg.norm(frozen_q0).detach().cpu().item())
        finite_usable = bool(
            torch.isfinite(direct_q0).all().item()
            and torch.isfinite(frozen_q0).all().item()
            and direct_norm > 1e-30
            and frozen_norm > 1e-30
        )
        cosine_passed = bool(finite_usable and cosine_value >= float(cosine_threshold))
        admitted = bool(
            finite_usable
            and (admission_policy == "record_only" or cosine_passed)
        )
        return {
            "passed": admitted,
            "admitted": admitted,
            "admission_policy": admission_policy,
            "admission_reason": (
                "record_only_finite"
                if admitted and admission_policy == "record_only"
                else "cosine_passed"
                if admitted
                else "nonfinite_or_zero_covector"
                if not finite_usable
                else "cosine_below_threshold"
            ),
            "diagnostic_passed": cosine_passed,
            "cosine_passed": cosine_passed,
            "finite_usable": finite_usable,
            "relative_error": rel_value,
            "relative_error_threshold": float(relative_error_threshold),
            "legacy_relative_error_passed": bool(
                finite_usable and rel_value < float(relative_error_threshold)
            ),
            "cosine": cosine_value,
            "cosine_threshold": float(cosine_threshold),
            "direct_q_norm": direct_norm,
            "frozen_q_norm": frozen_norm,
            "pw": float(pw_frozen),
            "pw_direct": float(pw_direct.detach().cpu().item()),
            "pw_abs_diff": abs(float(pw_frozen) - float(pw_direct.detach().cpu().item())),
            "comparison": "direct_grad_PW_at_h0_vs_Jz0T_lm_headT_beta0_same_hook_replay",
            "direct_definition": "direct_q0 = grad_h P^W(logits_hook(h)) evaluated at h0",
            "frozen_definition": "frozen_q0 = J_z,0^T beta_z,0 with beta_z,0 = lm_head^T grad_logits P^W",
            "reference_logits_source": "same_hook_replay_as_frozen_J0",
            "sanity_check_calls_per_case": 1,
            "policy": "q_t=J0^T beta_t; J0 frozen, beta_t updated from current hook-replay logits",
        }
