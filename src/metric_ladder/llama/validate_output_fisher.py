from __future__ import annotations

import json

import torch

from output_fisher import (
    adaptive_alpha_from_factor,
    solve_output_fisher,
    validate_factor_against_matrix,
    validate_woodbury_against_direct,
)


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    generator = torch.Generator(device=device).manual_seed(42)
    reports = []
    for name, k, d in (("gpt2_shape_regime", 96, 64), ("8b_shape_regime", 32, 128)):
        factor = torch.randn(k, d, generator=generator, device=device, dtype=torch.float32) / d**0.5
        q = torch.randn(d, generator=generator, device=device, dtype=torch.float32)
        alpha, alpha_meta = adaptive_alpha_from_factor(factor, alpha_c=1.0)
        direct, direct_meta = solve_output_fisher(factor, q, alpha, solver="direct")
        woodbury, woodbury_meta = solve_output_fisher(factor, q, alpha, solver="woodbury")
        relative_error = torch.linalg.norm(direct - woodbury) / torch.linalg.norm(direct).clamp_min(1e-30)
        factor_check = validate_factor_against_matrix(factor, factor.T @ factor)
        audit = validate_woodbury_against_direct(factor, q, alpha_c=1.0, max_rows=k)
        report = {
            "name": name,
            "shape": [k, d],
            "alpha": alpha,
            "alpha_meta": alpha_meta,
            "direct": direct_meta,
            "woodbury": woodbury_meta,
            "float32_relative_error": float(relative_error.detach().cpu().item()),
            "factor_check": factor_check,
            "float64_audit": audit,
        }
        reports.append(report)
        if not factor_check["passed"] or not audit["passed"]:
            raise RuntimeError(f"Output Fisher validation failed: {report}")
    print(json.dumps({"device": str(device), "reports": reports}, indent=2))


if __name__ == "__main__":
    main()
