from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import median
from typing import Dict, Iterable, List

import torch

from fisher import compute_softmax_and_fisher, pullback_metric, spectral_summary, true_kl_from_probs
from local_constants import compute_critical_radius, estimate_local_constants, validate_critical_step
from model import CONFIGS, ToyParams, compute_jacobian, forward, generate_data, initialize_params, require_cuda
from numerical_opt import RHO_OPT_VALUES, numerical_optimal_lbfgs, numerical_optimal_scipy
from steering import (
    EPSILONS,
    compute_directions,
    equal_concept_comparison,
    evaluate_steering,
    sweep_direction,
)


def finite_difference_jacobian(h0: torch.Tensor, c: torch.Tensor, params: ToyParams, *, eps: float = 1e-6) -> torch.Tensor:
    lambda0, _, _ = forward(h0, c, params)
    cols = []
    for i in range(h0.numel()):
        basis = torch.zeros_like(h0)
        basis[i] = eps
        lambda_eps, _, _ = forward(h0 + basis, c, params)
        cols.append((lambda_eps - lambda0) / eps)
    return torch.stack(cols, dim=1)


def run_sanity_check(h0: torch.Tensor, c: torch.Tensor, beta: torch.Tensor, params: ToyParams) -> Dict[str, object]:
    lambda0, _, _ = forward(h0, c, params)
    p0, H, phi = compute_softmax_and_fisher(lambda0)
    J = compute_jacobian(h0, c, params)
    J_fd = finite_difference_jacobian(h0, c, params)
    rel_jac = torch.linalg.norm(J - J_fd) / torch.linalg.norm(J_fd).clamp_min(1e-30)
    H_eigs = torch.linalg.eigvalsh(H)
    H_ones = torch.linalg.norm(H @ torch.ones_like(p0))
    trace_expected = 1.0 - torch.sum(p0 * p0)
    G = pullback_metric(J, H)
    G_eigs = torch.linalg.eigvalsh(G)
    zero_kl = true_kl_from_probs(p0, p0)
    grad_A_error = torch.linalg.norm(phi - p0)
    return {
        "jacobian_relative_error": float(rel_jac.detach().cpu().item()),
        "H_min_eigenvalue": float(H_eigs.min().detach().cpu().item()),
        "H_ones_norm": float(H_ones.detach().cpu().item()),
        "H_trace_error": float(abs(torch.trace(H) - trace_expected).detach().cpu().item()),
        "G_min_eigenvalue": float(G_eigs.min().detach().cpu().item()),
        "zero_KL": float(zero_kl.detach().cpu().item()),
        "phi_gradient_error": float(grad_A_error.detach().cpu().item()),
        "passed": bool(
            rel_jac < 1e-4
            and H_eigs.min() > -1e-8
            and H_ones < 1e-8
            and abs(torch.trace(H) - trace_expected) < 1e-8
            and G_eigs.min() > -1e-8
            and zero_kl < 1e-12
        ),
    }


def clean_float(value):
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    return value


def json_ready(obj):
    if isinstance(obj, dict):
        return {k: json_ready(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [json_ready(v) for v in obj]
    if isinstance(obj, tuple):
        return [json_ready(v) for v in obj]
    if isinstance(obj, float):
        return clean_float(obj)
    return obj


def summarize_records(records: List[Dict[str, object]]) -> Dict[str, object]:
    active = [r for r in records if not r.get("skipped")]
    cos_nat_01 = []
    nat_better = []
    equal_kl_nat_better = []
    condition_numbers = []
    crit_errors = []
    opt_delta_over_rcrit = []
    for record in active:
        if record.get("condition_number") is not None:
            condition_numbers.append(float(record["condition_number"]))
        for opt in record.get("direction_opt_by_rho", []):
            if opt.get("success"):
                nat = opt.get("cos_nat_opt")
                euc = opt.get("cos_euc_opt")
                if opt.get("rho") == 0.1 and nat is not None:
                    cos_nat_01.append(float(nat))
                    if record.get("r_crit") and opt.get("delta_norm"):
                        opt_delta_over_rcrit.append(float(opt["delta_norm"]) / max(float(record["r_crit"]), 1e-300))
                if nat is not None and euc is not None:
                    nat_better.append(float(nat) > float(euc))
        for row in record.get("equal_concept", []):
            if row.get("nat_reached") and row.get("euc_reached"):
                equal_kl_nat_better.append(float(row["kl_nat"]) < float(row["kl_euc"]))
        for row in record.get("critical_step_validation", []):
            if row.get("eps_over_eps_crit", 2.0) <= 1.0:
                crit_errors.append(float(row["kl_relative_error"]))

    def pct(values: Iterable[bool]) -> float:
        values = list(values)
        return 100.0 * sum(values) / len(values) if values else 0.0

    summary = {
        "n_records": len(records),
        "n_active_records": len(active),
        "C1_cos_nat_opt_rho_0_1_mean": sum(cos_nat_01) / len(cos_nat_01) if cos_nat_01 else None,
        "cos_nat_opt_rho_0_1_median": median(cos_nat_01) if cos_nat_01 else None,
        "opt_delta_norm_over_rcrit_rho_0_1_median": median(opt_delta_over_rcrit) if opt_delta_over_rcrit else None,
        "C1_pass": (sum(cos_nat_01) / len(cos_nat_01) > 0.95) if cos_nat_01 else False,
        "C2_nat_cos_better_percent": pct(nat_better),
        "C2_pass": pct(nat_better) > 90.0 if nat_better else False,
        "C3_equal_concept_nat_lower_KL_percent": pct(equal_kl_nat_better),
        "C3_pass": pct(equal_kl_nat_better) > 85.0 if equal_kl_nat_better else False,
        "C4_condition_number_median": median(condition_numbers) if condition_numbers else None,
        "C4_pass": median(condition_numbers) > 10.0 if condition_numbers else False,
        "C5_critical_KL_error_median": median(crit_errors) if crit_errors else None,
        "C5_pass": median(crit_errors) < 0.15 if crit_errors else False,
    }
    summary["all_pass"] = all(summary.get(f"C{i}_pass", False) for i in range(1, 6))
    return summary


def run_config(args, config_name: str, device: torch.device, dtype: torch.dtype, output_dir: Path) -> Dict[str, object]:
    config = CONFIGS[config_name]
    params = initialize_params(config, seed=args.seed, device=device, dtype=dtype)
    n_contexts = 1 if args.smoke else 5
    n_base_points = 2 if args.smoke else 20
    n_probes = 1 if args.smoke else 3
    local_samples = min(args.local_samples, 4) if args.smoke else args.local_samples
    contexts, base_points, probes = generate_data(
        config,
        n_contexts=n_contexts,
        n_base_points=n_base_points,
        n_probes=n_probes,
        seed=args.seed,
        device=device,
        dtype=dtype,
    )

    sanity = run_sanity_check(base_points[0, 0], contexts[0], probes[0], params)
    print(f"[{config.name}] sanity: {sanity}")
    if not sanity["passed"]:
        raise RuntimeError(f"Sanity check failed for {config.name}: {sanity}")

    records: List[Dict[str, object]] = []
    for context_id in range(n_contexts):
        c = contexts[context_id]
        for base_point_id in range(n_base_points):
            h0 = base_points[context_id, base_point_id]
            lambda0, _, a0 = forward(h0, c, params)
            p0, H, _ = compute_softmax_and_fisher(lambda0)
            J = compute_jacobian(h0, c, params)
            G = pullback_metric(J, H)
            spectrum = spectral_summary(G)
            constants = estimate_local_constants(h0, c, params, n_samples=local_samples, r=args.local_radius)
            crit = compute_critical_radius(
                constants["K1"],
                constants["K2"],
                constants["M_H"],
                constants["L_H"],
                float(spectrum["min_positive_eigenvalue"]),
                r=args.local_radius,
            )
            for probe_id in range(n_probes):
                beta = probes[probe_id]
                q = J.T @ beta
                q_norm = float(torch.linalg.norm(q).detach().cpu().item())
                base_record: Dict[str, object] = {
                    "config": config.name,
                    "context_id": context_id,
                    "base_point_id": base_point_id,
                    "probe_id": probe_id,
                    "attention_weight": float(a0.detach().cpu().item()),
                    "q_norm": q_norm,
                    **spectrum,
                    **constants,
                    **crit,
                }
                if q_norm < 1e-12:
                    base_record.update({"skipped": True, "skip_reason": "q_norm_below_threshold"})
                    records.append(base_record)
                    continue
                delta_nat, delta_euc = compute_directions(G, q, alpha=args.alpha)
                base_record["cos_nat_euc"] = float((delta_nat @ delta_euc).detach().cpu().item())
                base_record["sweep_natural"] = sweep_direction(h0, delta_nat, c, params, lambda0, p0, beta, G, q, EPSILONS)
                base_record["sweep_euclidean"] = sweep_direction(h0, delta_euc, c, params, lambda0, p0, beta, G, q, EPSILONS)
                base_record["equal_concept"] = equal_concept_comparison(
                    h0, delta_nat, delta_euc, c, params, lambda0, p0, beta, G, q
                )
                opt_rows = []
                for rho in RHO_OPT_VALUES:
                    opt = numerical_optimal_lbfgs(h0, q, rho, c, params, p0, max_iter=args.lbfgs_max_iter)
                    if opt["success"]:
                        direction = opt["direction"]
                        cos_nat = float((delta_nat @ direction).detach().cpu().item())
                        cos_euc = float((delta_euc @ direction).detach().cpu().item())
                        opt_rows.append(
                            {
                                "rho": float(rho),
                                "success": True,
                                "kl_opt": opt["kl"],
                                "delta_norm": opt["delta_norm"],
                                "constraint_value": opt["constraint_value"],
                                "cos_nat_opt": cos_nat,
                                "cos_euc_opt": cos_euc,
                                "iterations": opt["iterations"],
                                "final_grad_norm": opt["final_grad_norm"],
                            }
                        )
                    else:
                        opt_rows.append({"rho": float(rho), "success": False})
                base_record["direction_opt_by_rho"] = opt_rows
                if opt_rows and opt_rows[0].get("success"):
                    base_record["cos_nat_opt"] = opt_rows[0]["cos_nat_opt"]
                    base_record["cos_euc_opt"] = opt_rows[0]["cos_euc_opt"]
                base_record["critical_step_validation"] = validate_critical_step(
                    h0,
                    delta_nat,
                    c,
                    params,
                    lambda0,
                    p0,
                    beta,
                    G,
                    q,
                    eps_crit=float(crit["r_crit"]),
                    n_points=args.critical_points,
                )
                if args.smoke and context_id == 0 and base_point_id == 0 and probe_id == 0:
                    scipy_opt = numerical_optimal_scipy(h0, q, 0.1, c, params, p0)
                    if scipy_opt.get("success"):
                        torch_dir = numerical_optimal_lbfgs(h0, q, 0.1, c, params, p0, max_iter=args.lbfgs_max_iter)["direction"]
                        base_record["scipy_cross_check"] = {
                            "success": True,
                            "cos_torch_scipy": float((torch_dir @ scipy_opt["direction"]).detach().cpu().item()),
                            "kl_scipy": scipy_opt["kl"],
                        }
                    else:
                        base_record["scipy_cross_check"] = scipy_opt
                records.append(base_record)
            print(
                f"[{config.name}] context {context_id + 1}/{n_contexts}, "
                f"base {base_point_id + 1}/{n_base_points} done"
            )

    results_path = output_dir / f"experiment_0_results_{config.name}.json"
    with results_path.open("w", encoding="utf-8") as handle:
        json.dump(json_ready(records), handle, indent=2)
    summary = summarize_records(records)
    summary.update({"config": config.name, "sanity": sanity, "results_path": str(results_path)})
    summary_path = output_dir / f"experiment_0_summary_{config.name}.json"
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(json_ready(summary), handle, indent=2)
    print(f"[{config.name}] summary: {summary}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run experiment 0 toy pullback Fisher validation.")
    parser.add_argument("--configs", nargs="+", choices=list(CONFIGS), default=list(CONFIGS))
    parser.add_argument("--smoke", action="store_true", help="Run a minimal smoke test.")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--alpha", type=float, default=1e-6)
    parser.add_argument("--local-samples", type=int, default=16)
    parser.add_argument("--local-radius", type=float, default=0.1)
    parser.add_argument("--critical-points", type=int, default=30)
    parser.add_argument("--lbfgs-max-iter", type=int, default=80)
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--skip-figures", action="store_true")
    args = parser.parse_args()

    device = torch.device(args.device)
    require_cuda(device)
    dtype = torch.float64
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "figures").mkdir(parents=True, exist_ok=True)

    print(f"device={device}, cuda_name={torch.cuda.get_device_name(device)}, dtype={dtype}")
    summaries = [run_config(args, config_name, device, dtype, output_dir) for config_name in args.configs]
    summary_by_config = {summary["config"]: summary for summary in summaries}
    for config_name in CONFIGS:
        summary_path = output_dir / f"experiment_0_summary_{config_name}.json"
        if config_name not in summary_by_config and summary_path.exists():
            with summary_path.open("r", encoding="utf-8") as handle:
                summary_by_config[config_name] = json.load(handle)
    summaries = [summary_by_config[name] for name in CONFIGS if name in summary_by_config]
    with (output_dir / "experiment_0_summary_all.json").open("w", encoding="utf-8") as handle:
        json.dump(json_ready(summaries), handle, indent=2)

    if not args.skip_figures:
        from visualize import main as visualize_main

        visualize_main(["--results-dir", str(output_dir)])


if __name__ == "__main__":
    main()
