from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import torch
from tqdm import tqdm

from baselines import compute_layer_baselines
from calibrate import (
    calibrate_decomposed_step_size,
    calibrate_fisher_step_size,
    calibrate_fixed_direction_step_size,
    calibrate_iterative_step_size,
    calibrate_step_size,
)
from config import (
    DEFAULT_CONCEPTS,
    DEFAULT_CONTEXT_CACHE_DIR,
    DEFAULT_LAYERS,
    DEFAULT_METHODS,
    DEFAULT_PARK_DATA_DIR,
    DEFAULT_TARGET_PWS,
    EXPERIMENT_VERSION,
    HERE,
    parse_csv,
    parse_float_csv,
    parse_int_csv,
)
from data import (
    iter_c4_direct_shards,
    load_context_cache,
    load_park_mapping,
    mapping_to_token_pairs,
    read_texts_file,
    save_json,
    select_contexts_park,
)
from evaluate import find_exact_h_crossings, find_exact_z_crossings, strip_tensors_from_path
from fisher import adaptive_alpha_from_G, compute_H_z, spectral_analysis
from forward import capture_block_output, forward_with_hook, hook_sanity_check, load_model_and_tokenizer, model_dtype
from gradient import build_concept_id_tensors, compute_concept_gradient, compute_concept_gradient_and_logits
from jacobian import compute_jacobian_hook
from ladder_stats import write_ladder_outputs
from output_fisher import (
    build_output_fisher_factor,
    cosine_similarity,
    output_fisher_direction,
    validate_factor_against_matrix,
    validate_woodbury_against_direct,
)
from park_dual import run_park_dual_path
from steer import run_methods_hspace, run_output_fisher_path


def output_path(path_text: str) -> Path:
    path = Path(path_text)
    if path.is_absolute():
        return path
    return HERE / path


def resolve_context_cache_dir(path_text: str) -> Path:
    path = Path(path_text)
    if not path.is_absolute():
        path = HERE / path
    if path.exists():
        return path

    default_path = Path(str(DEFAULT_CONTEXT_CACHE_DIR))
    if path == default_path:
        candidates = [
            HERE / "context_cache",
            HERE / "contexts",
            HERE / "results" / "context_cache",
            HERE.parent / "context_cache",
        ]
        for candidate in candidates:
            if candidate.exists():
                print(f"Default context cache not found at {path}; using fallback {candidate}")
                return candidate
    return path


def jsonable(obj: Any):
    if isinstance(obj, torch.Tensor):
        if obj.numel() == 1:
            return float(obj.detach().cpu().item())
        raise TypeError("Tensor payloads should be stripped before JSON serialization.")
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(x) for x in obj]
    if hasattr(obj, "item"):
        try:
            return jsonable(obj.item())
        except Exception:
            pass
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def append_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(jsonable(record), ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    records = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return records


def case_key(concept: str, layer: int, context_id: int) -> str:
    return f"{concept}|L{int(layer)}|C{int(context_id)}"


def dedupe_records(records: list[dict]) -> list[dict]:
    by_key = {}
    order = []
    for record in records:
        key = record.get("case_key")
        if not key:
            key = case_key(record.get("concept", "unknown"), record.get("layer", -1), record.get("context_id", -1))
            record["case_key"] = key
        if key not in by_key:
            order.append(key)
        by_key[key] = record
    return [by_key[key] for key in order]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="FishBack metric ladder on GPT-2 Small.")
    parser.add_argument("--model-name", default="gpt2")
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="float32", choices=["float32", "float64"])
    parser.add_argument("--attn-implementation", default="eager")
    parser.add_argument("--concepts", default=",".join(DEFAULT_CONCEPTS))
    parser.add_argument("--layers", default=",".join(str(x) for x in DEFAULT_LAYERS))
    parser.add_argument("--n-train-per-class", type=int, default=200)
    parser.add_argument("--n-test-contexts", type=int, default=50)
    parser.add_argument("--target-pws", default=",".join(str(x) for x in DEFAULT_TARGET_PWS))
    parser.add_argument("--methods", default=",".join(DEFAULT_METHODS))
    parser.add_argument("--fisher-alpha-c", type=float, default=1.0)
    parser.add_argument("--fisher-variant", default="decomposed", choices=["iterative", "decomposed"])
    parser.add_argument("--decomposed-c-min", type=float, default=0.3)
    parser.add_argument("--output-fisher-solver", default="auto", choices=["auto", "woodbury", "direct"])
    parser.add_argument("--validate-woodbury", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--n-steps", type=int, default=30)
    parser.add_argument("--park-dual-steps", type=int, default=50)
    parser.add_argument("--park-dual-lr", type=float, default=0.1)
    parser.add_argument("--park-dual-alpha-reg", type=float, default=5e-3)
    parser.add_argument("--target-hit-tolerance", type=float, default=1e-3)
    parser.add_argument("--target-hit-bisection-iters", type=int, default=30)
    parser.add_argument("--hook-sanity-threshold", type=float, default=1e-5)
    parser.add_argument("--calibration-target-pw", type=float, default=0.9)
    parser.add_argument("--calibration-lo", type=float, default=0.1)
    parser.add_argument("--calibration-hi", type=float, default=50.0)
    parser.add_argument("--calibration-iters", type=int, default=15)
    parser.add_argument("--sign-eps-calibration", type=float, default=1e-2)
    parser.add_argument("--sign-eps-step", type=float, default=1e-3)
    parser.add_argument("--path-stop-prob", type=float, default=0.95)
    parser.add_argument("--top-k", type=int, default=5000)
    parser.add_argument("--jacobian-method", default="row", choices=["row", "auto"])
    parser.add_argument("--iti-top-k-heads", type=int, default=6)
    parser.add_argument("--rep-surgery-reg-scale", type=float, default=0.01)
    parser.add_argument("--reft-lambda-l1", type=float, default=0.01)
    parser.add_argument("--reft-lr", type=float, default=0.01)
    parser.add_argument("--reft-steps", type=int, default=1000)
    parser.add_argument("--reft-seed", type=int, default=42)
    parser.add_argument("--context-cache-dir", default=str(DEFAULT_CONTEXT_CACHE_DIR))
    parser.add_argument("--park-data-dir", default=str(DEFAULT_PARK_DATA_DIR))
    parser.add_argument("--download-park-data", action="store_true")
    parser.add_argument("--build-contexts-if-missing", action="store_true")
    parser.add_argument("--contexts-text-file", default=None)
    parser.add_argument("--c4-direct-base-url", default="https://huggingface.co/datasets/allenai/c4/resolve/main")
    parser.add_argument("--c4-dataset-config", default="en")
    parser.add_argument("--c4-split", default="validation", choices=["validation", "train"])
    parser.add_argument("--c4-num-shards", type=int, default=8)
    parser.add_argument("--c4-start-shard", type=int, default=0)
    parser.add_argument("--c4-shard-cache-dir", default=None)
    parser.add_argument("--c4-retries", type=int, default=5)
    parser.add_argument("--c4-timeout", type=int, default=300)
    parser.add_argument("--max-scan-sequences", type=int, default=200000)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--top3-prob-threshold", type=float, default=0.7)
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--case-shard-index", type=int, default=0)
    parser.add_argument("--case-shard-count", type=int, default=1)
    parser.add_argument("--fail-fast", action="store_true")
    return parser.parse_args()


def prepare_context_tensor(ctx: dict, device: torch.device) -> tuple[torch.Tensor, int]:
    input_ids = torch.tensor([ctx["input_ids"]], device=device, dtype=torch.long)
    position = int(ctx["position"])
    if position < 0 or position >= input_ids.shape[1]:
        raise RuntimeError(f"Invalid context position {position} for sequence length {input_ids.shape[1]}.")
    return input_ids, position


def process_case(
    *,
    args: argparse.Namespace,
    model,
    W_U: torch.Tensor,
    input_ids: torch.Tensor,
    position: int,
    concept: str,
    layer_idx: int,
    context_id: int,
    context: dict,
    groups: list[dict],
    base_ids: torch.Tensor,
    target_ids: torch.Tensor,
    baseline_directions: dict[str, torch.Tensor],
    baseline_meta: dict,
    methods: list[str],
    target_pws: list[float],
) -> dict:
    start_time = time.time()
    key = case_key(concept, layer_idx, context_id)
    record_base = {
        "experiment_version": EXPERIMENT_VERSION,
        "case_key": key,
        "concept": concept,
        "layer": int(layer_idx),
        "context_id": int(context_id),
        "context_type": context.get("context_type"),
        "position": int(position),
        "seq_len": int(input_ids.shape[1]),
        "target_hit_tolerance": float(args.target_hit_tolerance),
        "context_text_preview": context.get("text", "")[:240],
    }

    try:
        hidden = capture_block_output(model, input_ids, layer_idx)
        h0 = hidden[0, position, :].detach().float()
        sanity = hook_sanity_check(model, input_ids, layer_idx, h0, position, threshold=args.hook_sanity_threshold)
        if not sanity["passed"]:
            return {
                **record_base,
                "status": "sanity_failed",
                "sanity": sanity,
                "elapsed_sec": time.time() - start_time,
            }

        logits0, z0 = forward_with_hook(model, input_ids, layer_idx, h0, position)
        p_orig = torch.softmax(logits0.float(), dim=0).detach()

        calibration = calibrate_step_size(
            model,
            input_ids,
            layer_idx,
            h0,
            position,
            base_ids,
            target_ids,
            groups,
            target_pw=args.calibration_target_pw,
            n_steps=args.n_steps,
            lo=args.calibration_lo,
            hi=args.calibration_hi,
            n_binary=args.calibration_iters,
            sign_eps=args.sign_eps_calibration,
        )
        euclidean_calibration_failed = not bool(calibration.get("success"))

        try:
            J0, jac_method = compute_jacobian_hook(model, input_ids, layer_idx, h0, position, method=args.jacobian_method)
        except Exception as exc:
            return {
                **record_base,
                "status": "jacobian_failed",
                "sanity": sanity,
                "calibration": calibration,
                "calibration_euclid": calibration,
                "error": repr(exc),
                "elapsed_sec": time.time() - start_time,
            }

        H0, H_meta = compute_H_z(logits0, W_U, top_k=args.top_k)
        G0 = J0.T @ H0 @ J0
        spectral = spectral_analysis(G0)
        q0, pw0 = compute_concept_gradient(
            model,
            input_ids,
            layer_idx,
            h0,
            position,
            base_ids,
            target_ids,
        )
        _, raw_output_fisher0, output_fisher_initial_meta = output_fisher_direction(
            logits0,
            W_U,
            q0,
            top_k=args.top_k,
            alpha_c=args.fisher_alpha_c,
            c_min=args.decomposed_c_min,
            solver=args.output_fisher_solver,
        )
        alpha_G0, alpha_G0_meta = adaptive_alpha_from_G(G0, alpha_c=args.fisher_alpha_c)
        G0_reg = G0.float() + float(alpha_G0) * torch.eye(
            G0.shape[0],
            device=G0.device,
            dtype=torch.float32,
        )
        raw_fishback0 = torch.linalg.solve(G0_reg, q0.float())
        direction_cosines = {
            "cos_H_vs_fishback": cosine_similarity(raw_output_fisher0, raw_fishback0),
            "cos_q_vs_fishback": cosine_similarity(q0, raw_fishback0),
            "cos_q_vs_H": cosine_similarity(q0, raw_output_fisher0),
            "computed_before_c_min": True,
            "initial_pw": float(pw0),
            "fishback_alpha": float(alpha_G0),
            "fishback_alpha_meta": alpha_G0_meta,
            "output_fisher_alpha": float(output_fisher_initial_meta["alpha"]),
        }
        output_fisher_validation = None
        if args.validate_woodbury and context_id == 0:
            factor0, _ = build_output_fisher_factor(logits0, W_U, top_k=args.top_k)
            factor_check = validate_factor_against_matrix(factor0, H0)
            woodbury_check = validate_woodbury_against_direct(
                factor0,
                q0,
                alpha_c=args.fisher_alpha_c,
            )
            output_fisher_validation = {
                "factor_vs_existing_H": factor_check,
                "woodbury_vs_direct": woodbury_check,
            }
            if not factor_check["passed"] or not woodbury_check["passed"]:
                raise RuntimeError(f"Output Fisher numerical validation failed: {output_fisher_validation}")
        step_size_euclid = (
            None
            if euclidean_calibration_failed
            else float(calibration["selected_step_size"])
        )
        calibration_fisher = None
        calibration_decomposed = None
        fisher_calibration_failed = False
        fisher_step_fallback_to_euclid = False
        step_size_fisher = None
        if "fisher_iter" in methods:
            if args.fisher_variant == "decomposed":
                calibration_decomposed = calibrate_decomposed_step_size(
                    model,
                    input_ids,
                    layer_idx,
                    h0,
                    position,
                    base_ids,
                    target_ids,
                    groups,
                    W_U,
                    J0,
                    alpha_c=args.fisher_alpha_c,
                    c_min=args.decomposed_c_min,
                    target_pw=args.calibration_target_pw,
                    n_steps=args.n_steps,
                    lo=args.calibration_lo,
                    hi=args.calibration_hi,
                    n_binary=args.calibration_iters,
                    top_k=args.top_k,
                )
                calibration_fisher = calibration_decomposed
            else:
                calibration_fisher = calibrate_fisher_step_size(
                    model,
                    input_ids,
                    layer_idx,
                    h0,
                    position,
                    base_ids,
                    target_ids,
                    groups,
                    W_U,
                    J0,
                    alpha_c=args.fisher_alpha_c,
                    target_pw=args.calibration_target_pw,
                    n_steps=args.n_steps,
                    lo=args.calibration_lo,
                    hi=args.calibration_hi,
                    n_binary=args.calibration_iters,
                    sign_eps=args.sign_eps_calibration,
                    top_k=args.top_k,
                )
            fisher_calibration_failed = not bool(calibration_fisher and calibration_fisher.get("success"))
            if not fisher_calibration_failed:
                step_size_fisher = float(calibration_fisher["selected_step_size"])
            elif args.fisher_variant == "decomposed" and step_size_euclid is not None:
                # The validated c=0.5 protocol degrades to the Euclidean
                # calibrated step if the decomposed-direction calibration
                # cannot hit P^W=0.9 within the search bracket.  We still
                # record the failed calibration object for auditability.
                step_size_fisher = step_size_euclid
                fisher_step_fallback_to_euclid = True
                fisher_calibration_failed = False

        calibration_output_fisher = None
        output_fisher_calibration_failed = False
        output_fisher_step_fallback_to_euclid = False
        step_size_output_fisher = None
        if "output_fisher" in methods:

            def output_fisher_direction_fn(h_t: torch.Tensor):
                q_t, pw_t, logits_t = compute_concept_gradient_and_logits(
                    model,
                    input_ids,
                    layer_idx,
                    h_t,
                    position,
                    base_ids,
                    target_ids,
                )
                direction_t, _, direction_meta_t = output_fisher_direction(
                    logits_t,
                    W_U,
                    q_t,
                    top_k=args.top_k,
                    alpha_c=args.fisher_alpha_c,
                    c_min=args.decomposed_c_min,
                    solver=args.output_fisher_solver,
                )
                return direction_t, {
                    "pw": float(pw_t),
                    "alpha": float(direction_meta_t["alpha"]),
                    "solve_relative_residual": float(direction_meta_t["solve"]["relative_residual"]),
                }

            calibration_output_fisher = calibrate_iterative_step_size(
                model,
                input_ids,
                layer_idx,
                h0,
                position,
                groups,
                output_fisher_direction_fn,
                target_pw=args.calibration_target_pw,
                n_steps=args.n_steps,
                lo=args.calibration_lo,
                hi=args.calibration_hi,
                n_binary=args.calibration_iters,
                method_name="output_fisher",
            )
            output_fisher_calibration_failed = not bool(calibration_output_fisher.get("success"))
            if not output_fisher_calibration_failed:
                step_size_output_fisher = float(calibration_output_fisher["selected_step_size"])
            else:
                if step_size_euclid is not None:
                    step_size_output_fisher = step_size_euclid
                    output_fisher_step_fallback_to_euclid = True
                    output_fisher_calibration_failed = False

        fixed_baseline_names = ("caa", "actadd", "iti", "rep_surgery", "reft_r1")
        baseline_directions_for_case = dict(baseline_directions)
        calibration_fixed: dict[str, dict] = {}
        fixed_step_sizes: dict[str, float] = {}
        fixed_calibration_failed: dict[str, bool] = {}
        for fixed_name in fixed_baseline_names:
            if fixed_name not in methods:
                continue
            direction = baseline_directions.get(fixed_name)
            if direction is None:
                calibration_fixed[fixed_name] = {
                    "success": False,
                    "selected_step_size": None,
                    "failure_reason": "missing_direction",
                }
                fixed_calibration_failed[fixed_name] = True
                continue
            calibration_fixed[fixed_name], signed_direction = calibrate_fixed_direction_step_size(
                model,
                input_ids,
                layer_idx,
                h0,
                position,
                groups,
                direction,
                target_pw=args.calibration_target_pw,
                n_steps=args.n_steps,
                lo=args.calibration_lo,
                hi=args.calibration_hi,
                n_binary=args.calibration_iters,
                sign_eps=args.sign_eps_calibration,
            )
            if signed_direction is not None:
                baseline_directions_for_case[fixed_name] = signed_direction
            if calibration_fixed[fixed_name].get("success"):
                fixed_step_sizes[fixed_name] = float(calibration_fixed[fixed_name]["selected_step_size"])
                fixed_calibration_failed[fixed_name] = False
            else:
                fixed_calibration_failed[fixed_name] = True

        paths, method_meta = run_methods_hspace(
            methods,
            model=model,
            input_ids=input_ids,
            layer_idx=layer_idx,
            h0=h0,
            position=position,
            base_ids=base_ids,
            target_ids=target_ids,
            p_orig=p_orig,
            groups=groups,
            step_size=0.0 if step_size_euclid is None else step_size_euclid,
            fisher_step_size=step_size_fisher,
            skip_fisher_iter=fisher_calibration_failed,
            n_steps=args.n_steps,
            stop_prob=args.path_stop_prob,
            sign_eps=args.sign_eps_step,
            baseline_directions=baseline_directions_for_case,
            fixed_step_sizes=fixed_step_sizes,
            skip_methods=(
                {name for name, failed in fixed_calibration_failed.items() if failed}
                | ({"euclidean"} if euclidean_calibration_failed else set())
            ),
            J0=J0,
            W_U=W_U,
            fisher_alpha_c=args.fisher_alpha_c,
            top_k=args.top_k,
            fisher_variant=args.fisher_variant,
            decomposed_c_min=args.decomposed_c_min,
        )
        if "output_fisher" in methods and step_size_output_fisher is not None:
            paths["output_fisher"], method_meta["output_fisher"] = run_output_fisher_path(
                model,
                input_ids,
                layer_idx,
                h0,
                position,
                base_ids,
                target_ids,
                p_orig,
                groups,
                W_U,
                step_size_output_fisher,
                args.n_steps,
                args.path_stop_prob,
                args.fisher_alpha_c,
                args.top_k,
                args.decomposed_c_min,
                args.output_fisher_solver,
            )
            method_meta["output_fisher"]["step_size_source"] = (
                "output_fisher_iterative_calibration"
                if not output_fisher_step_fallback_to_euclid
                else "euclidean_fallback_after_output_fisher_calibration_failed"
            )
            method_meta["output_fisher"]["calibration"] = calibration_output_fisher
        elif "output_fisher" in methods:
            paths["output_fisher"] = []
            method_meta["output_fisher"] = {
                "status": "calibration_failed",
                "calibration": calibration_output_fisher,
            }
        if "fisher_iter" in method_meta:
            method_meta["fisher_iter"]["step_size_source"] = (
                "decomposed_calibration"
                if args.fisher_variant == "decomposed" and not fisher_step_fallback_to_euclid
                else "euclidean_fallback"
                if args.fisher_variant == "decomposed" and fisher_step_fallback_to_euclid
                else "fisher_calibration"
            )
            method_meta["fisher_iter"]["eta_decomposed"] = step_size_fisher
        for fixed_name, calibration_fixed_method in calibration_fixed.items():
            method_meta.setdefault(fixed_name, {})
            method_meta[fixed_name]["calibration"] = calibration_fixed_method
            method_meta[fixed_name]["calibration_failed"] = bool(fixed_calibration_failed.get(fixed_name, False))
            method_meta[fixed_name]["calibrated_step_size"] = fixed_step_sizes.get(fixed_name)

        def logits_from_z(z: torch.Tensor) -> torch.Tensor:
            return model.lm_head(z.to(device=W_U.device, dtype=model.lm_head.weight.dtype)).float()

        if "park_dual" in methods:
            try:
                paths["park_dual"], method_meta["park_dual"] = run_park_dual_path(
                    logits_from_z=logits_from_z,
                    z0=z0,
                    H0=H0,
                    base_ids=base_ids,
                    target_ids=target_ids,
                    p_orig=p_orig,
                    groups=groups,
                    lr=args.park_dual_lr,
                    alpha_reg=args.park_dual_alpha_reg,
                    n_steps=args.park_dual_steps,
                    stop_prob=args.path_stop_prob,
                    sign_eps=args.sign_eps_step,
                )
            except Exception as exc:
                method_meta["park_dual"] = {"status": "failed", "error": repr(exc)}

        target_hits = {}
        for method_name, path in paths.items():
            if method_name == "park_dual":
                target_hits[method_name] = find_exact_z_crossings(
                    logits_from_z,
                    path,
                    z0,
                    p_orig,
                    groups,
                    target_pws=target_pws,
                    tolerance=args.target_hit_tolerance,
                    max_bisect=args.target_hit_bisection_iters,
                )
            else:
                target_hits[method_name] = find_exact_h_crossings(
                    model,
                    input_ids,
                    layer_idx,
                    path,
                    h0,
                    position,
                    p_orig,
                    groups,
                    target_pws=target_pws,
                    tolerance=args.target_hit_tolerance,
                    max_bisect=args.target_hit_bisection_iters,
                )

        serializable_paths = {name: strip_tensors_from_path(path) for name, path in paths.items()}
        first_path = next((path for path in serializable_paths.values() if path), None)
        return {
            **record_base,
            "status": "success",
            "sanity": sanity,
            "calibration": calibration,
            "calibration_euclid": calibration,
            "calibration_fisher": calibration_fisher,
            "calibration_decomposed": calibration_decomposed,
            "calibration_output_fisher": calibration_output_fisher,
            "calibration_fixed": calibration_fixed,
            "calibrated_step_size_euclid": step_size_euclid,
            "calibrated_step_size_fisher": step_size_fisher,
            "calibrated_step_size_output_fisher": step_size_output_fisher,
            "calibrated_step_size_fixed": fixed_step_sizes,
            "euclidean_calibration_failed": euclidean_calibration_failed,
            "fisher_calibration_failed": fisher_calibration_failed,
            "fisher_step_fallback_to_euclid": fisher_step_fallback_to_euclid,
            "output_fisher_calibration_failed": output_fisher_calibration_failed,
            "output_fisher_step_fallback_to_euclid": output_fisher_step_fallback_to_euclid,
            "fixed_calibration_failed": fixed_calibration_failed,
            **{f"eta_{name}": fixed_step_sizes.get(name) for name in fixed_baseline_names if name in methods},
            **{f"{name}_calibration_failed": fixed_calibration_failed.get(name) for name in fixed_baseline_names if name in methods},
            "initial": {
                "concept_prob": float(first_path[0]["concept_prob"]) if first_path else None,
                "prob_base": float(first_path[0]["prob_base"]) if first_path else None,
                "prob_target": float(first_path[0]["prob_target"]) if first_path else None,
            },
            "jacobian": {"method": jac_method, "shape": [int(J0.shape[0]), int(J0.shape[1])]},
            "H_z": H_meta,
            "spectral": spectral,
            "direction_cosines": direction_cosines,
            "output_fisher_initial": output_fisher_initial_meta,
            "output_fisher_validation": output_fisher_validation,
            "baseline_meta": baseline_meta,
            "method_meta": method_meta,
            "paths": serializable_paths,
            "target_hits": target_hits,
            "elapsed_sec": time.time() - start_time,
        }
    except Exception as exc:
        if args.fail_fast:
            raise
        return {
            **record_base,
            "status": "method_failed",
            "error": repr(exc),
            "elapsed_sec": time.time() - start_time,
        }


def main() -> None:
    args = parse_args()
    if args.case_shard_count < 1:
        raise ValueError("--case-shard-count must be >= 1.")
    if not (0 <= args.case_shard_index < args.case_shard_count):
        raise ValueError("--case-shard-index must be in [0, case_shard_count).")

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false.")
    dtype = model_dtype(args.dtype)
    output_dir = output_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = output_dir / "metric_ladder_cases.jsonl"
    final_json_path = output_dir / "metric_ladder_results.json"

    concepts = parse_csv(args.concepts)
    layers = parse_int_csv(args.layers)
    target_pws = parse_float_csv(args.target_pws)
    methods = parse_csv(args.methods)
    allowed_methods = set(DEFAULT_METHODS)
    unknown_methods = sorted(set(methods) - allowed_methods)
    if unknown_methods:
        raise ValueError(f"Unknown methods: {unknown_methods}")

    existing_all = dedupe_records(read_jsonl(jsonl_path)) if args.resume else []
    existing = [r for r in existing_all if r.get("experiment_version") == EXPERIMENT_VERSION]
    if args.resume and len(existing_all) != len(existing):
        print(
            f"Ignoring {len(existing_all) - len(existing)} stale records from earlier experiment versions "
            f"in {jsonl_path}. Use a fresh --output-dir for the cleanest run."
        )
    completed = {r["case_key"] for r in existing}

    print(f"Loading model={args.model_name} on {device}, dtype={dtype}")
    model, tokenizer = load_model_and_tokenizer(
        args.model_name,
        device=device,
        dtype=dtype,
        cache_dir=args.cache_dir,
        attn_implementation=args.attn_implementation,
    )
    W_U = model.lm_head.weight.detach().float().to(device)

    cache_dir = resolve_context_cache_dir(args.context_cache_dir)
    park_data_dir = Path(args.park_data_dir)
    tokenization_report = {
        "experiment_version": EXPERIMENT_VERSION,
        "model_name": args.model_name,
        "concepts": {},
    }

    global_case_idx = -1
    for concept in concepts:
        mapping, mapping_meta = load_park_mapping(concept, park_data_dir, download=args.download_park_data)
        valid_pairs, invalid_pairs, groups = mapping_to_token_pairs(tokenizer, concept, mapping)
        if not groups:
            raise RuntimeError(f"{concept}: no valid token groups after tokenizer filtering.")
        try:
            contexts, context_meta = load_context_cache(
                cache_dir,
                concept,
                n_train_per_class=args.n_train_per_class,
                n_test_contexts=args.n_test_contexts,
            )
        except Exception:
            if not args.build_contexts_if_missing:
                raise
            print(f"{concept}: context cache missing/incomplete; rebuilding selected contexts")
            if args.contexts_text_file:
                text_source = read_texts_file(Path(args.contexts_text_file))
                source_desc = str(args.contexts_text_file)
            else:
                text_source = iter_c4_direct_shards(
                    mirror_base_url=args.c4_direct_base_url,
                    dataset_config=args.c4_dataset_config,
                    split=args.c4_split,
                    num_shards=args.c4_num_shards,
                    start_shard=args.c4_start_shard,
                    shard_cache_dir=args.c4_shard_cache_dir,
                    retries=args.c4_retries,
                    timeout=args.c4_timeout,
                )
                source_desc = f"direct_c4:{args.c4_direct_base_url}/{args.c4_dataset_config}/{args.c4_split}"
            rebuilt = select_contexts_park(
                model,
                tokenizer,
                concept,
                groups,
                device=device,
                text_source=text_source,
                max_scan_sequences=args.max_scan_sequences,
                max_tokens=args.max_tokens,
                n_train_per_class=args.n_train_per_class,
                n_test_contexts=args.n_test_contexts,
                top3_prob_threshold=args.top3_prob_threshold,
            )
            rebuilt["metadata"]["context_source"] = source_desc
            save_json(rebuilt, cache_dir / f"{concept}_contexts.json")
            contexts, context_meta = load_context_cache(
                cache_dir,
                concept,
                n_train_per_class=args.n_train_per_class,
                n_test_contexts=args.n_test_contexts,
            )
        tokenization_report["concepts"][concept] = {
            **mapping_meta,
            "valid_pairs": len(valid_pairs),
            "invalid_pairs": len(invalid_pairs),
            "groups": len(groups),
            "context_cache": context_meta,
            "valid_pair_preview": valid_pairs[:10],
            "invalid_pair_preview": invalid_pairs[:10],
        }
        print(
            f"{concept}: valid_pairs={len(valid_pairs)}, groups={len(groups)}, "
            f"train {len(contexts['train_base'])}/{len(contexts['train_target'])}, "
            f"test_base={len(contexts['test_base'])}"
        )
        base_ids, target_ids = build_concept_id_tensors(groups, device)

        for layer_idx in layers:
            pending = []
            for context_id, ctx in enumerate(contexts["test_base"]):
                global_case_idx += 1
                if global_case_idx % args.case_shard_count != args.case_shard_index:
                    continue
                key = case_key(concept, layer_idx, context_id)
                if args.resume and key in completed:
                    continue
                pending.append((context_id, ctx))
            if not pending:
                continue

            fixed_baseline_methods = ("caa", "actadd", "iti", "rep_surgery", "reft_r1")
            need_baselines = any(m in methods for m in fixed_baseline_methods)
            baseline_directions: dict[str, torch.Tensor] = {}
            baseline_meta: dict = {"computed": False}
            if need_baselines:
                requested_fixed = [m for m in fixed_baseline_methods if m in methods]
                print(f"{concept} layer {layer_idx}: computing fixed baselines {requested_fixed}")
                baseline_directions, baseline_meta = compute_layer_baselines(
                    model,
                    contexts["train_base"],
                    contexts["train_target"],
                    layer_idx,
                    device=device,
                    iti_top_k_heads=args.iti_top_k_heads,
                    include_rep_surgery="rep_surgery" in methods,
                    include_reft_r1="reft_r1" in methods,
                    rep_surgery_reg_scale=args.rep_surgery_reg_scale,
                    reft_lambda_l1=args.reft_lambda_l1,
                    reft_lr=args.reft_lr,
                    reft_steps=args.reft_steps,
                    reft_seed=args.reft_seed,
                )
                baseline_meta["computed"] = True

            for context_id, ctx in tqdm(pending, desc=f"{concept} L{layer_idx}", unit="case"):
                input_ids, position = prepare_context_tensor(ctx, device)
                record = process_case(
                    args=args,
                    model=model,
                    W_U=W_U,
                    input_ids=input_ids,
                    position=position,
                    concept=concept,
                    layer_idx=layer_idx,
                    context_id=context_id,
                    context=ctx,
                    groups=groups,
                    base_ids=base_ids,
                    target_ids=target_ids,
                    baseline_directions=baseline_directions,
                    baseline_meta=baseline_meta,
                    methods=methods,
                    target_pws=target_pws,
                )
                append_jsonl(jsonl_path, record)
                completed.add(record["case_key"])
                if record.get("status") != "success":
                    print(f"{record['case_key']}: {record.get('status')} {record.get('error', '')}")
                if device.type == "cuda":
                    torch.cuda.empty_cache()

    save_json(tokenization_report, output_dir / "experiment_2_final_tokenization_report.json")
    records = [
        r
        for r in dedupe_records(read_jsonl(jsonl_path))
        if r.get("experiment_version") == EXPERIMENT_VERSION
    ]
    final_payload = {
        "experiment_version": EXPERIMENT_VERSION,
        "config": {
            "model_name": args.model_name,
            "concepts": concepts,
            "layers": layers,
            "n_train_per_class": args.n_train_per_class,
            "n_test_contexts": args.n_test_contexts,
            "target_pws": target_pws,
            "methods": methods,
            "fisher_alpha_c": args.fisher_alpha_c,
            "fisher_variant": args.fisher_variant,
            "decomposed_c_min": args.decomposed_c_min,
            "independent_fisher_step_calibration": True,
            "decomposed_fisher_protocol": "c_min=0.3 with independent iterative calibration; fallback to eta_euclid if calibration fails",
            "output_fisher_protocol": "H is recomputed every step; exact regularized inverse; same q and c_min=0.3 as FishBack",
            "output_fisher_solver": args.output_fisher_solver,
            "woodbury_validation": bool(args.validate_woodbury),
            "independent_fixed_baseline_step_calibration": True,
            "fixed_baseline_calibration_protocol": "Each fixed direction is sign-corrected and independently binary-searched for P^W=0.9 within the same 30-step budget.",
            "calibration_target_pw": args.calibration_target_pw,
            "n_steps": args.n_steps,
            "iti_top_k_heads": args.iti_top_k_heads,
            "rep_surgery_reg_scale": args.rep_surgery_reg_scale,
            "reft_lambda_l1": args.reft_lambda_l1,
            "reft_lr": args.reft_lr,
            "reft_steps": args.reft_steps,
            "reft_seed": args.reft_seed,
            "park_dual_steps": args.park_dual_steps,
            "target_hit_tolerance": args.target_hit_tolerance,
            "hook_sanity_threshold": args.hook_sanity_threshold,
            "case_shard_index": args.case_shard_index,
            "case_shard_count": args.case_shard_count,
        },
        "cases": records,
    }
    save_json(final_payload, final_json_path)
    ladder_outputs = write_ladder_outputs(
        records,
        output_dir,
        target_pws,
        default_model="gpt2-small",
    )
    print(f"Wrote JSONL: {jsonl_path}")
    print(f"Wrote results: {final_json_path}")
    for name, path in ladder_outputs.items():
        print(f"Wrote {name}: {path}")


if __name__ == "__main__":
    main()
