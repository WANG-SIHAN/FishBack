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
from calibrate import calibrate_direction_step_size, calibrate_iterative_step_size, sign_correct_direction
from config import (
    DEFAULT_CONCEPTS,
    DEFAULT_CONTEXT_CACHE_DIR,
    DEFAULT_METHODS,
    DEFAULT_PARK_DATA_DIR,
    DEFAULT_TARGET_PWS,
    EXPERIMENT_VERSION,
    HERE,
    default_layers_for_n_layers,
    infer_model_key,
    infer_head_dim,
    model_dtype,
    parse_csv,
    parse_float_csv,
    parse_int_csv,
)
from data import (
    build_concept_groups,
    filter_pairs_by_frequency,
    iter_c4_direct_shards,
    load_context_cache,
    load_park_mapping,
    mapping_to_token_pairs,
    read_texts_file,
    save_json,
    select_contexts_park,
)
from evaluate import find_exact_h_crossings, strip_tensors_from_path
from fisher import spectral_analysis_lowrank
from forward import LLMTail, load_model_and_tokenizer, model_precision_context
from gradient import build_concept_id_tensors, compute_concept_gradient, normalize
from gsvd import (
    check_jvp_preflight,
    compute_H_z,
    randomized_G_svd_augmented,
    record_alignment_jvp,
    verify_z_logits_consistency,
)
from steering import (
    fisher_decomposed_direction_lowrank,
    run_euclidean_gradient_path,
    run_fisher_decomposed_path,
    run_fixed_direction_path,
)
from summarize import build_summary, write_summary


def output_path(path_text: str) -> Path:
    path = Path(path_text)
    if path.is_absolute():
        return path
    return HERE / path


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
            if line:
                records.append(json.loads(line))
    return records


def case_key(model_key: str, concept: str, layer: int, context_id: int) -> str:
    return f"{model_key}|{concept}|L{int(layer)}|C{int(context_id)}"


def dedupe_records(records: list[dict]) -> list[dict]:
    by_key = {}
    order = []
    for record in records:
        key = record.get("case_key")
        if not key:
            key = case_key(record.get("model_key", "unknown"), record.get("concept", "unknown"), record.get("layer", -1), record.get("context_id", -1))
            record["case_key"] = key
        if key not in by_key:
            order.append(key)
        by_key[key] = record
    return [by_key[key] for key in order]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Qwen3-8B JVP z-space decomposed Fisher experiment.")
    parser.add_argument("--model-name", "--model", dest="model_name", required=True)
    parser.add_argument("--model-key", default="auto", choices=["auto", "qwen3"])
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--device-map", default="auto")
    parser.add_argument("--dtype", default="float16", choices=["float16", "fp16", "bfloat16", "bf16", "float32", "fp32"])
    parser.add_argument("--attn-implementation", default="eager")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--concepts", default=",".join(DEFAULT_CONCEPTS))
    parser.add_argument("--layers", default=None)
    parser.add_argument("--n-train-per-class", type=int, default=200)
    parser.add_argument("--n-test-contexts", type=int, default=100)
    parser.add_argument("--target-pws", default=",".join(str(x) for x in DEFAULT_TARGET_PWS))
    parser.add_argument("--methods", default=",".join(DEFAULT_METHODS))
    parser.add_argument("--fisher-alpha-c", type=float, default=1.0)
    parser.add_argument("--decomposed-c-min", type=float, default=0.5)
    parser.add_argument("--n-steps", type=int, default=30)
    parser.add_argument("--target-hit-tolerance", type=float, default=1e-3)
    parser.add_argument("--target-hit-bisection-iters", type=int, default=30)
    parser.add_argument("--tail-sanity-threshold", type=float, default=1e-2)
    parser.add_argument("--calibration-target-pw", type=float, default=0.9)
    parser.add_argument("--calibration-lo", type=float, default=0.1)
    parser.add_argument("--calibration-hi", type=float, default=50.0)
    parser.add_argument("--calibration-iters", type=int, default=15)
    parser.add_argument("--sign-eps-calibration", type=float, default=1e-2)
    parser.add_argument("--sign-eps-step", type=float, default=1e-3)
    parser.add_argument("--path-stop-prob", type=float, default=0.95)
    parser.add_argument("--top-k", type=int, default=1000)
    parser.add_argument("--gsvd-rank", type=int, default=50)
    parser.add_argument("--gsvd-oversampling", type=int, default=20)
    parser.add_argument("--gsvd-hz-pullbacks", type=int, default=20)
    parser.add_argument("--gsvd-precision", default="model", choices=["float32", "model"])
    parser.add_argument("--gsvd-seed", type=int, default=42)
    parser.add_argument("--jvp-method", default="auto", choices=["auto", "torch_func", "double_backward"])
    parser.add_argument("--jvp-preflight", default="first", choices=["none", "first", "all"])
    parser.add_argument("--jvp-repeat-threshold", type=float, default=1e-5)
    parser.add_argument("--jvp-psd-floor", type=float, default=-1e-8)
    parser.add_argument("--alignment-active-Hz", type=int, default=10)
    parser.add_argument("--alignment-random", type=int, default=8)
    parser.add_argument("--pair-filter-top-n", type=int, default=100)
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
    parser.add_argument("--max-scan-sequences", type=int, default=300000)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--top3-prob-threshold", type=float, default=0.7)
    parser.add_argument("--add-special-tokens", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--min-position", type=int, default=1)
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


def qwen3_architecture_metadata(model) -> dict:
    config = getattr(model, "config", None)
    backbone = getattr(model, "model", None)
    layers = getattr(backbone, "layers", [])
    n_layers = int(getattr(config, "num_hidden_layers", len(layers)))
    hidden_size = int(getattr(config, "hidden_size", 0))
    n_heads = int(getattr(config, "num_attention_heads", 0))
    head_dim = infer_head_dim(model)
    norm = getattr(backbone, "norm", None)
    layer0 = layers[0] if len(layers) else None
    attn = getattr(layer0, "self_attn", None)
    has_q_norm = bool(hasattr(attn, "q_norm")) if attn is not None else False
    has_k_norm = bool(hasattr(attn, "k_norm")) if attn is not None else False
    return {
        "num_hidden_layers": n_layers,
        "hidden_size": hidden_size,
        "num_attention_heads": n_heads,
        "head_dim": int(head_dim),
        "final_norm_type": type(norm).__name__ if norm is not None else None,
        "has_q_norm": has_q_norm,
        "has_k_norm": has_k_norm,
        "has_qk_norm": bool(has_q_norm or has_k_norm),
        "vocab_size": int(getattr(config, "vocab_size", 0)),
    }


def process_case(
    *,
    args: argparse.Namespace,
    model,
    model_key: str,
    model_name: str,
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
    run_jvp_preflight: bool,
) -> dict:
    start_time = time.time()
    key = case_key(model_key, concept, layer_idx, context_id)
    record_base = {
        "experiment_version": EXPERIMENT_VERSION,
        "case_key": key,
        "model": model_name,
        "model_key": model_key,
        "concept": concept,
        "layer": int(layer_idx),
        "context_id": int(context_id),
        "context_type": context.get("context_type"),
        "position": int(position),
        "seq_len": int(input_ids.shape[1]),
        "n_concept_groups": int(len(groups)),
        "n_base_concept_ids": int(base_ids.numel()),
        "n_target_concept_ids": int(target_ids.numel()),
        "context_text_preview": context.get("text", "")[:240],
    }
    try:
        tail = LLMTail(model, input_ids, layer_idx, position)
        h0 = tail.h0.detach().float()
        sanity = tail.sanity_check(threshold=args.tail_sanity_threshold)
        if not sanity["passed"]:
            return {**record_base, "status": "sanity_failed", "sanity": sanity, "elapsed_sec": time.time() - start_time}

        logits0 = tail.logits_full.detach().float()
        p_orig = torch.softmax(logits0, dim=0).detach()
        jvp_preflight = None
        alignment = None
        pw0_gsvd = None
        gsvd_sanity = None
        with model_precision_context(model, args.gsvd_precision) as gsvd_precision_meta:
            tail_gsvd = LLMTail(model, input_ids, layer_idx, position)
            h0_gsvd = tail_gsvd.h0.detach().float()
            logits0_gsvd = tail_gsvd.logits_full.detach().float()
            _, z0_gsvd = tail_gsvd.forward(h0_gsvd, grad=False)
            z_norm_gsvd = float(torch.linalg.norm(z0_gsvd.float()).detach().cpu().item())
            softcap_value = getattr(model.config, "final_logit_softcapping", None)
            try:
                softcap_value = None if softcap_value is None else float(softcap_value)
            except Exception:
                softcap_value = None
            if softcap_value is not None:
                return {
                    **record_base,
                    "status": "qwen3_softcap_unexpected",
                    "sanity": sanity,
                    "final_logit_softcapping": softcap_value,
                    "elapsed_sec": time.time() - start_time,
                }
            W_U = model.lm_head.weight.detach()
            lm_bias = getattr(model.lm_head, "bias", None)
            z_logits_check = verify_z_logits_consistency(
                z0_gsvd,
                W_U,
                logits0_gsvd,
                softcap=None,
                bias=lm_bias,
            )
            if not z_logits_check["passed"]:
                return {
                    **record_base,
                    "status": "z_logits_consistency_failed",
                    "sanity": sanity,
                    "gsvd_sanity": gsvd_sanity,
                    "gsvd_precision": gsvd_precision_meta,
                    "z_logits_consistency": z_logits_check,
                    "elapsed_sec": time.time() - start_time,
                }
            H_z, H_z_meta = compute_H_z(
                z0_gsvd,
                W_U,
                logits0_gsvd,
                softcap=None,
                top_k=args.top_k,
            )
            gsvd_sanity = tail_gsvd.sanity_check(threshold=args.tail_sanity_threshold)
            if not gsvd_sanity["passed"]:
                return {
                    **record_base,
                    "status": "gsvd_precision_sanity_failed",
                    "sanity": sanity,
                    "gsvd_sanity": gsvd_sanity,
                    "gsvd_precision": gsvd_precision_meta,
                    "elapsed_sec": time.time() - start_time,
                }
            if run_jvp_preflight:
                jvp_preflight = check_jvp_preflight(
                    tail_gsvd,
                    h0_gsvd,
                    H_z,
                    seed=args.gsvd_seed,
                    repeat_threshold=args.jvp_repeat_threshold,
                    psd_floor=args.jvp_psd_floor,
                    jvp_method=args.jvp_method,
                )
                if not jvp_preflight["passed"]:
                    return {
                        **record_base,
                        "status": "jvp_preflight_failed",
                        "sanity": sanity,
                        "gsvd_sanity": gsvd_sanity,
                        "gsvd_precision": gsvd_precision_meta,
                        "jvp_preflight": jvp_preflight,
                        "elapsed_sec": time.time() - start_time,
                    }

            q0_gsvd, pw0_gsvd = compute_concept_gradient(tail_gsvd, h0_gsvd, base_ids, target_ids)
            eig_vals, eig_vecs, gsvd_meta = randomized_G_svd_augmented(
                tail_gsvd,
                h0_gsvd,
                H_z,
                q0_gsvd,
                rank=args.gsvd_rank,
                oversampling=args.gsvd_oversampling,
                n_hz_pullbacks=args.gsvd_hz_pullbacks,
                seed=args.gsvd_seed,
                show_progress=True,
                jvp_method=args.jvp_method,
            )
            alignment = record_alignment_jvp(
                tail_gsvd,
                h0_gsvd,
                H_z,
                q0_gsvd,
                eig_vecs,
                n_active=args.alignment_active_Hz,
                n_random=args.alignment_random,
                seed=args.gsvd_seed + 1009,
                jvp_method=args.jvp_method,
            )
            gsvd_meta["precision"] = gsvd_precision_meta
            gsvd_meta["sanity"] = gsvd_sanity
            gsvd_meta["z_norm"] = z_norm_gsvd
            gsvd_meta["H_z"] = H_z_meta
            gsvd_meta["z_logits_consistency"] = z_logits_check
            gsvd_meta["initial_q_norm"] = float(torch.linalg.norm(q0_gsvd).detach().cpu().item())
            gsvd_meta["initial_pw"] = float(pw0_gsvd)
        if jvp_preflight is not None:
            gsvd_meta["jvp_preflight"] = jvp_preflight
        spectral = spectral_analysis_lowrank(eig_vals, h0.numel())

        calibrations: dict[str, dict] = {}
        signed_directions: dict[str, torch.Tensor] = {}
        method_meta: dict[str, dict] = {}
        paths: dict[str, list[dict]] = {}

        if "euclidean" in methods:
            def euclidean_direction_fn(h_t: torch.Tensor):
                q, pw = compute_concept_gradient(tail, h_t, base_ids, target_ids)
                direction = normalize(q)
                direction, sign_meta = sign_correct_direction(tail, h_t, direction, groups, eps=args.sign_eps_step)
                return direction, {
                    "pw": float(pw),
                    "q_grad_norm": float(torch.linalg.norm(q).detach().cpu().item()),
                    **sign_meta,
                }

            cal_euc = calibrate_iterative_step_size(
                tail,
                h0,
                groups,
                euclidean_direction_fn,
                target_pw=args.calibration_target_pw,
                n_steps=args.n_steps,
                lo=args.calibration_lo,
                hi=args.calibration_hi,
                n_binary=args.calibration_iters,
                method_name="euclidean",
            )
            calibrations["euclidean"] = cal_euc

        if "ours" in methods:
            try:
                q0, pw0 = compute_concept_gradient(tail, h0, base_ids, target_ids)

                def fisher_direction_fn(h_t: torch.Tensor):
                    q, pw = compute_concept_gradient(tail, h_t, base_ids, target_ids)
                    direction, direction_meta = fisher_decomposed_direction_lowrank(
                        eig_vals,
                        eig_vecs,
                        q,
                        alpha_c=args.fisher_alpha_c,
                        c_min=args.decomposed_c_min,
                    )
                    return direction, {"pw": float(pw), **direction_meta}

                cal_ours = calibrate_iterative_step_size(
                    tail,
                    h0,
                    groups,
                    fisher_direction_fn,
                    target_pw=args.calibration_target_pw,
                    n_steps=args.n_steps,
                    lo=args.calibration_lo,
                    hi=args.calibration_hi,
                    n_binary=args.calibration_iters,
                    method_name="ours",
                )
                cal_ours["initial_pw_from_grad_forward"] = float(pw0)
                cal_ours["q_grad_norm"] = float(torch.linalg.norm(q0).detach().cpu().item())
                calibrations["ours"] = cal_ours
            except Exception as exc:
                calibrations["ours"] = {
                    "success": False,
                    "selected_step_size": None,
                    "target_pw": float(args.calibration_target_pw),
                    "failure_reason": "initial_fisher_direction_failed",
                    "error": repr(exc),
                }
        fixed_methods = ["caa", "actadd", "iti", "rep_surgery", "reft_r1"]
        for name in fixed_methods:
            if name not in methods:
                continue
            direction = baseline_directions.get(name)
            if direction is None:
                calibrations[name] = {"success": False, "selected_step_size": None, "failure_reason": "missing_direction"}
                continue
            cal, signed = calibrate_direction_step_size(
                tail,
                h0,
                groups,
                direction,
                target_pw=args.calibration_target_pw,
                n_steps=args.n_steps,
                lo=args.calibration_lo,
                hi=args.calibration_hi,
                n_binary=args.calibration_iters,
                sign_eps=args.sign_eps_calibration,
            )
            calibrations[name] = cal
            if signed is not None:
                signed_directions[name] = signed

        if "euclidean" in methods and calibrations.get("euclidean", {}).get("success"):
            paths["euclidean"], method_meta["euclidean"] = run_euclidean_gradient_path(
                tail,
                h0,
                base_ids,
                target_ids,
                p_orig,
                groups,
                float(calibrations["euclidean"]["selected_step_size"]),
                args.n_steps,
                args.path_stop_prob,
                args.sign_eps_step,
            )
        elif "euclidean" in methods:
            method_meta["euclidean"] = {"status": "calibration_failed", "calibration": calibrations.get("euclidean")}
            paths["euclidean"] = []

        for name in fixed_methods:
            if name not in methods:
                continue
            if calibrations.get(name, {}).get("success") and name in signed_directions:
                paths[name], method_meta[name] = run_fixed_direction_path(
                    tail,
                    h0,
                    p_orig,
                    groups,
                    signed_directions[name],
                    float(calibrations[name]["selected_step_size"]),
                    args.n_steps,
                    args.path_stop_prob,
                    name,
                    apply_sign_correction=False,
                    sign_eps=args.sign_eps_step,
                )
            else:
                method_meta[name] = {"status": "calibration_failed", "calibration": calibrations.get(name)}
                paths[name] = []

        if "ours" in methods:
            if calibrations.get("ours", {}).get("success"):
                ours_step_size = float(calibrations["ours"]["selected_step_size"])
                ours_step_source = "iterative_fisher_calibration"
            elif calibrations.get("euclidean", {}).get("success"):
                ours_step_size = float(calibrations["euclidean"]["selected_step_size"])
                ours_step_source = "euclidean_fallback_after_fisher_calibration_failed"
            else:
                method_meta["ours"] = {"status": "calibration_failed", "calibration": calibrations.get("ours")}
                paths["ours"] = []
                ours_step_size = None
                ours_step_source = "unavailable"
            if ours_step_size is not None:
                paths["ours"], method_meta["ours"] = run_fisher_decomposed_path(
                    tail,
                    h0,
                    base_ids,
                    target_ids,
                    p_orig,
                    groups,
                    eig_vals,
                    eig_vecs,
                    ours_step_size,
                    args.n_steps,
                    args.path_stop_prob,
                    args.fisher_alpha_c,
                    args.decomposed_c_min,
                )
                method_meta["ours"]["step_size_source"] = ours_step_source
                method_meta["ours"]["fisher_calibration_failed"] = not bool(calibrations.get("ours", {}).get("success"))

        target_hits = {}
        for method_name, path in paths.items():
            if path:
                target_hits[method_name] = find_exact_h_crossings(
                    tail,
                    path,
                    h0,
                    p_orig,
                    groups,
                    target_pws=target_pws,
                    tolerance=args.target_hit_tolerance,
                    max_bisect=args.target_hit_bisection_iters,
                )
            else:
                target_hits[method_name] = {}

        serializable_paths = {name: strip_tensors_from_path(path) for name, path in paths.items()}
        first_path = next((path for path in serializable_paths.values() if path), None)

        def kl_by_target(method_name: str) -> dict[str, float | None]:
            out = {}
            for target in target_pws:
                key_t = f"{float(target):g}"
                hit = (target_hits.get(method_name) or {}).get(key_t) or {}
                value = hit.get("kl_offtarget")
                out[key_t] = None if value is None else float(value)
            return out

        return {
            **record_base,
            "status": "success",
            "sanity": sanity,
            "fisher_space": "z_topk_jvp_exact",
            "gsvd": gsvd_meta,
            "jvp_preflight": jvp_preflight,
            "spectral": spectral,
            "alignment": alignment,
            "pw_init": pw0_gsvd,
            "kl_offtarget_fisher": kl_by_target("ours"),
            "kl_offtarget_ours": kl_by_target("ours"),
            "kl_offtarget_euclidean": kl_by_target("euclidean"),
            "calibrations": calibrations,
            "calibrated_step_sizes": {
                method: cal.get("selected_step_size") for method, cal in calibrations.items() if isinstance(cal, dict)
            },
            "initial": {
                "concept_prob": float(first_path[0]["concept_prob"]) if first_path else None,
                "prob_base": float(first_path[0]["prob_base"]) if first_path else None,
                "prob_target": float(first_path[0]["prob_target"]) if first_path else None,
            },
            "baseline_meta": baseline_meta,
            "method_meta": method_meta,
            "paths": serializable_paths,
            "target_hits": target_hits,
            "elapsed_sec": time.time() - start_time,
        }
    except Exception as exc:
        if args.fail_fast:
            raise
        return {**record_base, "status": "method_failed", "error": repr(exc), "elapsed_sec": time.time() - start_time}


def main() -> None:
    args = parse_args()
    if args.case_shard_count < 1:
        raise ValueError("--case-shard-count must be >= 1.")
    if not (0 <= args.case_shard_index < args.case_shard_count):
        raise ValueError("--case-shard-index must be in [0, case_shard_count).")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false.")

    model_key = infer_model_key(args.model_name, args.model_key)
    requested_layers = parse_int_csv(args.layers) if args.layers else None
    concepts = parse_csv(args.concepts)
    target_pws = parse_float_csv(args.target_pws)
    methods = parse_csv(args.methods)
    unknown_methods = sorted(set(methods) - set(DEFAULT_METHODS))
    if unknown_methods:
        raise ValueError(f"Unknown methods: {unknown_methods}")

    output_dir = output_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = output_dir / "experiment_qwen3_cases.jsonl"
    final_json_path = output_dir / "experiment_qwen3_results.json"
    summary_json_path = output_dir / "experiment_qwen3_summary.json"
    summary_csv_path = output_dir / "experiment_qwen3_summary.csv"

    existing_all = dedupe_records(read_jsonl(jsonl_path)) if args.resume else []
    existing = [r for r in existing_all if r.get("experiment_version") == EXPERIMENT_VERSION]
    if args.resume and len(existing_all) != len(existing):
        print(
            f"Ignoring {len(existing_all) - len(existing)} stale records from older experiment versions in {jsonl_path}."
        )
    completed = {r["case_key"] for r in existing}

    dtype = model_dtype(args.dtype)
    print(f"Loading model={args.model_name} ({model_key}) on {args.device}, dtype={dtype}, device_map={args.device_map}")
    model, tokenizer = load_model_and_tokenizer(
        args.model_name,
        dtype=dtype,
        cache_dir=args.cache_dir,
        device_map=args.device_map,
        device=device,
        attn_implementation=args.attn_implementation,
        local_files_only=args.local_files_only,
    )
    softcap = getattr(model.config, "final_logit_softcapping", None)
    if softcap is not None:
        try:
            softcap = float(softcap)
        except Exception:
            pass
    if softcap is not None:
        raise RuntimeError(f"Qwen3 experiment requires no final_logit_softcapping, but config reports {softcap}.")
    arch_meta = qwen3_architecture_metadata(model)
    layers = requested_layers if requested_layers is not None else default_layers_for_n_layers(arch_meta["num_hidden_layers"])
    invalid_layers = [layer for layer in layers if layer < 0 or layer >= arch_meta["num_hidden_layers"]]
    if invalid_layers:
        raise ValueError(f"Layer indices out of range for {arch_meta['num_hidden_layers']} layers: {invalid_layers}")
    print(f"Detected final_logit_softcapping={softcap}")
    print(
        "Qwen3 architecture: "
        f"layers={arch_meta['num_hidden_layers']}, hidden={arch_meta['hidden_size']}, "
        f"heads={arch_meta['num_attention_heads']}, head_dim={arch_meta['head_dim']}, "
        f"final_norm={arch_meta['final_norm_type']}, QK-Norm={arch_meta['has_qk_norm']}"
    )
    print(f"Target layers: {layers}")
    head_dim = int(arch_meta["head_dim"])
    cache_dir = Path(args.context_cache_dir)
    if not cache_dir.is_absolute():
        cache_dir = HERE / cache_dir
    park_data_dir = Path(args.park_data_dir)
    if not park_data_dir.is_absolute():
        park_data_dir = HERE / park_data_dir

    tokenization_report = {
        "experiment_version": EXPERIMENT_VERSION,
        "model_name": args.model_name,
        "model_key": model_key,
        "final_logit_softcapping": softcap,
        "architecture": arch_meta,
        "concepts": {},
    }

    global_case_idx = -1
    first_case_needing_stability = True
    for concept in concepts:
        mapping, mapping_meta = load_park_mapping(concept, park_data_dir, download=args.download_park_data)
        valid_pairs, invalid_pairs, groups = mapping_to_token_pairs(tokenizer, concept, mapping)
        if not groups:
            raise RuntimeError(f"{concept}: no valid token groups after tokenizer filtering.")
        try:
            contexts, context_meta = load_context_cache(
                cache_dir,
                model_key,
                concept,
                n_train_per_class=args.n_train_per_class,
                n_test_contexts=args.n_test_contexts,
            )
        except Exception:
            if not args.build_contexts_if_missing:
                raise
            print(f"{model_key}/{concept}: context cache missing or incomplete; rebuilding from text source")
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
                add_special_tokens=args.add_special_tokens,
                min_position=args.min_position,
            )
            rebuilt["metadata"]["context_source"] = source_desc
            save_json(rebuilt, cache_dir / f"{model_key}_{concept}_contexts.json")
            contexts, context_meta = load_context_cache(
                cache_dir,
                model_key,
                concept,
                n_train_per_class=args.n_train_per_class,
                n_test_contexts=args.n_test_contexts,
            )
        all_valid_pair_count = len(valid_pairs)
        all_group_count = len(groups)
        valid_pairs, pair_filter_meta = filter_pairs_by_frequency(
            model,
            valid_pairs,
            contexts["test_base"],
            device=device,
            top_n=args.pair_filter_top_n,
        )
        groups = build_concept_groups(valid_pairs)
        if not groups:
            raise RuntimeError(f"{concept}: no groups left after pair frequency filtering.")
        tokenization_report["concepts"][concept] = {
            **mapping_meta,
            "valid_pairs_before_filter": all_valid_pair_count,
            "valid_groups_before_filter": all_group_count,
            "valid_pairs": len(valid_pairs),
            "invalid_pairs": len(invalid_pairs),
            "groups": len(groups),
            "pair_filter": pair_filter_meta,
            "valid_pair_preview": valid_pairs[:10],
            "invalid_pair_preview": invalid_pairs[:10],
            "context_cache": context_meta,
        }
        print(
            f"{model_key}/{concept}: valid_pairs={all_valid_pair_count}->{len(valid_pairs)}, groups={all_group_count}->{len(groups)}, "
            f"pair_mass_coverage={pair_filter_meta.get('mass_coverage'):.1%}, "
            f"train {len(contexts['train_base'])}/{len(contexts['train_target'])}, test_base={len(contexts['test_base'])}"
        )
        base_ids, target_ids = build_concept_id_tensors(groups, device)

        for layer_idx in layers:
            pending = []
            for context_id, ctx in enumerate(contexts["test_base"]):
                global_case_idx += 1
                if global_case_idx % args.case_shard_count != args.case_shard_index:
                    continue
                key = case_key(model_key, concept, layer_idx, context_id)
                if args.resume and key in completed:
                    continue
                pending.append((context_id, ctx))
            if not pending:
                continue

            fixed_methods = ("caa", "actadd", "iti", "rep_surgery", "reft_r1")
            need_baselines = any(m in methods for m in fixed_methods)
            baseline_directions: dict[str, torch.Tensor] = {}
            baseline_meta: dict = {"computed": False}
            if need_baselines:
                requested = [m for m in fixed_methods if m in methods]
                print(f"{model_key}/{concept} layer {layer_idx}: computing fixed baselines {requested}")
                baseline_directions, baseline_meta = compute_layer_baselines(
                    model,
                    contexts["train_base"],
                    contexts["train_target"],
                    layer_idx,
                    device=device,
                    head_dim=head_dim,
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

            for context_id, ctx in tqdm(pending, desc=f"{model_key} {concept} L{layer_idx}", unit="case"):
                input_ids, position = prepare_context_tensor(ctx, device)
                run_stability = args.jvp_preflight == "all" or (
                    args.jvp_preflight == "first" and first_case_needing_stability
                )
                record = process_case(
                    args=args,
                    model=model,
                    model_key=model_key,
                    model_name=args.model_name,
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
                    run_jvp_preflight=run_stability,
                )
                if run_stability:
                    first_case_needing_stability = False
                append_jsonl(jsonl_path, record)
                completed.add(record["case_key"])
                if record.get("status") != "success":
                    print(f"{record['case_key']}: {record.get('status')} {record.get('error', '')}")
                if device.type == "cuda":
                    torch.cuda.empty_cache()

    save_json(tokenization_report, output_dir / "experiment_qwen3_tokenization_report.json")
    records = [r for r in dedupe_records(read_jsonl(jsonl_path)) if r.get("experiment_version") == EXPERIMENT_VERSION]
    final_payload = {
        "experiment_version": EXPERIMENT_VERSION,
        "precision": ("float32_" if args.gsvd_precision == "float32" else "model_dtype_") + "jvp_zspace_gsvd",
        "config": {
            "model_name": args.model_name,
            "model_key": model_key,
            "architecture": arch_meta,
            "concepts": concepts,
            "layers": layers,
            "n_train_per_class": args.n_train_per_class,
            "n_test_contexts": args.n_test_contexts,
            "target_pws": target_pws,
            "methods": methods,
            "fisher_alpha_c": args.fisher_alpha_c,
            "decomposed_c_min": args.decomposed_c_min,
            "G_policy": "randomized_lowrank_z_space_JVP_G0_frozen_q_grad_updated_each_step",
            "calibration_protocol": "Euclidean and Ours use iterative-path calibration; fixed baselines use independent sign-corrected fixed-direction calibration.",
            "pair_filter_top_n": args.pair_filter_top_n,
            "gsvd_rank": args.gsvd_rank,
            "gsvd_oversampling": args.gsvd_oversampling,
            "gsvd_hz_pullbacks": args.gsvd_hz_pullbacks,
            "gsvd_precision": args.gsvd_precision,
            "gsvd_fisher_space": "z",
            "G_matvec": "exact_JVP_plus_VJP; auto mode prefers torch.func.jvp and falls back to double-backward only if needed",
            "jvp_method": args.jvp_method,
            "jvp_preflight": args.jvp_preflight,
            "jvp_repeat_threshold": args.jvp_repeat_threshold,
            "jvp_psd_floor": args.jvp_psd_floor,
            "alignment_active_Hz": args.alignment_active_Hz,
            "alignment_random": args.alignment_random,
            "top_k": args.top_k,
            "fisher_space": "z_topk_jvp_exact",
            "final_logit_softcapping": softcap,
            "per_case_kl_columns": ["kl_offtarget_ours", "kl_offtarget_fisher", "kl_offtarget_euclidean"],
        },
        "cases": records,
    }
    save_json(final_payload, final_json_path)
    summary = build_summary(records, target_pws, concept_metadata=tokenization_report.get("concepts"))
    write_summary(summary, summary_json_path, summary_csv_path)
    print(f"Wrote JSONL: {jsonl_path}")
    print(f"Wrote results: {final_json_path}")
    print(f"Wrote summary: {summary_json_path}")
    print(f"Wrote summary CSV: {summary_csv_path}")


if __name__ == "__main__":
    main()
