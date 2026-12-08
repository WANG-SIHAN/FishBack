#!/usr/bin/env python3
"""Same-state dense references at base and one actually executed pre-update state."""
from __future__ import annotations

import argparse
import contextlib
import copy
import gc
import math
import os
import shlex
import sys
import time
from pathlib import Path
from statistics import median

import torch

import qwen_original as original
from dense import ReferenceFailure, actual_fisher, covariance, jacobian_once, peak_gib, pullback, reference_direction, relative_error, resource_error, sync
from io_utils import (IDS, CASE_FIELDS, COMP_FIELDS, PAIRS, blank_case,
                      load_csv, load_inputs, read_json, save_outputs)
from metrics import FactoredReference, compare, jacobian_action, outside_subspace
from trajectory import calibrate, run_prefix

ROOT = Path(__file__).resolve().parent
VERSION = "qwen_fidelity_v1"
PACKAGE_ROOT = ROOT.parents[2]
DATA_ROOT = PACKAGE_ROOT / "data/supplementary/qwen_fidelity"


@torch.no_grad()
def hook_checks(tail):
    logits, z = tail.forward(tail.h0, grad=False)
    W = tail.model.lm_head.weight
    reconstructed = tail.model.lm_head(z.to(dtype=W.dtype)).float()
    rh, rz = relative_error(logits, tail.logits_full), relative_error(reconstructed, logits)
    norm_type = type(tail.backbone.norm).__name__
    return dict(hook_relative_error=rh, hook_max_abs=float((logits-tail.logits_full).abs().max()),
                native_fp16_head_relative_error=rz, native_fp16_head_max_abs=float((reconstructed-logits).abs().max()),
                norm_type=norm_type, passed=rh is not None and rh <= 1e-3 and rz is not None and rz <= 1e-2
                and "rmsnorm" in norm_type.lower() and bool(torch.isfinite(z).all()))


def interface_check(tail, h_eval, J64, *, G_topk=None, H_actual=None):
    generator = torch.Generator(device=h_eval.device).manual_seed(42)
    v = torch.randn(h_eval.numel(), device=h_eval.device, dtype=torch.float32, generator=generator)
    v = v / v.norm()
    _, jvp, jmeta = original._jvp_z(lambda h: tail.forward(h, grad=True)[1], h_eval, v, method="auto")
    j_rel = relative_error(jvp, J64 @ v.double())
    result = dict(jvp_relative_error=j_rel, jvp_method=jmeta["jvp_method"], review_trigger=.05,
                  evaluated_h_minus_h0_norm=float((h_eval-tail.h0).norm()),
                  passed=j_rel is not None and j_rel <= .05)
    if G_topk is not None:
        gv, gmeta = original.G_matvec_jvp_zspace(tail, h_eval, H_actual, v, jvp_method="auto")
        g_rel = relative_error(gv, G_topk @ v.double())
        result.update(g_matvec_relative_error=g_rel, g_matvec_jvp_method=gmeta["jvp_method"],
                      passed=result["passed"] and g_rel is not None and g_rel <= .05)
    return result


@contextlib.contextmanager
def clock(row, field, device):
    sync(device)
    start = time.perf_counter()
    try:
        yield
    finally:
        sync(device)
        row[field] = (row[field] or 0.) + time.perf_counter() - start


def valid_gradient(q, pw):
    return bool(torch.isfinite(q).all()) and math.isfinite(float(q.norm())) and float(q.norm()) > 1e-10 and math.isfinite(pw)


def compute_comparisons(checkpoint, q, inverses, directions, fallbacks, references, G_current, rows, t):
    for pair, a, b in PAIRS[checkpoint]:
        row = next(r for r in rows if r["pair_id"] == pair)
        row.update(checkpoint_t=t, fallback_tested=fallbacks[a], fallback_reference=fallbacks[b])
        row.update(compare(q, inverses[a], inverses[b], directions[a], directions[b], references[b], G_current,
                           fallback_a=fallbacks[a], fallback_b=fallbacks[b]))


def run_case(model, case, groups, states, comparisons, checks, *, chunk_size=1, block_size=4096, progress=True):
    device = next(model.parameters()).device
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    sync(device)
    start = time.perf_counter()
    base, mid = states
    base.update(status="running", failure_reason="case_in_progress")
    mid.update(status="not_evaluated", failure_reason="base_not_completed")
    stage, active = "hook", base
    try:
        ids = torch.tensor([case["input_ids"]], device=device, dtype=torch.long)
        tail = original.LLMTail(model, ids, base["layer_idx"], case["position"])
        W = model.lm_head.weight.detach()
        checks["hook"] = hook_checks(tail)
        if not checks["hook"]["passed"]:
            base.update(status="interface_review_required", failure_reason="hook_final_norm_or_native_head_mismatch")
            return
        base_ids, target_ids = original.build_concept_id_tensors(groups, device)
        q0, pw0 = original.compute_concept_gradient(tail, tail.h0, base_ids, target_ids)
        base.update(pw=pw0 if math.isfinite(pw0) else None,
                    q_norm=float(q0.norm()) if torch.isfinite(q0.norm()) else None)
        if not valid_gradient(q0, pw0):
            base.update(status="invalid_gradient", failure_reason="q_norm_nonfinite_or_at_most_1e-10")
            return
        stage = "actual"
        H, p0, top_ids, weights = actual_fisher(W, tail.logits_full)
        base["topk_mass_base"] = float(p0[top_ids].sum())
        values, vectors, sketch = original.randomized_G_svd_augmented(tail, tail.h0, H, q0,
            rank=50, oversampling=20, n_hz_pullbacks=20, seed=42, show_progress=False, jvp_method="auto")
        checks["actual"] = sketch
        alpha, alpha_meta = original.adaptive_alpha_from_eigs(values, alpha_c=1.)
        checks["alpha_meta"] = alpha_meta
        base["alpha"] = alpha
        rA0 = original.lowrank_solve(values, vectors, q0, alpha)
        dA0, metaA0 = original.fisher_decomposed_direction_lowrank(values, vectors, q0, alpha_c=1., c_min=.5)
        if metaA0["alpha"] != alpha:
            raise ValueError("Actual helper changed shared alpha")
        stage = "jacobian_base"
        J0, j0meta = jacobian_once(tail, tail.h0, chunk_size=chunk_size, progress=progress)
        base["J0_seconds"], checks["J0"] = j0meta["seconds"], j0meta
        J0 = J0.double()
        stage = "reference_base"
        with clock(base, "dense_reference_seconds", device):
            Htop = covariance(W, weights, indices=top_ids, block_size=block_size)
            GT = pullback(J0, Htop)
            del Htop
            T = FactoredReference(GT, alpha)
            rT0, base["residual_T"] = T.solve(q0)
            dT0, fT0 = reference_direction(q0, rT0)
            H0 = covariance(W, p0, block_size=block_size)
            GB = pullback(J0, H0)
            del H0
            B = FactoredReference(GB, alpha)
            rB0, base["residual_B"] = B.solve(q0)
            dB0, fB0 = reference_direction(q0, rB0)
            compute_comparisons("base", q0, dict(A=rA0,T=rT0,B=rB0), dict(A=dA0,T=dT0,B=dB0),
                                dict(A=metaA0["is_degenerate"],T=fT0,B=fB0), dict(T=T,B=B), B.G, comparisons, 0)
            extra, reasons = outside_subspace(q0, vectors, B.G, alpha)
            base.update(extra, fallback_A=metaA0["is_degenerate"], fallback_T=fT0, fallback_B=fB0)
            checks["base_auxiliary_notes"] = reasons
        if case["context_id"] == 2:
            stage = "interface_base"
            checks["base_interface"] = interface_check(tail, tail.h0, J0, G_topk=T.G, H_actual=H)
            if not checks["base_interface"]["passed"]:
                base.update(status="interface_review_required", failure_reason="base_AD_dense_interface_exceeds_5pct")
                return
        del H, GT, GB, T, p0, weights, top_ids, rA0, rT0, rB0
        base.update(status="success", failure_reason="")
        if progress:
            print(f"  Base references ready; alpha={alpha:.7g}, topk_mass={base['topk_mass_base']:.7g}", flush=True)
            print("  Original lazy calibration (30 steps, target .9), then at most 11 formal updates", flush=True)
        # Do not redo the sketch or refit alpha. B's Cholesky is reused for q_t.
        active, stage = mid, "calibration_prefix"
        mid.update(alpha=alpha, topk_mass_base=base["topk_mass_base"])
        with clock(mid, "calibration_prefix_seconds", device):
            calibration = calibrate(tail, groups, base_ids, target_ids, values, vectors)
            checks["calibration"] = calibration
            mid.update(calibration_success=calibration["success"], selected_step_size=calibration["selected_step_size"],
                       euclidean_step_used=calibration["euclidean_step_used"], grid_rescue_used=calibration["grid_rescue_used"])
            if not calibration["success"]:
                errors = [c.get("error", "") for c in calibration["calibrations"].values()]
                if any(resource_error(str(e)) for e in errors):
                    raise RuntimeError("resource error in calibration: " + str(errors))
                mid.update(status="calibration_failed", failure_reason="original_lazy_calibration_found_no_step")
                return
            selected, prefix = run_prefix(tail, groups, base_ids, target_ids, values, vectors, calibration["selected_step_size"])
            mid.update({k:v for k,v in prefix.items() if k in mid})
            checks["prefix"] = prefix
        if selected is None:
            mid.update(status="no_nonbase_preupdate", failure_reason="prefix_executed_at_most_one_update")
            return
        if progress:
            print(f"  Executed prefix L={prefix['prefix_updates']}; selected h{prefix['checkpoint_t']} before update {prefix['executed_update_index']}; eta={calibration['selected_step_size']:.7g}", flush=True)
        h_t, q_t, dA = selected["h"], selected["q"], selected["d"]
        t = prefix["checkpoint_t"]
        mid.update(pw=selected["pw_before"], q_norm=float(q_t.norm()) if torch.isfinite(q_t.norm()) else None,
                   pw_before=selected["pw_before"], pw_after=selected["pw_after"], fallback_A=selected["direction_meta"]["is_degenerate"])
        for r in comparisons:
            if r["checkpoint"] == "mid":
                r["checkpoint_t"] = t
        if not valid_gradient(q_t, selected["pw_before"]):
            mid.update(status="invalid_gradient", failure_reason="current_q_norm_nonfinite_or_at_most_1e-10")
            return
        if selected["direction_meta"]["alpha"] != alpha:
            raise ValueError("Executed trajectory changed the initial alpha")
        expected = h_t + float(calibration["selected_step_size"]) * dA
        if not torch.equal(expected, selected["h_next"]):
            raise ValueError("Captured direction was not the actual executed update")
        checks["selected_update"] = dict(actual_update_executed=True, update_reconstruction_exact=True,
            evaluated_h_minus_h0_norm=float((h_t-tail.h0).norm()), checkpoint_t=t, executed_update_index=t+1)
        rA = original.lowrank_solve(values, vectors, q_t, alpha)
        stage = "jacobian_mid"
        Jt, jtmeta = jacobian_once(tail, h_t, chunk_size=chunk_size, progress=progress)
        mid["Jt_seconds"], checks["Jt"] = jtmeta["seconds"], jtmeta
        Jt = Jt.double()
        if case["context_id"] == 2:
            stage = "interface_mid"
            checks["mid_interface"] = interface_check(tail, h_t, Jt)
            if not checks["mid_interface"]["passed"]:
                mid.update(status="interface_review_required", failure_reason="current_J_AD_interface_exceeds_5pct")
                return
        stage = "reference_mid"
        with clock(mid, "dense_reference_seconds", device):
            logits_t, z_t = tail.forward(h_t, grad=False)
            checks["current_forward"] = dict(evaluated_at="captured_h_t", z_norm=float(z_t.norm()),
                logits_minus_initial_norm=float((logits_t-tail.logits_full).norm()))
            pt = logits_t.float().softmax(0)
            Ht = covariance(W, pt, block_size=block_size)
            C = FactoredReference(pullback(J0, Ht), alpha)
            D = FactoredReference(pullback(Jt, Ht), alpha)
            del Ht
            rB, mid["residual_B"] = B.solve(q_t)
            rC, mid["residual_C"] = C.solve(q_t)
            rD, mid["residual_D"] = D.solve(q_t)
            refs = dict(B=B,C=C,D=D)
            inverses = dict(A=rA,B=rB,C=rC,D=rD)
            directions, fallbacks = dict(A=dA), dict(A=mid["fallback_A"])
            for label in "BCD":
                directions[label], fallbacks[label] = reference_direction(q_t, inverses[label])
                mid["fallback_"+label] = fallbacks[label]
            compute_comparisons("mid", q_t, inverses, directions, fallbacks, refs, D.G, comparisons, t)
            extra, reasons = outside_subspace(q_t, vectors, D.G, alpha)
            mid.update(extra)
            action, action_notes = jacobian_action(J0, Jt, dA)
            mid.update(action)
            checks["mid_auxiliary_notes"] = reasons + action_notes
        mid.update(status="success", failure_reason="")
    except (RuntimeError, ValueError) as exc:
        status = ("interface_review_required" if stage == "hook" or stage.startswith("interface_") else
                  "reference_failed" if isinstance(exc, ReferenceFailure) or stage.startswith("reference_") else stage + "_failed")
        active.update(status="resource_failed" if resource_error(exc) else status,
                      failure_reason=f"{stage}: {type(exc).__name__}: {exc}")
    finally:
        for state in states:
            if state["status"] == "not_evaluated":
                state.update(status="not_measured", failure_reason="base_failed: " + base["status"])
        for row in comparisons:
            state = base if row["checkpoint"] == "base" else mid
            if row["status"] == "not_evaluated":
                row.update(status="not_measured", failure_reason=state["status"] + ": " + state["failure_reason"], checkpoint_t=state["checkpoint_t"])
            elif state["status"] != "success":
                row.update(status="excluded_state", failure_reason=state["status"] + ": " + state["failure_reason"] + "; " + row["failure_reason"])
        sync(device)
        # Whole-case totals live once, on the base row; stage timing is local.
        base["case_total_seconds"] = time.perf_counter() - start
        base["peak_allocated_gib"] = peak_gib(device)


def build_protocol(args, model, inputs, cases, groups, device):
    import transformers
    p = inputs["algorithm"]
    actual = dict(model_repo="Qwen/Qwen3-8B", concept="verb_third", layer_idx=18, model_dtype="float16", ad_model_dtype="float16",
                  actual_H_and_solve_dtype="float32", explicit_J_storage_dtype="float32", reference_dtype="float64",
                  attention="eager", tf32=False, dropout=False, use_cache=False, parameters_require_grad=False,
                  top_k=1000, rank=50, oversampling=20, n_hz_pullbacks=20, seed=42, power_iterations=0,
                  fisher_alpha_c=1., c_min=.5, actual_inverse="original_FP32_subtraction_form",
                  alpha_policy="actual_retained_pos_gt_1e-10_lmax_pos[len(pos)//2]_floor_1e-12_shared",
                  vjp_chunk_size=p["vjp_chunk_size"], vocab_block_size=p["vocab_block_size"])
    for key, value in actual.items():
        if p.get(key) != value:
            raise ValueError(f"Algorithm/precision mismatch: {key}")
    return dict(version=VERSION, actual=actual, ids=IDS, identities=[{k:c[k] for k in ("context_id","position","seq_len")} for c in cases],
                token_pairs=inputs["token_pairs"], groups=groups, model_snapshot=str(args.model_name),
                contexts_source=str(args.contexts_file), protocol_source=str(args.protocol_file),
                model_type=model.config.model_type, hidden_size=model.config.hidden_size, num_hidden_layers=model.config.num_hidden_layers,
                vocab_size=model.lm_head.weight.shape[0], device=str(device), gpu=torch.cuda.get_device_name(device),
                torch_version=torch.__version__, cuda_version=torch.version.cuda, transformers_version=transformers.__version__,
                python_version=sys.version.split()[0], calibration=dict(policy="legacy_then_bounded_fallback", schedule="lazy_fisher_then_euclidean_step_only",
                target_pw=.9, n_steps=30, lo=.1, hi=50., n_binary=15, bounded_candidates=[.3,1.,3.,10.,30.]),
                prefix=dict(max_updates=11, original_limit=30, stop_prob=.95, checkpoint_rule="t=min(10,L-1) if L>=2 else no_nonbase_preupdate"),
                metric_formula_version="freeze20_metrics_v1", reference_residual_threshold=1e-6, interface_trigger=.05,
                planning_seconds=7200)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-name", default=os.environ.get("QWEN3_MODEL_DIR", "Qwen/Qwen3-8B"))
    parser.add_argument("--contexts-file", type=Path, default=DATA_ROOT / "contexts.json")
    parser.add_argument("--protocol-file", type=Path, default=DATA_ROOT / "protocol.json")
    parser.add_argument("--output-dir", type=Path, default=PACKAGE_ROOT / "runs/qwen_fidelity")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--quiet-progress", action="store_true")
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("Formal execution requires a CUDA GPU")
    torch.cuda.set_device(device)
    torch.set_num_threads(4)
    torch.set_default_dtype(torch.float32)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(42)
    cases, inputs, groups = load_inputs(args.contexts_file, args.protocol_file)
    destination, source = args.output_dir.resolve(), args.contexts_file.resolve().parent
    if destination == source or source in destination.parents or destination in source.parents:
        raise ValueError("Use an output directory separate from the input data")
    config_path = destination / "run_config.json"
    if destination.exists() and any(destination.iterdir()) and not args.resume:
        raise FileExistsError("Use a new directory or --resume")
    previous = read_json(config_path) if config_path.exists() else None
    if previous and previous.get("status", "").startswith("stopped_") and previous.get("status") != "stopped_budget":
        raise RuntimeError("Run was stopped for review: " + previous.get("stop_reason", "unknown cause") + "; inspect before starting a new run")
    rows, comparisons = [], []
    for case in cases:
        a,b = blank_case(case)
        rows.extend(a)
        comparisons.extend(b)
    if previous:
        if previous.get("version") != VERSION or previous.get("ids") != IDS:
            raise ValueError("Resume protocol/cohort differs")
        stored = load_csv(destination / "case_results.csv", CASE_FIELDS)
        stored_comps = load_csv(destination / "comparison_results.csv", COMP_FIELDS)
        if [(r["context_id"],r["checkpoint"],r["position"],r["seq_len"]) for r in stored] != [(r["context_id"],r["checkpoint"],r["position"],r["seq_len"]) for r in rows] or [(r["context_id"],r["pair_id"]) for r in stored_comps] != [(r["context_id"],r["pair_id"]) for r in comparisons]:
            raise ValueError("Resume rows are missing or renumbered")
        done = set(previous["completed_ids"])
        if not done.issubset(IDS):
            raise ValueError("Invalid completed cohort")
        rows = [s if r["context_id"] in done else r for s,r in zip(stored,rows)]
        comparisons = [s if r["context_id"] in done else r for s,r in zip(stored_comps,comparisons)]
    config = copy.deepcopy(previous) if previous else dict(version=VERSION, ids=IDS, completed_ids=[], case_checks={},
        elapsed_seconds=0., peak_allocated_gib=0., commands=[], protocol=None)
    pending = [c for c in cases if c["context_id"] not in config["completed_ids"]]
    if not pending:
        print("All twenty cases have been attempted. Nothing is recomputed.")
        return 0
    config["commands"].append(shlex.join([sys.executable]+sys.argv))
    prior = config["elapsed_seconds"]
    start = time.perf_counter()
    config["status"] = "loading"
    try:
        from transformers import AutoModelForCausalLM
        model = AutoModelForCausalLM.from_pretrained(args.model_name, local_files_only=True, torch_dtype=torch.float16,
                                                    attn_implementation="eager", low_cpu_mem_usage=True)
        model.to(device).eval().requires_grad_(False)
        model.config._attn_implementation, model.config.use_cache = "eager", False
        if (model.config.model_type,model.config.hidden_size,model.config.num_hidden_layers) != ("qwen3",4096,36):
            raise ValueError("Expected native Qwen3-8B (4096 hidden, 36 layers)")
        if getattr(model,"is_quantized",False) or any(p.dtype != torch.float16 or p.device != device or p.requires_grad for p in model.parameters()):
            raise ValueError("All weights must be frozen, unquantized FP16 on the one selected GPU")
        vocab = model.lm_head.weight.shape[0]
        if model.lm_head.weight.shape[1] != 4096 or model.config.vocab_size != vocab or any(max(c["input_ids"]) >= vocab for c in cases) or any(min(p)<0 or max(p)>=vocab for p in inputs["token_pairs"]):
            raise ValueError("Vocabulary/config/input/concept mismatch")
        protocol = build_protocol(args, model, inputs, cases, groups, device)
        if config["protocol"] is not None and config["protocol"] != protocol:
            raise ValueError("Resume model/environment/protocol differs")
        config.pop("stop_reason", None)
        config.update(protocol=protocol, status="running")
        save_outputs(destination, rows, comparisons, config)
        ref_streak = config.get("reference_failure_streak", 0)
        interface_streak = config.get("interface_failure_streak", 0)
        for case in pending:
            identifier = case["context_id"]
            selected_rows = [r for r in rows if r["context_id"] == identifier]
            selected_comps = [r for r in comparisons if r["context_id"] == identifier]
            checks = config["case_checks"][str(identifier)] = {}
            print(f"\nID{identifier}: L18, position={case['position']}, full tokens={case['seq_len']}", flush=True)
            run_case(model, case, groups, selected_rows, selected_comps, checks,
                     chunk_size=inputs["algorithm"]["vjp_chunk_size"], block_size=inputs["algorithm"]["vocab_block_size"],
                     progress=not args.quiet_progress)
            config["completed_ids"].append(identifier)
            config["elapsed_seconds"] = prior + time.perf_counter() - start
            config["peak_allocated_gib"] = max(config["peak_allocated_gib"], selected_rows[0]["peak_allocated_gib"] or 0.)
            statuses = {r["status"] for r in selected_rows}
            ref_streak = ref_streak+1 if "reference_failed" in statuses else 0
            interface_streak = interface_streak+1 if "interface_review_required" in statuses else 0
            config.update(reference_failure_streak=ref_streak, interface_failure_streak=interface_streak)
            if "resource_failed" in statuses:
                config.update(status="stopped_resource", stop_reason="Resource failure; inspect the retained case and log")
            elif "interface_review_required" in statuses and (identifier == 2 or interface_streak >= 2):
                config.update(status="stopped_interface", stop_reason="Required first-case or repeated interface check failed")
            elif ref_streak >= 2:
                config.update(status="stopped_reference", stop_reason="Two consecutive reference failures")
            measured = [r["case_total_seconds"] for r in rows if r["checkpoint"] == "base" and r["status"] == "success"
                        and next(m for m in rows if m["context_id"]==r["context_id"] and m["checkpoint"]=="mid")["Jt_seconds"] is not None]
            remaining = len(IDS)-len(config["completed_ids"])
            estimated = (median(measured) * remaining * 1.2) if measured else None
            config["budget_estimate"] = dict(remaining_cases=remaining, remaining_seconds=estimated, safety_factor=1.2, planning_budget_seconds=7200, enforced=False)
            if remaining and estimated is not None and config["elapsed_seconds"]+estimated > 7200 and config["status"] == "running":
                print("WARNING: projected runtime exceeds the planning estimate; continuing without a time limit.", flush=True)
            print(f"  base={selected_rows[0]['status']}, mid={selected_rows[1]['status']}, t={selected_rows[1]['checkpoint_t']}, total={selected_rows[0]['case_total_seconds']:.1f}s", flush=True)
            for row in selected_rows:
                if row["failure_reason"]:
                    print(f"  {row['checkpoint']}: {row['failure_reason']}", flush=True)
            save_outputs(destination, rows, comparisons, config)
            gc.collect()
            if config["status"].startswith("stopped_"):
                print(config["stop_reason"], flush=True)
                return 1
        config["status"] = "complete"
        return 0
    except (KeyboardInterrupt, Exception) as exc:
        config.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "stopped_error",
                      stop_reason=f"{type(exc).__name__}: {exc}")
        print(config["stop_reason"], flush=True)
        return 1
    finally:
        config["elapsed_seconds"] = prior + time.perf_counter() - start
        save_outputs(destination, rows, comparisons, config)
        print(f"Status={config['status']}; offline wall={config['elapsed_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
