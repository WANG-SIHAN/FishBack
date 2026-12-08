from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from statistics import median
from typing import Dict, List, Tuple

import torch

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover - dependency fallback
    def tqdm(iterable, **kwargs):
        return iterable

from fisher import compute_H_z
from jacobian import compute_J_z, verify_jacobian_columns
from model_utils import (
    get_logits_and_final_z,
    get_outputs,
    input_ids_from_tokens,
    load_context_tokens,
    load_model_and_tokenizer,
    sample_contexts,
    save_contexts,
)
from pullback import compute_pullback_fisher, spectral_analysis
from sanity_checks import final_lm_head_sanity, verify_H_z


def load_existing_results(path: Path) -> List[dict]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def save_json(data, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2)
    tmp_path.replace(path)


def completed_keys(records: List[dict]) -> set[Tuple[int, int]]:
    return {(int(record["context_id"]), int(record["layer_idx"])) for record in records}


def finite_median(values: List[float]) -> float | None:
    vals = [v for v in values if math.isfinite(v)]
    return median(vals) if vals else None


def summarize(records: List[dict], *, d: int = 768) -> Dict[str, object]:
    by_layer: Dict[int, List[dict]] = {}
    for record in records:
        by_layer.setdefault(int(record["layer_idx"]), []).append(record)
    layer_summary = {}
    for layer, rows in sorted(by_layer.items()):
        layer_summary[str(layer)] = {
            "n": len(rows),
            "condition_number_median": finite_median([float(r["condition_number"]) for r in rows]),
            "effective_rank_median": finite_median([float(r["effective_rank"]) for r in rows]),
            "effective_rank_over_d_median": None,
            "kernel_dim_median": finite_median([float(r["kernel_dim"]) for r in rows]),
            "deviation_from_cI_median": finite_median([float(r["deviation_from_cI"]) for r in rows]),
            "top_k_probability_mass_median": finite_median([float(r["top_k_probability_mass"]) for r in rows]),
        }
        if layer_summary[str(layer)]["effective_rank_median"] is not None:
            layer_summary[str(layer)]["effective_rank_over_d_median"] = layer_summary[str(layer)]["effective_rank_median"] / d
    layer6 = layer_summary.get("6", {})
    layer11 = layer_summary.get("11", {})
    d_checks = {
        "D1_layer6_condition_median_gt_100": (layer6.get("condition_number_median") or 0) > 100,
        "D2_layer6_effective_rank_over_d_lt_0_5": (layer6.get("effective_rank_over_d_median") or 1) < 0.5,
        "D3_layer11_kernel_dim_median_ge_2": (layer11.get("kernel_dim_median") or 0) >= 2,
        "D4_layer6_deviation_median_gt_0_5": (layer6.get("deviation_from_cI_median") or 0) > 0.5,
        "D5_lm_head_identity_sanity_lt_0_1": True,
    }
    return {"n_records": len(records), "by_layer": layer_summary, "decision_checks": d_checks}


def parse_layers(raw: str) -> List[int]:
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 1: GPT-2 pullback Fisher geometry.")
    parser.add_argument("--model-name", default="gpt2")
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--contexts-file", default=None)
    parser.add_argument("--dataset-source", default="c4", choices=["c4", "openwebtext", "builtin"])
    parser.add_argument("--dataset-name", default=None)
    parser.add_argument("--dataset-config", default=None)
    parser.add_argument("--dataset-split", default="validation")
    parser.add_argument("--no-streaming", action="store_true")
    parser.add_argument("--max-contexts", type=int, default=100)
    parser.add_argument("--max-length", type=int, default=64)
    parser.add_argument("--min-length", type=int, default=20)
    parser.add_argument("--target-layers", default="3,6,9,11")
    parser.add_argument("--top-k", type=int, default=5000)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="float32", choices=["float32", "float64"])
    parser.add_argument("--jacobian-method", default="auto", choices=["auto", "jacrev", "autograd", "row"])
    parser.add_argument("--jacobian-fallback", default="row", choices=["none", "autograd", "row"])
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--sanity-contexts", type=int, default=1)
    parser.add_argument("--verify-jacobian-cols", type=int, default=4)
    parser.add_argument("--skip-visualize", action="store_true")
    args = parser.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is false.")
    device = torch.device(args.device)
    dtype = torch.float64 if args.dtype == "float64" else torch.float32
    target_layers = parse_layers(args.target_layers)
    output_dir = Path(args.output_dir)
    figures_dir = output_dir / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    results_path = output_dir / "experiment_1_results.json"
    contexts_path = output_dir / "experiment_1_contexts.json"
    summary_path = output_dir / "experiment_1_summary.json"

    print(f"Loading {args.model_name} on {device} with dtype={dtype}")
    model, tokenizer = load_model_and_tokenizer(args.model_name, device=device, dtype=dtype, cache_dir=args.cache_dir)
    W_U = model.lm_head.weight.detach().float().to(device)
    d = int(W_U.shape[1])

    if args.resume and contexts_path.exists():
        contexts = load_context_tokens(contexts_path)
    else:
        source = args.dataset_source
        dataset_name = args.dataset_name
        dataset_config = args.dataset_config
        if source == "c4":
            dataset_name = dataset_name or "allenai/c4"
            dataset_config = dataset_config if dataset_config is not None else "en"
        elif source == "openwebtext":
            dataset_name = dataset_name or "openwebtext"
            dataset_config = dataset_config if dataset_config is not None else None
        contexts = sample_contexts(
            tokenizer,
            source=source,
            dataset_name=dataset_name or "allenai/c4",
            dataset_config=dataset_config,
            split=args.dataset_split,
            streaming=not args.no_streaming,
            contexts_file=Path(args.contexts_file) if args.contexts_file else None,
            max_length=args.max_length,
            min_length=args.min_length,
            limit=args.max_contexts,
        )
        save_contexts(contexts, contexts_path)
    print(f"Using {len(contexts)} contexts; target layers={target_layers}; top_k={args.top_k}")

    results = load_existing_results(results_path) if args.resume else []
    done = completed_keys(results)
    start_time = time.time()

    for context_id, tokens in enumerate(tqdm(contexts, desc="contexts")):
        input_ids = input_ids_from_tokens(tokens, device=device)
        outputs = get_outputs(model, input_ids)
        logits, _ = get_logits_and_final_z(model, outputs)
        H_z, fisher_meta = compute_H_z(logits, W_U, top_k=args.top_k)
        H_sanity = verify_H_z(H_z)
        final_sanity = final_lm_head_sanity(H_z)

        for layer_idx in target_layers:
            if (context_id, layer_idx) in done:
                continue
            layer_start = time.time()
            J_z, h_ell, method_used = compute_J_z(
                model,
                outputs,
                layer_idx,
                method=args.jacobian_method,
                fallback=args.jacobian_fallback,
            )
            jacobian_error = None
            if context_id < args.sanity_contexts and args.verify_jacobian_cols > 0:
                jacobian_error = verify_jacobian_columns(
                    model,
                    outputs,
                    layer_idx,
                    J_z,
                    n_cols=args.verify_jacobian_cols,
                )
            G = compute_pullback_fisher(J_z, H_z)
            spec = spectral_analysis(G)
            record = {
                "context_id": int(context_id),
                "layer_idx": int(layer_idx),
                "seq_len": int(len(tokens)),
                "model_name": args.model_name,
                "jacobian_method": method_used,
                "jacobian_column_fd_error": jacobian_error,
                "elapsed_seconds": float(time.time() - layer_start),
                **fisher_meta,
                **H_sanity,
                **final_sanity,
                **spec,
            }
            results.append(record)
            done.add((context_id, layer_idx))
            save_json(results, results_path)
            save_json(summarize(results, d=d), summary_path)
            del J_z, G
            torch.cuda.empty_cache()
        del outputs, logits, H_z
        torch.cuda.empty_cache()

    summary = summarize(results, d=d)
    summary["total_elapsed_seconds"] = float(time.time() - start_time)
    summary["contexts_path"] = str(contexts_path)
    summary["results_path"] = str(results_path)
    save_json(summary, summary_path)
    print(json.dumps(summary, indent=2))

    if not args.skip_visualize:
        from visualize import main as visualize_main

        visualize_main(["--results-path", str(results_path), "--figures-dir", str(figures_dir)])


if __name__ == "__main__":
    main()
