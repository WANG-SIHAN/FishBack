from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from scipy.stats import spearmanr


CONFIG_ORDER = ["tiny", "small", "medium"]
METRIC_FIELDS = ["kl_ratio", "kl_saving", "step_amplification", "efficiency_ratio"]


def finite(value: object) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(float(value))


def load_records(results_dir: Path) -> Dict[str, List[dict]]:
    records_by_config: Dict[str, List[dict]] = {}
    for path in sorted(results_dir.glob("experiment_0_results_*.json")):
        config = path.stem.replace("experiment_0_results_", "")
        with path.open("r", encoding="utf-8") as handle:
            records_by_config[config] = json.load(handle)
    if not records_by_config:
        raise FileNotFoundError(f"No experiment_0_results_*.json files found in {results_dir}")
    return records_by_config


def first_positive_sweep_stats(sweep: Sequence[dict]) -> Optional[Tuple[float, float]]:
    for row in sweep:
        epsilon = row.get("epsilon")
        quad_kl = row.get("quad_kl")
        concept_linear = row.get("concept_linear")
        if not (finite(epsilon) and finite(quad_kl) and finite(concept_linear)):
            continue
        epsilon = float(epsilon)
        quad_kl = float(quad_kl)
        concept_linear = float(concept_linear)
        if epsilon <= 0 or quad_kl <= 0:
            continue
        q_dot_delta = concept_linear / epsilon
        fisher_cost = 2.0 * quad_kl / (epsilon * epsilon)
        if finite(q_dot_delta) and finite(fisher_cost) and fisher_cost > 0:
            return q_dot_delta, fisher_cost
    return None


def direction_efficiency(record: dict, sweep_name: str) -> Optional[float]:
    q_norm = record.get("q_norm")
    if not finite(q_norm) or float(q_norm) <= 0:
        return None
    stats = first_positive_sweep_stats(record.get(sweep_name, []))
    if stats is None:
        return None
    q_dot_delta, fisher_cost = stats
    efficiency = (q_dot_delta * q_dot_delta) / ((float(q_norm) ** 2) * fisher_cost)
    if finite(efficiency) and efficiency > 0:
        return efficiency
    return None


def extract_metric_rows(records_by_config: Dict[str, List[dict]], *, min_kl: float = 1e-12) -> List[dict]:
    rows: List[dict] = []
    for config, records in records_by_config.items():
        for record in records:
            if record.get("skipped"):
                continue
            condition_number = record.get("condition_number")
            if not finite(condition_number) or float(condition_number) <= 0:
                continue
            eff_nat = direction_efficiency(record, "sweep_natural")
            eff_euc = direction_efficiency(record, "sweep_euclidean")
            eff_ratio = None
            if eff_nat is not None and eff_euc is not None and eff_euc > 0:
                eff_ratio = eff_nat / eff_euc

            for ec in record.get("equal_concept", []):
                if not (ec.get("nat_reached") and ec.get("euc_reached")):
                    continue
                kl_nat = ec.get("kl_nat")
                kl_euc = ec.get("kl_euc")
                eps_nat = ec.get("eps_nat")
                eps_euc = ec.get("eps_euc")
                rho = ec.get("rho_target")
                if not all(finite(v) for v in [kl_nat, kl_euc, eps_nat, eps_euc, rho]):
                    continue
                kl_nat = float(kl_nat)
                kl_euc = float(kl_euc)
                eps_nat = float(eps_nat)
                eps_euc = float(eps_euc)
                rho = float(rho)
                if kl_nat < min_kl and kl_euc < min_kl:
                    continue
                if kl_nat <= 0 or kl_euc <= 0 or eps_nat <= 0 or eps_euc <= 0:
                    continue

                kl_ratio = kl_euc / kl_nat
                kl_saving = 1.0 - (kl_nat / kl_euc)
                step_amplification = eps_euc / eps_nat
                if not all(finite(v) for v in [kl_ratio, kl_saving, step_amplification]):
                    continue
                rows.append(
                    {
                        "config": config,
                        "context_id": record.get("context_id"),
                        "base_point_id": record.get("base_point_id"),
                        "probe_id": record.get("probe_id"),
                        "rho_target": rho,
                        "condition_number": float(condition_number),
                        "log10_condition_number": math.log10(float(condition_number)),
                        "kl_nat": kl_nat,
                        "kl_euc": kl_euc,
                        "eps_nat": eps_nat,
                        "eps_euc": eps_euc,
                        "kl_ratio": kl_ratio,
                        "log10_kl_ratio": math.log10(kl_ratio),
                        "kl_saving": kl_saving,
                        "step_amplification": step_amplification,
                        "efficiency_nat": eff_nat,
                        "efficiency_euc": eff_euc,
                        "efficiency_ratio": eff_ratio,
                        "q_norm": record.get("q_norm"),
                    }
                )
    return rows


def summarize_values(values: Iterable[object]) -> Dict[str, Optional[float]]:
    arr = np.asarray([float(v) for v in values if finite(v)], dtype=float)
    if arr.size == 0:
        return {"n": 0, "median": None, "mean": None, "q25": None, "q75": None, "pct_gt_1": None}
    return {
        "n": int(arr.size),
        "median": float(np.median(arr)),
        "mean": float(np.mean(arr)),
        "q25": float(np.percentile(arr, 25)),
        "q75": float(np.percentile(arr, 75)),
        "pct_gt_1": float(100.0 * np.mean(arr > 1.0)),
    }


def metric_summary(rows: Sequence[dict]) -> Dict[str, Dict[str, Optional[float]]]:
    return {field: summarize_values(row.get(field) for row in rows) for field in METRIC_FIELDS}


def group_rows(rows: Sequence[dict], *keys: str) -> Dict[str, List[dict]]:
    groups: Dict[str, List[dict]] = defaultdict(list)
    for row in rows:
        label = "|".join(str(row[key]) for key in keys)
        groups[label].append(row)
    return dict(groups)


def safe_spearman(rows: Sequence[dict]) -> Dict[str, Optional[float]]:
    xs = [float(row["condition_number"]) for row in rows if finite(row.get("condition_number")) and finite(row.get("kl_ratio"))]
    ys = [float(row["kl_ratio"]) for row in rows if finite(row.get("condition_number")) and finite(row.get("kl_ratio"))]
    if len(xs) < 3 or len(set(xs)) < 2 or len(set(ys)) < 2:
        return {"n": len(xs), "spearman_r": None, "p_value": None}
    result = spearmanr(xs, ys)
    r = float(result.statistic) if finite(result.statistic) else None
    p = float(result.pvalue) if finite(result.pvalue) else None
    return {"n": len(xs), "spearman_r": r, "p_value": p}


def build_summary(rows: Sequence[dict]) -> Dict[str, object]:
    by_config = {config: metric_summary(group) for config, group in group_rows(rows, "config").items()}
    by_rho = {rho: metric_summary(group) for rho, group in group_rows(rows, "rho_target").items()}
    by_config_rho = {
        label: metric_summary(group) for label, group in group_rows(rows, "config", "rho_target").items()
    }

    correlations = {
        "all": safe_spearman(rows),
        "by_config": {config: safe_spearman(group) for config, group in group_rows(rows, "config").items()},
        "by_rho": {rho: safe_spearman(group) for rho, group in group_rows(rows, "rho_target").items()},
        "by_config_rho": {
            label: safe_spearman(group) for label, group in group_rows(rows, "config", "rho_target").items()
        },
    }
    return {
        "n_metric_rows": len(rows),
        "all": metric_summary(rows),
        "by_config": by_config,
        "by_rho": by_rho,
        "by_config_rho": by_config_rho,
        "correlations": correlations,
    }


def write_metrics_json(rows: Sequence[dict], path: Path) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(list(rows), handle, indent=2)


def write_summary_json(summary: Dict[str, object], path: Path) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)


def summary_for(summary: Dict[str, object], config: str, rho: float) -> Dict[str, Dict[str, Optional[float]]]:
    return summary["by_config_rho"].get(f"{config}|{rho}", {})


def write_table_csv(rows: Sequence[dict], summary: Dict[str, object], path: Path) -> None:
    rhos = sorted({float(row["rho_target"]) for row in rows})
    table_rows = []
    configs = ["all"] + [config for config in CONFIG_ORDER if any(row["config"] == config for row in rows)]
    for config in configs:
        for rho in rhos:
            group = [
                row
                for row in rows
                if float(row["rho_target"]) == rho and (config == "all" or row["config"] == config)
            ]
            if not group:
                continue
            stats = metric_summary(group)
            corr = safe_spearman(group)
            table_rows.append(
                {
                    "config": config,
                    "rho_target": rho,
                    "n": stats["kl_ratio"]["n"],
                    "kl_ratio_median": stats["kl_ratio"]["median"],
                    "kl_ratio_q25": stats["kl_ratio"]["q25"],
                    "kl_ratio_q75": stats["kl_ratio"]["q75"],
                    "kl_saving_median": stats["kl_saving"]["median"],
                    "step_amplification_median": stats["step_amplification"]["median"],
                    "efficiency_ratio_median": stats["efficiency_ratio"]["median"],
                    "spearman_r": corr["spearman_r"],
                    "spearman_p": corr["p_value"],
                }
            )
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(table_rows[0].keys()))
        writer.writeheader()
        writer.writerows(table_rows)


def format_p_value(p_value: Optional[float]) -> str:
    if p_value is None:
        return "n/a"
    if p_value < 1e-3:
        return f"{p_value:.1e}"
    return f"{p_value:.3f}"


def write_paper_sentence(rows: Sequence[dict], summary: Dict[str, object], path: Path) -> None:
    main_rows = [row for row in rows if row["config"] in {"small", "medium"}]
    main_stats = metric_summary(main_rows)
    corr = safe_spearman(main_rows)

    small_rhos = sorted({row["rho_target"] for row in rows if row["config"] == "small"})
    medium_rhos = sorted({row["rho_target"] for row in rows if row["config"] == "medium"})
    lines = []
    lines.append(
        "Across the successful small and medium toy configurations, at equal concept change, "
        f"Euclidean steering incurred a median {main_stats['kl_ratio']['median']:.2f}x larger output KL "
        f"than natural steering, corresponding to a median KL saving of "
        f"{100.0 * main_stats['kl_saving']['median']:.1f}%."
    )
    if small_rhos:
        first, last = small_rhos[0], small_rhos[-1]
        first_stats = metric_summary([row for row in rows if row["config"] == "small" and row["rho_target"] == first])
        last_stats = metric_summary([row for row in rows if row["config"] == "small" and row["rho_target"] == last])
        lines.append(
            f"For small (d=8, |V|=50), the median KL ratio was "
            f"{first_stats['kl_ratio']['median']:.2f} at rho={first:g} and "
            f"{last_stats['kl_ratio']['median']:.2f} at rho={last:g}."
        )
    if medium_rhos:
        first, last = medium_rhos[0], medium_rhos[-1]
        first_stats = metric_summary([row for row in rows if row["config"] == "medium" and row["rho_target"] == first])
        last_stats = metric_summary([row for row in rows if row["config"] == "medium" and row["rho_target"] == last])
        lines.append(
            f"For medium (d=16, |V|=100), the median KL ratio was "
            f"{first_stats['kl_ratio']['median']:.2f} at rho={first:g} and "
            f"{last_stats['kl_ratio']['median']:.2f} at rho={last:g}."
        )
    lines.append(
        f"Pooling small and medium, the Spearman correlation between kappa(G) and KL ratio was "
        f"r={corr['spearman_r']:.3f} with p={format_p_value(corr['p_value'])}."
    )
    lines.append(
        "The tiny configuration is retained in the supplementary plots and tables, but it should be treated as a "
        "low-dimensional pathological stress test rather than the main quantitative headline."
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def values_for(rows: Sequence[dict], field: str, *, config: Optional[str] = None, rho: Optional[float] = None) -> List[float]:
    values = []
    for row in rows:
        if config is not None and row["config"] != config:
            continue
        if rho is not None and float(row["rho_target"]) != float(rho):
            continue
        value = row.get(field)
        if finite(value):
            values.append(float(value))
    return values


def plot_kl_ratio_distribution(rows: Sequence[dict], output_dir: Path) -> None:
    sns.set_theme(style="whitegrid")
    rhos = sorted({float(row["rho_target"]) for row in rows})
    configs = [config for config in CONFIG_ORDER if any(row["config"] == config for row in rows)]
    colors = sns.color_palette("Set2", n_colors=len(configs))
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    width = 0.22
    positions = []
    labels = []
    box_data = []
    box_colors = []
    for rho_idx, rho in enumerate(rhos):
        center = rho_idx + 1
        for cfg_idx, config in enumerate(configs):
            vals = values_for(rows, "kl_ratio", config=config, rho=rho)
            if not vals:
                continue
            pos = center + (cfg_idx - (len(configs) - 1) / 2.0) * width
            positions.append(pos)
            labels.append(config)
            box_data.append(vals)
            box_colors.append(colors[cfg_idx])
    bp = ax.boxplot(box_data, positions=positions, widths=width * 0.8, patch_artist=True, showfliers=False)
    for patch, color in zip(bp["boxes"], box_colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)
    ax.axhline(1.0, color="black", linestyle="--", linewidth=1.1)
    ax.set_yscale("log")
    ax.set_xticks(range(1, len(rhos) + 1))
    ax.set_xticklabels([f"{rho:g}" for rho in rhos])
    ax.set_xlabel("Target concept change rho")
    ax.set_ylabel("KL Ratio: KL_euc / KL_nat")
    handles = [plt.Line2D([0], [0], color=colors[i], lw=8, label=configs[i]) for i in range(len(configs))]
    ax.legend(handles=handles, frameon=False)
    fig.tight_layout()
    fig.savefig(output_dir / "figA_kl_ratio_distribution.pdf")
    plt.close(fig)


def plot_kl_saving(rows: Sequence[dict], output_dir: Path) -> None:
    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(8.0, 5.0))
    colors = dict(zip(CONFIG_ORDER, sns.color_palette("Set2", n_colors=len(CONFIG_ORDER))))
    for config in CONFIG_ORDER:
        rhos = sorted({float(row["rho_target"]) for row in rows if row["config"] == config})
        if not rhos:
            continue
        medians, q25s, q75s = [], [], []
        for rho in rhos:
            stats = summarize_values(values_for(rows, "kl_saving", config=config, rho=rho))
            medians.append(stats["median"])
            q25s.append(stats["q25"])
            q75s.append(stats["q75"])
        ax.plot(rhos, medians, marker="o", linewidth=2.2, color=colors[config], label=config)
        ax.fill_between(rhos, q25s, q75s, color=colors[config], alpha=0.18)
    ax.set_xscale("log")
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel("Target concept change rho")
    ax.set_ylabel("KL Saving: 1 - KL_nat / KL_euc")
    ax.yaxis.set_major_formatter(lambda x, _: f"{100*x:.0f}%")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output_dir / "figB_kl_saving_vs_rho.pdf")
    plt.close(fig)


def plot_condition_vs_ratio(rows: Sequence[dict], output_dir: Path) -> None:
    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(8.0, 5.3))
    colors = dict(zip(CONFIG_ORDER, sns.color_palette("Set2", n_colors=len(CONFIG_ORDER))))
    text_lines = []
    for config in CONFIG_ORDER:
        cfg_rows = [row for row in rows if row["config"] == config]
        if not cfg_rows:
            continue
        xs = [row["log10_condition_number"] for row in cfg_rows]
        ys = [row["log10_kl_ratio"] for row in cfg_rows]
        ax.scatter(xs, ys, s=12, alpha=0.22, color=colors[config], label=config, linewidths=0)
        corr = safe_spearman(cfg_rows)
        if corr["spearman_r"] is not None:
            text_lines.append(f"{config}: r={corr['spearman_r']:.2f}, p={format_p_value(corr['p_value'])}")
    pooled = safe_spearman(rows)
    if pooled["spearman_r"] is not None:
        text_lines.insert(0, f"pooled: r={pooled['spearman_r']:.2f}, p={format_p_value(pooled['p_value'])}")
    ax.axhline(0.0, color="black", linestyle="--", linewidth=1.0)
    ax.set_xlabel("log10 condition number log10(kappa(G))")
    ax.set_ylabel("log10 KL Ratio")
    ax.legend(frameon=False, loc="lower right")
    ax.text(
        0.02,
        0.98,
        "\n".join(text_lines),
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=9,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "alpha": 0.8, "edgecolor": "#cccccc"},
    )
    fig.tight_layout()
    fig.savefig(output_dir / "figC_condition_vs_kl_ratio.pdf")
    plt.close(fig)


def print_console_summary(rows: Sequence[dict]) -> None:
    rhos = sorted({float(row["rho_target"]) for row in rows})
    configs = [config for config in CONFIG_ORDER if any(row["config"] == config for row in rows)]
    print(f"{'config':>8} | {'rho':>6} | {'n':>4} | {'KL ratio med':>12} | {'KL saving med':>13} | {'Step amp med':>12}")
    print("-" * 72)
    for config in configs:
        for rho in rhos:
            group = [row for row in rows if row["config"] == config and float(row["rho_target"]) == rho]
            if not group:
                continue
            stats = metric_summary(group)
            print(
                f"{config:>8} | {rho:>6.2f} | {stats['kl_ratio']['n']:>4} | "
                f"{stats['kl_ratio']['median']:>12.2f} | "
                f"{100.0 * stats['kl_saving']['median']:>12.1f}% | "
                f"{stats['step_amplification']['median']:>11.2f}x"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Quantify natural steering advantage over Euclidean steering.")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--min-kl", type=float, default=1e-12)
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    output_dir = Path(args.output_dir) if args.output_dir else results_dir / "advantage"
    output_dir.mkdir(parents=True, exist_ok=True)

    records_by_config = load_records(results_dir)
    rows = extract_metric_rows(records_by_config, min_kl=args.min_kl)
    if not rows:
        raise RuntimeError("No valid equal-concept rows were found.")

    summary = build_summary(rows)
    write_metrics_json(rows, output_dir / "advantage_metrics.json")
    write_summary_json(summary, output_dir / "advantage_summary.json")
    write_table_csv(rows, summary, output_dir / "advantage_table.csv")
    write_paper_sentence(rows, summary, output_dir / "paper_sentence.txt")
    plot_kl_ratio_distribution(rows, output_dir)
    plot_kl_saving(rows, output_dir)
    plot_condition_vs_ratio(rows, output_dir)
    print_console_summary(rows)
    print(f"\nAdvantage analysis written to {output_dir}")


if __name__ == "__main__":
    main()

