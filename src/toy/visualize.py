from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns


CONFIG_ORDER = ["tiny", "small", "medium"]


def load_records(results_dir: Path) -> Dict[str, List[dict]]:
    records: Dict[str, List[dict]] = {}
    for path in results_dir.glob("experiment_0_results_*.json"):
        config = path.stem.replace("experiment_0_results_", "")
        with path.open("r", encoding="utf-8") as handle:
            records[config] = json.load(handle)
    return records


def finite_rows(records: Iterable[dict]) -> List[dict]:
    return [record for record in records if not record.get("skipped")]


def mean_std(values: List[float]):
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return np.nan, np.nan
    return float(np.mean(arr)), float(np.std(arr))


def fig_direction_cosine(records_by_config: Dict[str, List[dict]], figures_dir: Path) -> None:
    rows = []
    for records in records_by_config.values():
        for record in finite_rows(records):
            for opt in record.get("direction_opt_by_rho", []):
                if opt.get("success"):
                    rows.append(("Natural (Ours)", opt["rho"], opt["cos_nat_opt"]))
                    rows.append(("Euclidean (CAA)", opt["rho"], opt["cos_euc_opt"]))
    if not rows:
        return
    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(7.0, 4.6))
    colors = {"Natural (Ours)": "#1f77b4", "Euclidean (CAA)": "#d62728"}
    for label in ["Natural (Ours)", "Euclidean (CAA)"]:
        label_rows = [(rho, cos) for method, rho, cos in rows if method == label]
        rhos = sorted(set(rho for rho, _ in label_rows))
        means, stds = [], []
        for rho in rhos:
            vals = [cos for r, cos in label_rows if r == rho]
            mean, std = mean_std(vals)
            means.append(mean)
            stds.append(std)
            ax.scatter([rho] * len(vals), vals, color=colors[label], alpha=0.18, s=14, linewidths=0)
        ax.plot(rhos, means, color=colors[label], linewidth=2.4, label=label)
        ax.fill_between(rhos, np.asarray(means) - np.asarray(stds), np.asarray(means) + np.asarray(stds), color=colors[label], alpha=0.12)
    ax.set_xscale("log")
    ax.set_ylim(0.0, 1.02)
    ax.set_xlabel("Target concept change rho")
    ax.set_ylabel("Cosine with numerical optimum")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(figures_dir / "fig0_1_direction_cosine_vs_rho.pdf")
    plt.close(fig)


def fig_equal_concept_kl(records_by_config: Dict[str, List[dict]], figures_dir: Path) -> None:
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), sharey=True)
    for ax, config in zip(axes, CONFIG_ORDER):
        records = finite_rows(records_by_config.get(config, []))
        by_rho_nat = defaultdict(list)
        by_rho_euc = defaultdict(list)
        for record in records:
            for row in record.get("equal_concept", []):
                if row.get("nat_reached") and row.get("euc_reached"):
                    by_rho_nat[row["rho_target"]].append(row["kl_nat"])
                    by_rho_euc[row["rho_target"]].append(row["kl_euc"])
        rhos = sorted(set(by_rho_nat) & set(by_rho_euc))
        if rhos:
            nat_mean, nat_std, euc_mean, euc_std = [], [], [], []
            for rho in rhos:
                m, s = mean_std(by_rho_nat[rho])
                nat_mean.append(m)
                nat_std.append(s)
                m, s = mean_std(by_rho_euc[rho])
                euc_mean.append(m)
                euc_std.append(s)
            ax.plot(rhos, nat_mean, color="#1f77b4", linewidth=2.2, label="Natural (Ours)")
            ax.fill_between(rhos, np.asarray(nat_mean) - np.asarray(nat_std), np.asarray(nat_mean) + np.asarray(nat_std), color="#1f77b4", alpha=0.14)
            ax.plot(rhos, euc_mean, color="#d62728", linewidth=2.2, linestyle="--", label="Euclidean (CAA)")
            ax.fill_between(rhos, np.asarray(euc_mean) - np.asarray(euc_std), np.asarray(euc_mean) + np.asarray(euc_std), color="#d62728", alpha=0.14)
        ax.set_title(config)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Target concept change rho")
    axes[0].set_ylabel("Total output KL")
    for ax in axes:
        handles, labels = ax.get_legend_handles_labels()
        if handles:
            ax.legend(frameon=False)
            break
    fig.tight_layout()
    fig.savefig(figures_dir / "fig0_2_kl_at_equal_concept.pdf")
    plt.close(fig)


def fig_quadratic_accuracy(records_by_config: Dict[str, List[dict]], figures_dir: Path) -> None:
    rows = []
    for records in records_by_config.values():
        for record in finite_rows(records):
            for row in record.get("critical_step_validation", []):
                rows.append((row["eps_over_eps_crit"], row["kl_relative_error"], row["concept_relative_error"]))
    if not rows:
        return
    xs = sorted(set(x for x, _, _ in rows))
    kl_means, concept_means = [], []
    for x in xs:
        kl_means.append(mean_std([kl for x0, kl, _ in rows if x0 == x])[0])
        concept_means.append(mean_std([concept for x0, _, concept in rows if x0 == x])[0])
    sns.set_theme(style="whitegrid")
    fig, ax1 = plt.subplots(figsize=(7.2, 4.6))
    ax2 = ax1.twinx()
    for x, kl, concept in rows:
        ax1.plot([x], [kl], marker=".", color="#1f77b4", alpha=0.05)
        ax2.plot([x], [concept], marker=".", color="#2ca02c", alpha=0.05)
    ax1.plot(xs, kl_means, color="#1f77b4", linewidth=2.4, label="KL quadratic error")
    ax2.plot(xs, concept_means, color="#2ca02c", linewidth=2.4, label="Concept linearization error")
    ax1.axvline(1.0, color="black", linestyle="--", linewidth=1.2)
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax2.set_yscale("log")
    ax1.set_xlabel("epsilon / epsilon_crit")
    ax1.set_ylabel("KL relative error", color="#1f77b4")
    ax2.set_ylabel("Concept relative error", color="#2ca02c")
    fig.tight_layout()
    fig.savefig(figures_dir / "fig0_3_quadratic_accuracy.pdf")
    plt.close(fig)


def fig_eigenvalue_spectrum(records_by_config: Dict[str, List[dict]], figures_dir: Path) -> None:
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), sharey=False)
    for ax, config in zip(axes, CONFIG_ORDER):
        seen = set()
        spectra = []
        for record in finite_rows(records_by_config.get(config, [])):
            key = (record["context_id"], record["base_point_id"])
            if key in seen:
                continue
            seen.add(key)
            eigs = np.asarray(record.get("eigenvalues", []), dtype=float)
            eigs = np.maximum(eigs, 1e-18)
            if eigs.size:
                spectra.append(np.log10(eigs))
                ax.plot(np.arange(1, eigs.size + 1), np.log10(eigs), color="#1f77b4", alpha=0.12, linewidth=0.8)
        if spectra:
            max_len = max(len(s) for s in spectra)
            arr = np.full((len(spectra), max_len), np.nan)
            for i, spectrum in enumerate(spectra):
                arr[i, : len(spectrum)] = spectrum
            ax.plot(np.arange(1, max_len + 1), np.nanmean(arr, axis=0), color="#1f77b4", linewidth=2.4)
        ax.axhline(0.0, color="black", linestyle="--", linewidth=1.0)
        ax.set_title(config)
        ax.set_xlabel("Eigenvalue index")
    axes[0].set_ylabel("log10(lambda_i)")
    fig.tight_layout()
    fig.savefig(figures_dir / "fig0_4_eigenvalue_spectrum.pdf")
    plt.close(fig)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Visualize experiment 0 results.")
    parser.add_argument("--results-dir", default="results")
    args = parser.parse_args(argv)
    results_dir = Path(args.results_dir)
    figures_dir = results_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    records = load_records(results_dir)
    fig_direction_cosine(records, figures_dir)
    fig_equal_concept_kl(records, figures_dir)
    fig_quadratic_accuracy(records, figures_dir)
    fig_eigenvalue_spectrum(records, figures_dir)
    print(f"Figures written to {figures_dir}")


if __name__ == "__main__":
    main()
