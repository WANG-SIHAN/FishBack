from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns


def load_results(path: Path) -> List[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def by_layer(records: List[dict]) -> Dict[int, List[dict]]:
    groups: Dict[int, List[dict]] = defaultdict(list)
    for record in records:
        groups[int(record["layer_idx"])].append(record)
    return dict(sorted(groups.items()))


def median_condition(records: List[dict]) -> float:
    vals = [float(r["condition_number"]) for r in records if np.isfinite(float(r["condition_number"]))]
    return float(np.median(vals)) if vals else float("nan")


def plot_eigenvalue_spectrum(records: List[dict], figures_dir: Path) -> None:
    groups = by_layer(records)
    sns.set_theme(style="whitegrid")
    colors = sns.color_palette("viridis", n_colors=max(len(groups), 1))
    fig, ax = plt.subplots(figsize=(8.8, 5.4))
    for color, (layer, layer_records) in zip(colors, groups.items()):
        spectra = []
        for record in layer_records:
            spectrum = np.asarray(record.get("eigenvalues_log10", []), dtype=float)
            if spectrum.size == 0:
                continue
            spectra.append(spectrum)
            ax.plot(np.arange(1, len(spectrum) + 1), spectrum, color=color, alpha=0.08, linewidth=0.7)
        if spectra:
            max_len = max(len(s) for s in spectra)
            arr = np.full((len(spectra), max_len), np.nan)
            for idx, spectrum in enumerate(spectra):
                arr[idx, : len(spectrum)] = spectrum
            ax.plot(
                np.arange(1, max_len + 1),
                np.nanmedian(arr, axis=0),
                color=color,
                linewidth=2.4,
                label=f"layer {layer}, med kappa={median_condition(layer_records):.1e}",
            )
    ax.axhline(0.0, color="black", linestyle="--", linewidth=1.0)
    ax.set_xlabel("Eigenvalue index")
    ax.set_ylabel("log10(lambda_i)")
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(figures_dir / "fig1_eigenvalue_spectrum.pdf")
    plt.close(fig)


def plot_box_metric(records: List[dict], figures_dir: Path, field: str, ylabel: str, filename: str, *, log10: bool = False, hline=None) -> None:
    groups = by_layer(records)
    data = []
    labels = []
    for layer, layer_records in groups.items():
        vals = [float(r[field]) for r in layer_records if np.isfinite(float(r[field]))]
        if log10:
            vals = [np.log10(v) for v in vals if v > 0]
        data.append(vals)
        labels.append(str(layer))
    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    ax.boxplot(data, labels=labels, showfliers=False, patch_artist=True)
    if hline is not None:
        ax.axhline(hline, color="black", linestyle="--", linewidth=1.0)
    ax.set_xlabel("Layer index")
    ax.set_ylabel(ylabel)
    fig.tight_layout()
    fig.savefig(figures_dir / filename)
    plt.close(fig)


def plot_kernel_dim(records: List[dict], figures_dir: Path) -> None:
    groups = by_layer(records)
    layers = list(groups)
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, len(layers), figsize=(4.0 * len(layers), 3.8), squeeze=False)
    for ax, layer in zip(axes[0], layers):
        vals = [int(r["kernel_dim"]) for r in groups[layer]]
        ax.hist(vals, bins=range(min(vals), max(vals) + 2), color="#4c72b0", alpha=0.8)
        ax.set_title(f"layer {layer}")
        ax.set_xlabel("kernel dim")
        ax.set_ylabel("count")
    fig.tight_layout()
    fig.savefig(figures_dir / "fig1_kernel_dim.pdf")
    plt.close(fig)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Visualize experiment 1 results.")
    parser.add_argument("--results-path", default="results/experiment_1_results.json")
    parser.add_argument("--figures-dir", default="results/figures")
    args = parser.parse_args(argv)
    figures_dir = Path(args.figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    records = load_results(Path(args.results_path))
    plot_eigenvalue_spectrum(records, figures_dir)
    plot_box_metric(records, figures_dir, "condition_number", "log10 condition number", "fig1_condition_number_vs_layer.pdf", log10=True)
    plot_kernel_dim(records, figures_dir)
    plot_box_metric(records, figures_dir, "effective_rank", "effective rank", "fig1_effective_rank.pdf", hline=768)
    print(f"Figures written to {figures_dir}")


if __name__ == "__main__":
    main()

