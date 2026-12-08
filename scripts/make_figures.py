#!/usr/bin/env python3
"""Draw the five paper figures from experiment-derived plotting-summary CSVs."""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, LogLocator, NullFormatter


ROOT = Path(__file__).resolve().parents[1]
METHOD_ORDER = ("fishback", "euclidean", "caa", "actadd", "iti", "reft_r1", "rep_surgery", "best_per_case")
METHOD_COLORS = {
    "fishback": "#009E73",
    "euclidean": "#7A7A7A",
    "caa": "#0072B2",
    "actadd": "#E69F00",
    "iti": "#CC79A7",
    "reft_r1": "#D55E00",
    "rep_surgery": "#56B4E9",
    "best_per_case": "#111111",
}
CONCEPT_ORDER = ("verb_third", "verb_ing", "verb_past", "pooled")
CONCEPT_STYLE = {
    "verb_third": ("#0072B2", "o", "-"),
    "verb_ing": ("#E69F00", "s", "--"),
    "verb_past": ("#CC79A7", "^", ":"),
    "pooled": ("#111111", "D", "-"),
}
MODEL_LABEL = {"llama": "Llama-3-8B", "qwen3": "Qwen3-8B", "gpt2-small": "GPT-2 Small"}
GEOMETRY_MODEL_KEY = {
    "gpt2-small": "gpt2-small",
    "llama": "llama",
    "llama-3-8b": "llama",
    "qwen3": "qwen3",
    "qwen3-8b": "qwen3",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True,
                        help="Directory containing the five fig_*_data.csv plotting summaries.")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "figures_reproduced")
    args = parser.parse_args()
    required = [f"{stem}_data.csv" for stem in (
        "fig_geometry", "fig_offtarget_gpt2", "fig_offtarget_8b",
        "fig_ablation_gpt2", "fig_ablation_8b")]
    missing = [name for name in required if not (args.data_dir / name).is_file()]
    if missing:
        parser.error(f"Missing plotting summaries in {args.data_dir}: {', '.join(missing)}")
    return args


def configure() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
            "font.size": 9.0,
            "axes.labelsize": 10.0,
            "axes.titlesize": 10.2,
            "legend.fontsize": 8.2,
            "xtick.labelsize": 8.2,
            "ytick.labelsize": 8.2,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.facecolor": "white",
        }
    )


def rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def value(row: dict[str, str], key: str) -> float:
    number = float(row[key])
    if not math.isfinite(number):
        raise ValueError(f"{key} is not finite in {row}")
    return number


def save(fig: plt.Figure, output: Path) -> None:
    fig.savefig(output, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def draw_summary_boxes(ax: plt.Axes, data: list[dict[str, str]], title: str) -> None:
    by_method = {row["method_key"]: row for row in data}
    present = [method for method in METHOD_ORDER if method in by_method]
    x = np.arange(len(present), dtype=float)
    for index, method in enumerate(present):
        row = by_method[method]
        median = value(row, "median")
        q1 = value(row, "q1")
        q3 = value(row, "q3")
        low = max(value(row, "whisker_low"), 1e-12)
        high = value(row, "whisker_high")
        ax.vlines(index, low, high, color=METHOD_COLORS[method], lw=1.2, zorder=2)
        ax.add_patch(
            plt.Rectangle(
                (index - 0.31, q1),
                0.62,
                max(q3 - q1, 1e-12),
                facecolor=METHOD_COLORS[method],
                edgecolor="white",
                linewidth=0.7,
                alpha=0.84,
                zorder=3,
            )
        )
        ax.hlines(median, index - 0.31, index + 0.31, color="white", lw=1.6, zorder=4)
    ax.set_yscale("log")
    ax.set_xticks(x, [by_method[m]["method_display"] for m in present], rotation=38, ha="right")
    ax.text(
        0.025,
        0.965,
        title,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=9.2,
        fontweight="semibold",
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.0, "alpha": 0.90},
        zorder=8,
    )
    ax.grid(axis="y", color="#E7E7E7", lw=0.7, which="both")


def offtarget_figure(data_path: Path, output: Path, model_order: list[str]) -> None:
    data = rows(data_path)
    panels = []
    for model in model_order:
        layers = sorted({int(row["layer"]) for row in data if row["model"] == model})
        panels.extend((model, layer) for layer in layers)
    ncols = 2 if len(panels) <= 4 else 4
    nrows = math.ceil(len(panels) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(7.15, 3.45 * nrows), squeeze=False)
    for ax, (model, layer) in zip(axes.flat, panels):
        subset = [row for row in data if row["model"] == model and int(row["layer"]) == layer]
        draw_summary_boxes(ax, subset, f"{MODEL_LABEL[model]}, layer {layer}")
        ax.set_ylabel("Off-target KL")
    for ax in axes.flat[len(panels) :]:
        ax.remove()
    handles = [
        Patch(facecolor=METHOD_COLORS[m], label=next(row["method_display"] for row in data if row["method_key"] == m))
        for m in METHOD_ORDER
        if any(row["method_key"] == m for row in data)
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.005))
    fig.subplots_adjust(bottom=0.19, wspace=0.28, hspace=0.57)
    save(fig, output)


def ablation_figure(data_path: Path, output: Path, model_order: list[str]) -> None:
    data = rows(data_path)
    fig, axes = plt.subplots(len(model_order), 1, figsize=(7.15, 3.35 * len(model_order)), squeeze=False)
    for ax, model in zip(axes.flat, model_order):
        subset = [row for row in data if row["model"] == model]
        layers = sorted({int(row["layer"]) for row in subset})
        for concept in CONCEPT_ORDER:
            selected = sorted((row for row in subset if row["series_key"] == concept), key=lambda row: int(row["layer"]))
            if not selected:
                continue
            color, marker, linestyle = CONCEPT_STYLE[concept]
            med = np.asarray([value(row, "median_kl_ratio") for row in selected])
            q1 = np.asarray([value(row, "q1_kl_ratio") for row in selected])
            q3 = np.asarray([value(row, "q3_kl_ratio") for row in selected])
            xs = np.asarray([int(row["layer"]) for row in selected])
            ax.plot(xs, med, color=color, marker=marker, ls=linestyle, lw=1.8, ms=5, label=selected[0]["series_display"])
            ax.fill_between(xs, q1, q3, color=color, alpha=0.12, linewidth=0)
        ax.axhline(1.0, color="#8A8A8A", ls=(0, (4, 3)), lw=1.0)
        ax.set_yscale("log")
        ax.set_xticks(layers)
        ax.set_ylabel("Euclidean KL / FishBack KL")
        ax.set_title(MODEL_LABEL[model], pad=7)
        ax.grid(axis="y", color="#E7E7E7", lw=0.7, which="both")
    axes[-1, 0].set_xlabel("Intervention layer")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.subplots_adjust(bottom=0.12, hspace=0.30)
    save(fig, output)


def geometry_figure(data_path: Path, output: Path) -> None:
    data = rows(data_path)
    spectrum = [row for row in data if row["panel"] == "spectrum" and row["model"] == "gpt2-small"]
    ranks = [row for row in data if row["panel"] == "effective_rank"]
    label_size = 13.2
    tick_size = 9.0
    legend_size = 9.4
    panel_size = 10.0
    fig, (left, right) = plt.subplots(
        1,
        2,
        figsize=(7.2, 3.78),
        gridspec_kw={"width_ratios": [1.0, 1.0]},
    )
    depth_colors = {3: "#A6CEE9", 6: "#6BAED6", 9: "#2E7EBB", 11: "#0B4F8A"}
    markers = {3: "o", 6: "s", 9: "^", 11: "D"}
    layers = (3, 6, 9, 11)
    for layer in layers:
        selected = sorted((row for row in spectrum if int(row["layer"]) == layer), key=lambda row: int(row["rank"]))
        x = np.asarray([int(row["rank"]) for row in selected])
        med = np.asarray([value(row, "median_lambda_over_lambda_max") for row in selected])
        q1 = np.asarray([value(row, "q1_lambda_over_lambda_max") for row in selected])
        q3 = np.asarray([value(row, "q3_lambda_over_lambda_max") for row in selected])
        marker_indices = np.unique(
            np.clip(np.rint(np.geomspace(1, len(x), 10)).astype(int) - 1, 0, len(x) - 1)
        ).tolist()
        left.plot(
            x,
            med,
            color=depth_colors[layer],
            lw=1.45,
            marker=markers[layer],
            markevery=marker_indices,
            markersize=3.5,
            markerfacecolor="white",
            markeredgecolor=depth_colors[layer],
            markeredgewidth=0.8,
            zorder=3,
        )
        left.fill_between(x, q1, q3, color=depth_colors[layer], alpha=0.10, linewidth=0)
    left.set_xscale("log")
    left.set_yscale("log")
    left.set_xlim(1, 800)
    left.set_ylim(1e-9, 1.35)
    left.set_xlabel("Eigenvalue rank $i$", fontsize=label_size)
    left.xaxis.set_label_coords(0.5, -0.11)
    left.set_ylabel(r"Normalized eigenvalue $\lambda_i / \lambda_{\max}$", fontsize=label_size)
    left.yaxis.set_label_coords(-0.145, 0.50)
    left.xaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1))
    left.xaxis.set_minor_formatter(NullFormatter())
    left.yaxis.set_major_locator(FixedLocator([1.0, 1e-2, 1e-4, 1e-6, 1e-8]))
    left.tick_params(axis="both", which="major", labelsize=tick_size)
    left.grid(color="#E7E7E7", lw=0.65, which="major")
    left.text(
        -0.180,
        1.025,
        "(a)",
        transform=left.transAxes,
        ha="center",
        va="bottom",
        fontsize=panel_size,
        fontweight="semibold",
        zorder=10,
        clip_on=False,
    )

    model_colors = {"gpt2-small": "#0072B2", "llama": "#E69F00", "qwen3": "#CC79A7"}
    model_depth_colors = {
        "gpt2-small": depth_colors,
        "llama": {8: "#F2C878", 16: "#D98C00"},
        "qwen3": {6: "#E4B3CF", 18: "#B75C93"},
    }
    ordered = [
        ("gpt2-small", 3),
        ("gpt2-small", 6),
        ("gpt2-small", 9),
        ("gpt2-small", 11),
        ("llama", 8),
        ("llama", 16),
        ("qwen3", 6),
        ("qwen3", 18),
    ]
    positions = np.asarray([0.0, 0.88, 1.76, 2.64, 4.05, 4.93, 6.34, 7.22])
    rank_by_key = {
        (GEOMETRY_MODEL_KEY[row["model"]], int(row["layer"])): row for row in ranks
    }
    rank_y_top = max(24.0, max(value(row, "q3_effective_rank_over_d_percent") for row in ranks) * 1.24)
    label_padding = rank_y_top * 0.012
    label_stagger = {("gpt2-small", 11): 1.00, ("llama", 16): 0.72, ("qwen3", 18): 0.72}
    label_x_offset = {
        ("gpt2-small", 3): 0.10,
        ("gpt2-small", 9): -0.05,
        ("gpt2-small", 11): 0.05,
        ("llama", 8): -0.07,
        ("llama", 16): 0.07,
        ("qwen3", 6): -0.07,
        ("qwen3", 18): 0.07,
    }
    for position, key in zip(positions, ordered):
        row = rank_by_key[key]
        median = value(row, "median_effective_rank_over_d_percent")
        q1 = value(row, "q1_effective_rank_over_d_percent")
        q3 = value(row, "q3_effective_rank_over_d_percent")
        color = model_depth_colors[key[0]][key[1]]
        right.bar(
            position,
            median,
            width=0.60,
            facecolor=to_rgba(color, 0.78),
            edgecolor=color,
            linewidth=0.9,
            zorder=3,
        )
        right.errorbar(
            position,
            median,
            yerr=np.asarray([[median - q1], [q3 - median]]),
            fmt="none",
            ecolor=to_rgba(color, 0.72),
            elinewidth=1.0,
            capsize=2.6,
            capthick=1.0,
            zorder=4,
        )
        right.text(
            position + label_x_offset.get(key, 0.0),
            q3 + label_padding + label_stagger.get(key, 0.0),
            f"{median:.2f}%",
            ha="center",
            va="bottom",
            fontsize=8.2,
            color="#252525",
            clip_on=False,
        )
    right.set_xticks(positions, ["L3", "L6", "L9", "L11", "L8", "L16", "L6", "L18"])
    right.set_xlim(-0.55, 7.78)
    right.set_ylim(0, rank_y_top)
    right.set_ylabel("Effective rank / hidden size (%)", fontsize=label_size)
    right.yaxis.set_label_coords(-0.145, 0.50)
    right.set_xlabel("Intervention layer", fontsize=label_size)
    right.xaxis.set_label_coords(0.5, -0.11)
    right.tick_params(axis="both", which="major", labelsize=tick_size)
    right.axvline(3.34, color="#EFEFEF", linewidth=0.6, zorder=0)
    right.axvline(5.64, color="#EFEFEF", linewidth=0.6, zorder=0)
    right.grid(axis="y", color="#E7E7E7", lw=0.65)
    right.text(
        -0.180,
        1.025,
        "(b)",
        transform=right.transAxes,
        ha="center",
        va="bottom",
        fontsize=panel_size,
        fontweight="semibold",
        zorder=10,
        clip_on=False,
    )

    line_handles = [
        Line2D(
            [0],
            [0],
            color=depth_colors[layer],
            linewidth=1.6,
            marker=markers[layer],
            markersize=4.0,
            markerfacecolor="white",
            markeredgecolor=depth_colors[layer],
            markeredgewidth=0.8,
            label=f"L{layer}",
        )
        for layer in layers
    ]
    bar_handles = [
        Patch(
            facecolor=to_rgba(model_colors[model], 0.78),
            edgecolor=model_colors[model],
            linewidth=0.9,
            label=MODEL_LABEL[model],
        )
        for model in ("gpt2-small", "llama", "qwen3")
    ]
    fig.legend(
        handles=line_handles,
        loc="lower center",
        bbox_to_anchor=(0.286, 0.085),
        ncol=4,
        frameon=False,
        columnspacing=0.85,
        handlelength=1.55,
        handletextpad=0.38,
        borderaxespad=0,
        fontsize=legend_size,
    )
    fig.legend(
        handles=bar_handles,
        loc="lower center",
        bbox_to_anchor=(0.795, 0.085),
        ncol=3,
        frameon=False,
        columnspacing=0.62,
        handlelength=1.05,
        handletextpad=0.35,
        borderaxespad=0,
        fontsize=legend_size,
    )
    fig.subplots_adjust(left=0.103, right=0.995, bottom=0.270, top=0.975, wspace=0.33)
    save(fig, output)


def main() -> None:
    args = parse_args()
    configure()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    geometry_figure(args.data_dir / "fig_geometry_data.csv", args.output_dir / "fig_geometry.pdf")
    offtarget_figure(
        args.data_dir / "fig_offtarget_gpt2_data.csv",
        args.output_dir / "fig_offtarget_gpt2.pdf",
        ["gpt2-small"],
    )
    offtarget_figure(
        args.data_dir / "fig_offtarget_8b_data.csv",
        args.output_dir / "fig_offtarget_8b.pdf",
        ["llama", "qwen3"],
    )
    ablation_figure(
        args.data_dir / "fig_ablation_gpt2_data.csv",
        args.output_dir / "fig_ablation_gpt2.pdf",
        ["gpt2-small"],
    )
    ablation_figure(
        args.data_dir / "fig_ablation_8b_data.csv",
        args.output_dir / "fig_ablation_8b.pdf",
        ["llama", "qwen3"],
    )
    print(f"Wrote five figures to {args.output_dir}")


if __name__ == "__main__":
    main()
