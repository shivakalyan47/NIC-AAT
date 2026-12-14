"""
Visualization Module
====================
Generates publication-quality Matplotlib figures comparing Grey Wolf Optimizer (GWO)
and Particle Swarm Optimization (PSO) across all benchmark functions.

Produced figures:
1. convergence_sphere.png
2. convergence_rastrigin.png
3. convergence_rosenbrock.png
4. execution_time_comparison.png
5. average_fitness_comparison.png
6. fitness_boxplots.png
"""

from pathlib import Path
from typing import Dict, List
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# Clean, accessible colorblind-friendly palette
GWO_COLOR = "#1B4F72"   # Deep Navy Blue
PSO_COLOR = "#D35400"   # Burnt Orange
EPSILON = 1e-35         # Safe floor for logarithmic plots (preserves 1e-32 Sphere values)


def _configure_style() -> None:
    """Apply consistent academic styling to all Matplotlib figures."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.labelsize": 11,
            "axes.labelweight": "bold",
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 10,
            "figure.titlesize": 14,
            "figure.titleweight": "bold",
            "axes.grid": True,
            "grid.alpha": 0.3,
            "grid.linestyle": "--",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def plot_convergence_curve(
    bench_name: str,
    curves_dict: Dict[str, np.ndarray],
    output_path: Path,
) -> str:
    """
    Plot GWO vs PSO mean convergence curve with IQR (25th-75th percentile) shading
    on a logarithmic y-axis for a single benchmark function.
    """
    _configure_style()
    fig, ax = plt.subplots(figsize=(8.5, 5.2), dpi=300)

    gwo_mat = np.maximum(curves_dict["GWO"], EPSILON)
    pso_mat = np.maximum(curves_dict["PSO"], EPSILON)
    iterations = np.arange(1, gwo_mat.shape[1] + 1)

    for label, mat, color, linestyle in [
        ("GWO (Mean ± IQR)", gwo_mat, GWO_COLOR, "-"),
        ("PSO (Mean ± IQR)", pso_mat, PSO_COLOR, "--"),
    ]:
        mean_curve = np.mean(mat, axis=0)
        q25 = np.percentile(mat, 25, axis=0)
        q75 = np.percentile(mat, 75, axis=0)

        ax.plot(iterations, mean_curve, label=label, color=color, linewidth=2.2, linestyle=linestyle)
        ax.fill_between(iterations, q25, q75, color=color, alpha=0.16)

    ax.set_yscale("log")
    ax.set_title(f"Convergence Curve Comparison: {bench_name} Function (30D, 30 Runs)")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Best Fitness Value (Log Scale)")
    ax.set_xlim(1, len(iterations))
    ax.legend(frameon=True, facecolor="white", edgecolor="#CCCCCC", loc="upper right")

    plt.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return str(output_path)


def plot_execution_time_comparison(
    summary_df: pd.DataFrame,
    output_path: Path,
) -> str:
    """Plot grouped bar chart comparing mean execution time (± std) across functions."""
    _configure_style()
    functions = list(summary_df["Function"].unique())
    x = np.arange(len(functions))
    width = 0.34

    gwo_means = [
        summary_df[(summary_df["Function"] == f) & (summary_df["Algorithm"] == "GWO")][
            "Mean_Exec_Time_s"
        ].values[0]
        for f in functions
    ]
    gwo_stds = [
        summary_df[(summary_df["Function"] == f) & (summary_df["Algorithm"] == "GWO")][
            "Std_Exec_Time_s"
        ].values[0]
        for f in functions
    ]
    pso_means = [
        summary_df[(summary_df["Function"] == f) & (summary_df["Algorithm"] == "PSO")][
            "Mean_Exec_Time_s"
        ].values[0]
        for f in functions
    ]
    pso_stds = [
        summary_df[(summary_df["Function"] == f) & (summary_df["Algorithm"] == "PSO")][
            "Std_Exec_Time_s"
        ].values[0]
        for f in functions
    ]

    fig, ax = plt.subplots(figsize=(8.5, 5.2), dpi=300)
    bars_gwo = ax.bar(
        x - width / 2,
        gwo_means,
        width,
        yerr=gwo_stds,
        capsize=4,
        label="GWO",
        color=GWO_COLOR,
        edgecolor="white",
    )
    bars_pso = ax.bar(
        x + width / 2,
        pso_means,
        width,
        yerr=pso_stds,
        capsize=4,
        label="PSO",
        color=PSO_COLOR,
        edgecolor="white",
    )

    for bar, err in zip(bars_gwo, gwo_stds):
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            h + err + 0.004,
            f"{h:.3f}s",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
            color=GWO_COLOR,
        )
    for bar, err in zip(bars_pso, pso_stds):
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            h + err + 0.004,
            f"{h:.3f}s",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
            color=PSO_COLOR,
        )

    max_top = max(max(np.array(gwo_means) + np.array(gwo_stds)), max(np.array(pso_means) + np.array(pso_stds)))
    ax.set_ylim(0, max_top * 1.2)
    ax.set_xticks(x)
    ax.set_xticklabels(functions)
    ax.set_title("Mean Execution Time per Run: GWO vs PSO (30D, 500 Iterations)")
    ax.set_xlabel("Benchmark Function")
    ax.set_ylabel("Execution Time (seconds)")
    ax.legend(frameon=True, facecolor="white", edgecolor="#CCCCCC")

    plt.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return str(output_path)


def plot_average_fitness_comparison(
    summary_df: pd.DataFrame,
    output_path: Path,
) -> str:
    """
    Plot a grouped log-scale bar chart comparing average final fitness across
    all three benchmark functions with exact scientific value annotations.
    """
    _configure_style()
    functions = list(summary_df["Function"].unique())
    x = np.arange(len(functions))
    width = 0.34

    gwo_raw_means = [
        summary_df[(summary_df["Function"] == f) & (summary_df["Algorithm"] == "GWO")][
            "Average_Fitness"
        ].values[0]
        for f in functions
    ]
    pso_raw_means = [
        summary_df[(summary_df["Function"] == f) & (summary_df["Algorithm"] == "PSO")][
            "Average_Fitness"
        ].values[0]
        for f in functions
    ]
    gwo_means = [max(v, EPSILON) for v in gwo_raw_means]
    pso_means = [max(v, EPSILON) for v in pso_raw_means]

    fig, ax = plt.subplots(figsize=(9.0, 5.4), dpi=300)
    bars_gwo = ax.bar(x - width / 2, gwo_means, width, label="GWO", color=GWO_COLOR, edgecolor="white")
    bars_pso = ax.bar(x + width / 2, pso_means, width, label="PSO", color=PSO_COLOR, edgecolor="white")

    ax.set_yscale("log")

    for bar, raw_val in zip(bars_gwo, gwo_raw_means):
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            h * 1.8,
            f"{raw_val:.2e}",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color=GWO_COLOR,
        )
    for bar, raw_val in zip(bars_pso, pso_raw_means):
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            h * 1.8,
            f"{raw_val:.2e}",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color=PSO_COLOR,
        )

    min_val = min(min(gwo_means), min(pso_means))
    max_val = max(max(gwo_means), max(pso_means))
    ax.set_ylim(min_val * 0.05, max_val * 40.0)
    ax.set_xticks(x)
    ax.set_xticklabels(functions)
    ax.set_title("Average Final Fitness Comparison Across 30 Runs (Log Scale)")
    ax.set_xlabel("Benchmark Function")
    ax.set_ylabel("Average Best Fitness (Log Scale, Lower is Better)")
    ax.legend(frameon=True, facecolor="white", edgecolor="#CCCCCC")

    plt.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return str(output_path)


def plot_fitness_boxplots(
    raw_df: pd.DataFrame,
    output_path: Path,
) -> str:
    """
    Plot side-by-side box plots across 30 independent runs for Sphere, Rastrigin,
    and Rosenbrock to visualize distribution, median, IQR, and outliers.
    """
    _configure_style()
    functions = list(raw_df["Function"].unique())
    fig, axes = plt.subplots(1, len(functions), figsize=(13.5, 4.8), dpi=300)
    if len(functions) == 1:
        axes = [axes]

    for ax, func_name in zip(axes, functions):
        gwo_vals = raw_df[
            (raw_df["Function"] == func_name) & (raw_df["Algorithm"] == "GWO")
        ]["Best_Fitness"].values
        pso_vals = raw_df[
            (raw_df["Function"] == func_name) & (raw_df["Algorithm"] == "PSO")
        ]["Best_Fitness"].values

        gwo_plot = np.maximum(gwo_vals, EPSILON)
        pso_plot = np.maximum(pso_vals, EPSILON)

        bp = ax.boxplot(
            [gwo_plot, pso_plot],
            tick_labels=["GWO", "PSO"],
            patch_artist=True,
            widths=0.48,
            showmeans=True,
            meanprops={"marker": "D", "markerfacecolor": "white", "markeredgecolor": "black", "markersize": 5},
            medianprops={"color": "#111111", "linewidth": 1.8},
            flierprops={"marker": "o", "markersize": 4.5, "alpha": 0.65},
        )

        for patch, color in zip(bp["boxes"], [GWO_COLOR, PSO_COLOR]):
            patch.set_facecolor(color)
            patch.set_alpha(0.75)

        # Log scale whenever dynamic range spans >= 10x or values are very small
        combined = np.concatenate([gwo_plot, pso_plot])
        if np.max(combined) / max(np.min(combined), EPSILON) > 10.0 or np.min(combined) < 1e-2:
            ax.set_yscale("log")
            ax.set_ylabel("Final Fitness (Log Scale)")
        else:
            ax.set_ylabel("Final Fitness")

        ax.set_title(f"{func_name} (30 Runs)")

    fig.suptitle("Final Fitness Distribution Across 30 Independent Runs (Diamond = Mean)", y=1.02)
    plt.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return str(output_path)


def generate_all_plots(
    raw_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    curves_store: Dict[str, Dict[str, np.ndarray]],
    plots_dir: Path,
) -> List[str]:
    """Generate and save all 6 required figures as PNG files."""
    plots_dir = Path(plots_dir)
    plots_dir.mkdir(parents=True, exist_ok=True)

    saved_files: List[str] = []

    file_map = {
        "Sphere": plots_dir / "convergence_sphere.png",
        "Rastrigin": plots_dir / "convergence_rastrigin.png",
        "Rosenbrock": plots_dir / "convergence_rosenbrock.png",
    }
    for bench_name, target_path in file_map.items():
        if bench_name in curves_store:
            saved_files.append(plot_convergence_curve(bench_name, curves_store[bench_name], target_path))

    saved_files.append(
        plot_execution_time_comparison(summary_df, plots_dir / "execution_time_comparison.png")
    )
    saved_files.append(
        plot_average_fitness_comparison(summary_df, plots_dir / "average_fitness_comparison.png")
    )
    saved_files.append(
        plot_fitness_boxplots(raw_df, plots_dir / "fitness_boxplots.png")
    )

    return saved_files
