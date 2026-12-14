"""
Main Entry Point
================
Runs the complete comparative experiment between Grey Wolf Optimizer (GWO) and
Particle Swarm Optimization (PSO), prints summary comparison tables, exports CSV
datasets, and generates all Matplotlib visualizations.

Compatible with CLI execution (`python main.py`) as well as Jupyter Notebook and
Google Colab (`from main import run_all; results = run_all()`).
"""

import argparse
from pathlib import Path
from typing import Dict
import pandas as pd

from experiments import (
    DEFAULT_BASE_SEED,
    DEFAULT_DIM,
    DEFAULT_MAX_ITER,
    DEFAULT_N_RUNS,
    DEFAULT_POP_SIZE,
    run_benchmark_experiments,
)
from visualization import generate_all_plots


def run_all(
    pop_size: int = DEFAULT_POP_SIZE,
    dim: int = DEFAULT_DIM,
    max_iter: int = DEFAULT_MAX_ITER,
    n_runs: int = DEFAULT_N_RUNS,
    base_seed: int = DEFAULT_BASE_SEED,
    output_dir: str = "results",
    verbose: bool = True,
) -> Dict[str, object]:
    """Execute experiments, display summary table, and generate all PNG plots."""
    out_path = Path(output_dir)
    plots_path = out_path / "plots"

    exp_results = run_benchmark_experiments(
        pop_size=pop_size,
        dim=dim,
        max_iter=max_iter,
        n_runs=n_runs,
        base_seed=base_seed,
        output_dir=out_path,
        verbose=verbose,
    )

    summary_df: pd.DataFrame = exp_results["summary_df"]
    raw_df: pd.DataFrame = exp_results["raw_df"]
    curves_store = exp_results["curves_store"]

    plot_paths = generate_all_plots(
        raw_df=raw_df,
        summary_df=summary_df,
        curves_store=curves_store,
        plots_dir=plots_path,
    )

    if verbose:
        print("\n" + "=" * 90)
        print("SUMMARY COMPARISON TABLE (GWO vs PSO)")
        print("=" * 90)
        display_cols = [
            "Function",
            "Algorithm",
            "Best_Fitness",
            "Average_Fitness",
            "Worst_Fitness",
            "Std_Dev",
            "Mean_Exec_Time_s",
            "Mean_Iter_99pct_Reduction",
            "Success_Rate_1e_2_pct",
            "Wilcoxon_p_value",
        ]
        pd.set_option("display.max_columns", None)
        pd.set_option("display.width", 1000)
        print(summary_df[display_cols].to_string(index=False))
        print("\nGenerated CSV files:")
        for label, path_str in exp_results["csv_paths"].items():
            print(f"  - {label}: {path_str}")
        print("\nGenerated PNG plots:")
        for p in plot_paths:
            print(f"  - {p}")

    return {
        **exp_results,
        "plot_paths": plot_paths,
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Performance Comparison of Grey Wolf Optimizer (GWO) and Particle Swarm Optimization (PSO)."
    )
    parser.add_argument("--pop-size", type=int, default=DEFAULT_POP_SIZE, help="Population size (default: 30)")
    parser.add_argument("--dim", type=int, default=DEFAULT_DIM, help="Problem dimensions (default: 30)")
    parser.add_argument("--max-iter", type=int, default=DEFAULT_MAX_ITER, help="Maximum iterations (default: 500)")
    parser.add_argument("--runs", type=int, default=DEFAULT_N_RUNS, help="Independent runs (default: 30)")
    parser.add_argument("--seed", type=int, default=DEFAULT_BASE_SEED, help="Base random seed (default: 42)")
    parser.add_argument("--output-dir", type=str, default="results", help="Output directory (default: results)")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    run_all(
        pop_size=args.pop_size,
        dim=args.dim,
        max_iter=args.max_iter,
        n_runs=args.runs,
        base_seed=args.seed,
        output_dir=args.output_dir,
        verbose=True,
    )
