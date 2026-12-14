"""
Experiments Module
==================
Executes reproducible comparative experiments between Grey Wolf Optimizer (GWO)
and Particle Swarm Optimization (PSO) across benchmark functions under identical
experimental conditions, computes performance metrics and statistical tests, and
exports structured CSV outputs.
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from scipy import stats

from benchmark_functions import BENCHMARKS, BenchmarkSpec
from gwo import optimize_gwo
from pso import optimize_pso


DEFAULT_POP_SIZE = 30
DEFAULT_DIM = 30
DEFAULT_MAX_ITER = 500
DEFAULT_N_RUNS = 30
DEFAULT_BASE_SEED = 42


def _compute_convergence_speed_metrics(curve: np.ndarray) -> Tuple[int, int, float]:
    """
    Compute convergence speed indicators from a single run's convergence curve.

    Returns
    -------
    iter_99 : int
        First 1-based iteration where fitness drops by at least 99% from iteration 1
        (returns len(curve) if not achieved).
    iter_999 : int
        First 1-based iteration where fitness drops by at least 99.9% from iteration 1
        (returns len(curve) if not achieved).
    mean_curve_auc : float
        Average fitness across all iterations (lower implies faster overall descent).
    """
    initial_val = float(curve[0])
    max_iter = len(curve)

    if initial_val <= 0.0:
        return 1, 1, float(np.mean(curve))

    target_99 = 0.01 * initial_val
    target_999 = 0.001 * initial_val

    idx_99 = np.where(curve <= target_99)[0]
    iter_99 = int(idx_99[0] + 1) if idx_99.size > 0 else max_iter

    idx_999 = np.where(curve <= target_999)[0]
    iter_999 = int(idx_999[0] + 1) if idx_999.size > 0 else max_iter

    mean_curve_auc = float(np.mean(curve))
    return iter_99, iter_999, mean_curve_auc


def run_benchmark_experiments(
    pop_size: int = DEFAULT_POP_SIZE,
    dim: int = DEFAULT_DIM,
    max_iter: int = DEFAULT_MAX_ITER,
    n_runs: int = DEFAULT_N_RUNS,
    base_seed: int = DEFAULT_BASE_SEED,
    output_dir: Optional[Path] = None,
    verbose: bool = True,
) -> Dict[str, object]:
    """
    Run paired independent experiments comparing GWO and PSO on all benchmark functions.

    For each run `r`, both algorithms start from the exact same initial population
    sampled from U(lower_bound, upper_bound) using `base_seed + r` to guarantee a
    fair, controlled comparison.
    """
    if n_runs < 1:
        raise ValueError(f"n_runs must be >= 1, got {n_runs}.")

    out_path = Path(output_dir) if output_dir is not None else Path("results")
    out_path.mkdir(parents=True, exist_ok=True)

    raw_records: List[Dict[str, object]] = []
    curve_records: List[Dict[str, object]] = []
    summary_records: List[Dict[str, object]] = []
    curves_store: Dict[str, Dict[str, np.ndarray]] = {}

    for bench_name, spec in BENCHMARKS.items():
        if verbose:
            print(
                f"\n[Experiment] Benchmark: {bench_name} | Dim={dim}, "
                f"Pop={pop_size}, Iter={max_iter}, Runs={n_runs}, Bounds={spec.bounds}"
            )

        gwo_curves = np.empty((n_runs, max_iter), dtype=np.float64)
        pso_curves = np.empty((n_runs, max_iter), dtype=np.float64)

        gwo_finals = np.empty(n_runs, dtype=np.float64)
        pso_finals = np.empty(n_runs, dtype=np.float64)

        gwo_times = np.empty(n_runs, dtype=np.float64)
        pso_times = np.empty(n_runs, dtype=np.float64)

        for run_idx in range(n_runs):
            run_seed = base_seed + run_idx
            init_rng = np.random.default_rng(run_seed)
            shared_init_pop = init_rng.uniform(
                spec.lower_bound, spec.upper_bound, size=(pop_size, dim)
            )

            # Run GWO
            gwo_res = optimize_gwo(
                obj_func=spec.func,
                dim=dim,
                lower_bound=spec.lower_bound,
                upper_bound=spec.upper_bound,
                pop_size=pop_size,
                max_iter=max_iter,
                seed=run_seed + 10_000,
                initial_population=shared_init_pop,
            )

            # Run PSO
            pso_res = optimize_pso(
                obj_func=spec.func,
                dim=dim,
                lower_bound=spec.lower_bound,
                upper_bound=spec.upper_bound,
                pop_size=pop_size,
                max_iter=max_iter,
                seed=run_seed + 20_000,
                initial_population=shared_init_pop,
            )

            gwo_curve = gwo_res["convergence_curve"]
            pso_curve = pso_res["convergence_curve"]

            gwo_curves[run_idx] = gwo_curve
            pso_curves[run_idx] = pso_curve

            gwo_finals[run_idx] = float(gwo_res["best_fitness"])
            pso_finals[run_idx] = float(pso_res["best_fitness"])

            gwo_times[run_idx] = float(gwo_res["execution_time"])
            pso_times[run_idx] = float(pso_res["execution_time"])

            for algo_name, res, curve in [
                ("GWO", gwo_res, gwo_curve),
                ("PSO", pso_res, pso_curve),
            ]:
                iter_99, iter_999, auc_mean = _compute_convergence_speed_metrics(curve)
                final_fit = float(res["best_fitness"])
                raw_records.append(
                    {
                        "Function": bench_name,
                        "Algorithm": algo_name,
                        "Run": run_idx + 1,
                        "Seed": run_seed,
                        "Initial_Best_Fitness": float(curve[0]),
                        "Best_Fitness": final_fit,
                        "Execution_Time_s": float(res["execution_time"]),
                        "Iter_99pct_Reduction": iter_99,
                        "Iter_99_9pct_Reduction": iter_999,
                        "Mean_Curve_AUC": auc_mean,
                        "Success_1e_2": bool(final_fit <= 1e-2),
                        "Success_1e_4": bool(final_fit <= 1e-4),
                    }
                )

        curves_store[bench_name] = {"GWO": gwo_curves, "PSO": pso_curves}

        # Store iteration-wise mean/std/median convergence statistics
        for it in range(max_iter):
            for algo_name, mat in [("GWO", gwo_curves), ("PSO", pso_curves)]:
                col = mat[:, it]
                curve_records.append(
                    {
                        "Function": bench_name,
                        "Algorithm": algo_name,
                        "Iteration": it + 1,
                        "Mean_Fitness": float(np.mean(col)),
                        "Std_Fitness": float(np.std(col, ddof=1)) if n_runs > 1 else 0.0,
                        "Median_Fitness": float(np.median(col)),
                        "Q25_Fitness": float(np.percentile(col, 25)),
                        "Q75_Fitness": float(np.percentile(col, 75)),
                        "Min_Fitness": float(np.min(col)),
                        "Max_Fitness": float(np.max(col)),
                    }
                )

        # Paired Wilcoxon signed-rank test on final fitness across the n_runs
        try:
            diff = gwo_finals - pso_finals
            if np.allclose(diff, 0.0):
                wilcoxon_stat, wilcoxon_p = 0.0, 1.0
            else:
                wilcoxon_stat, wilcoxon_p = stats.wilcoxon(gwo_finals, pso_finals)
                wilcoxon_stat = float(wilcoxon_stat)
                wilcoxon_p = float(wilcoxon_p)
        except Exception:
            wilcoxon_stat, wilcoxon_p = np.nan, np.nan

        # Build summary rows for GWO and PSO
        raw_df_bench = pd.DataFrame(
            [r for r in raw_records if r["Function"] == bench_name]
        )
        for algo_name, finals, times in [
            ("GWO", gwo_finals, gwo_times),
            ("PSO", pso_finals, pso_times),
        ]:
            sub = raw_df_bench[raw_df_bench["Algorithm"] == algo_name]
            summary_records.append(
                {
                    "Function": bench_name,
                    "Algorithm": algo_name,
                    "Best_Fitness": float(np.min(finals)),
                    "Average_Fitness": float(np.mean(finals)),
                    "Median_Fitness": float(np.median(finals)),
                    "Worst_Fitness": float(np.max(finals)),
                    "Std_Dev": float(np.std(finals, ddof=1)) if n_runs > 1 else 0.0,
                    "Mean_Exec_Time_s": float(np.mean(times)),
                    "Std_Exec_Time_s": float(np.std(times, ddof=1)) if n_runs > 1 else 0.0,
                    "Total_Exec_Time_s": float(np.sum(times)),
                    "Mean_Iter_99pct_Reduction": float(sub["Iter_99pct_Reduction"].mean()),
                    "Mean_Iter_99_9pct_Reduction": float(sub["Iter_99_9pct_Reduction"].mean()),
                    "Mean_Curve_AUC": float(sub["Mean_Curve_AUC"].mean()),
                    "Success_Rate_1e_2_pct": float(sub["Success_1e_2"].mean() * 100.0),
                    "Success_Rate_1e_4_pct": float(sub["Success_1e_4"].mean() * 100.0),
                    "Wilcoxon_Stat_vs_Peer": wilcoxon_stat,
                    "Wilcoxon_p_value": wilcoxon_p,
                }
            )

        if verbose:
            print(
                f"  GWO -> Best: {np.min(gwo_finals):.4e}, Mean: {np.mean(gwo_finals):.4e}, "
                f"Std: {np.std(gwo_finals, ddof=1) if n_runs > 1 else 0.0:.4e}, "
                f"Time: {np.mean(gwo_times):.4f}s"
            )
            print(
                f"  PSO -> Best: {np.min(pso_finals):.4e}, Mean: {np.mean(pso_finals):.4e}, "
                f"Std: {np.std(pso_finals, ddof=1) if n_runs > 1 else 0.0:.4e}, "
                f"Time: {np.mean(pso_times):.4f}s"
            )
            print(f"  Wilcoxon p-value: {wilcoxon_p:.4e}")

    raw_df = pd.DataFrame(raw_records)
    curves_df = pd.DataFrame(curve_records)
    summary_df = pd.DataFrame(summary_records)

    raw_csv = out_path / "raw_runs_results.csv"
    curves_csv = out_path / "convergence_curves.csv"
    summary_csv = out_path / "summary_comparison.csv"

    raw_df.to_csv(raw_csv, index=False)
    curves_df.to_csv(curves_csv, index=False)
    summary_df.to_csv(summary_csv, index=False)

    return {
        "raw_df": raw_df,
        "curves_df": curves_df,
        "summary_df": summary_df,
        "curves_store": curves_store,
        "csv_paths": {
            "raw": str(raw_csv),
            "curves": str(curves_csv),
            "summary": str(summary_csv),
        },
    }
