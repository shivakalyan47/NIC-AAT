"""
Interactive Simulation Web Server (FastAPI)
===========================================
Serves the live GWO vs. PSO interactive simulation frontend and exposes REST API
endpoints backed directly by `benchmark_functions.py`, `gwo.py`, `pso.py`, and
`experiments.py`.

Launch with:
    python app.py
Then open http://127.0.0.1:8000 in your browser.
"""

import tempfile
from pathlib import Path
from typing import Dict, List
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
import uvicorn

from benchmark_functions import BENCHMARKS, get_benchmark
from gwo import optimize_gwo
from pso import optimize_pso


BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
RESULTS_DIR = BASE_DIR / "results"
TMP_RESULTS_DIR = Path(tempfile.gettempdir()) / "nic_aat_results"

for _dir in (STATIC_DIR, RESULTS_DIR):
    if not _dir.exists():
        try:
            _dir.mkdir(parents=True, exist_ok=True)
        except OSError:
            pass

app = FastAPI(
    title="GWO vs PSO Live Simulation Frontend",
    description="Interactive Nature-Inspired Computing Simulation & Benchmark Dashboard",
    version="1.0.0",
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
if RESULTS_DIR.exists():
    app.mount("/results", StaticFiles(directory=str(RESULTS_DIR)), name="results")


def _active_results_dir() -> Path:
    """Return the most recent results directory (writable /tmp cache if present, else bundled results)."""
    if (TMP_RESULTS_DIR / "summary_comparison.csv").exists():
        return TMP_RESULTS_DIR
    return RESULTS_DIR


def _writable_results_dir() -> Path:
    """Return a writable results directory, falling back to temp storage on read-only filesystems."""
    try:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        probe = RESULTS_DIR / ".write_probe"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
        return RESULTS_DIR
    except OSError:
        TMP_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        return TMP_RESULTS_DIR


class SimulationRequest(BaseModel):
    function: str = Field(default="Rastrigin", description="Sphere, Rastrigin, or Rosenbrock")
    pop_size: int = Field(default=30, ge=4, le=100)
    max_iter: int = Field(default=150, ge=10, le=500)
    seed: int = Field(default=42, ge=0, le=999999)
    dim: int = Field(default=2, ge=2, le=50)
    w_max: float = Field(default=0.9, ge=0.1, le=1.2)
    w_min: float = Field(default=0.4, ge=0.0, le=1.0)
    c1: float = Field(default=2.0, ge=0.0, le=4.0)
    c2: float = Field(default=2.0, ge=0.0, le=4.0)
    shared_init: bool = Field(default=True)


class FullExperimentRequest(BaseModel):
    pop_size: int = Field(default=30, ge=4, le=100)
    dim: int = Field(default=30, ge=2, le=100)
    max_iter: int = Field(default=500, ge=10, le=2000)
    n_runs: int = Field(default=30, ge=1, le=100)
    seed: int = Field(default=42, ge=0, le=999999)


def _compute_contour_grid(bench_name: str, grid_n: int = 90) -> Dict[str, object]:
    """Compute a 2D contour grid (first two dimensions) for canvas visualization."""
    spec = get_benchmark(bench_name)
    lb, ub = spec.lower_bound, spec.upper_bound
    xs = np.linspace(lb, ub, grid_n)
    ys = np.linspace(lb, ub, grid_n)
    grid = np.empty((grid_n, grid_n), dtype=np.float64)

    for r_idx, y in enumerate(ys):
        for c_idx, x in enumerate(xs):
            grid[r_idx, c_idx] = spec.func(np.array([x, y], dtype=np.float64))

    log_grid = np.log1p(np.maximum(grid, 0.0))
    z_min = float(np.min(log_grid))
    z_max = float(np.max(log_grid))
    norm_grid = (log_grid - z_min) / (z_max - z_min + 1e-12)

    return {
        "grid_n": grid_n,
        "lower_bound": lb,
        "upper_bound": ub,
        "values": np.round(norm_grid, 4).tolist(),
    }


@app.get("/")
def serve_index() -> FileResponse:
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend static/index.html not found.")
    return FileResponse(str(index_path))


@app.get("/api/benchmarks")
def list_benchmarks() -> List[Dict[str, object]]:
    """Return metadata for all available benchmark functions."""
    items = []
    for name, spec in BENCHMARKS.items():
        opt = [1.0, 1.0] if name == "Rosenbrock" else [0.0, 0.0]
        items.append(
            {
                "name": name,
                "lower_bound": spec.lower_bound,
                "upper_bound": spec.upper_bound,
                "global_optimum": spec.global_optimum,
                "optimum_2d": opt,
                "optimum_location": spec.optimum_location,
                "modality": spec.modality,
                "separability": spec.separability,
            }
        )
    return items


@app.post("/api/simulate")
def simulate_algorithms(req: SimulationRequest) -> Dict[str, object]:
    """Run GWO and PSO step-by-step and return full iteration trajectories."""
    try:
        spec = get_benchmark(req.function)
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if req.w_min > req.w_max:
        raise HTTPException(status_code=400, detail="w_min must be <= w_max.")

    init_rng = np.random.default_rng(req.seed)
    shared_pop = init_rng.uniform(spec.lower_bound, spec.upper_bound, size=(req.pop_size, req.dim))

    gwo_init = shared_pop.copy() if req.shared_init else None
    pso_init = shared_pop.copy() if req.shared_init else None

    gwo_res = optimize_gwo(
        obj_func=spec.func,
        dim=req.dim,
        lower_bound=spec.lower_bound,
        upper_bound=spec.upper_bound,
        pop_size=req.pop_size,
        max_iter=req.max_iter,
        seed=req.seed + 10_000,
        initial_population=gwo_init,
        record_history=True,
    )

    pso_res = optimize_pso(
        obj_func=spec.func,
        dim=req.dim,
        lower_bound=spec.lower_bound,
        upper_bound=spec.upper_bound,
        pop_size=req.pop_size,
        max_iter=req.max_iter,
        w_max=req.w_max,
        w_min=req.w_min,
        c1=req.c1,
        c2=req.c2,
        seed=req.seed + 20_000,
        initial_population=pso_init,
        record_history=True,
    )

    # Project first 2 dimensions for 2D visual contour playback
    gwo_frames = [
        {
            "iteration": frame["iteration"],
            "a": round(float(frame["a"]), 4),
            "positions": np.round(frame["positions"][:, :2], 5).tolist(),
            "alpha": np.round(frame["alpha_pos"][:2], 5).tolist(),
            "beta": np.round(frame["beta_pos"][:2], 5).tolist(),
            "delta": np.round(frame["delta_pos"][:2], 5).tolist(),
            "best_fitness": float(frame["best_fitness"]),
        }
        for frame in gwo_res["history"]
    ]

    pso_frames = [
        {
            "iteration": frame["iteration"],
            "w": round(float(frame["w"]), 4),
            "positions": np.round(frame["positions"][:, :2], 5).tolist(),
            "velocities": np.round(frame["velocities"][:, :2], 5).tolist(),
            "pbest": np.round(frame["pbest_pos"][:, :2], 5).tolist(),
            "gbest": np.round(frame["gbest_pos"][:2], 5).tolist(),
            "best_fitness": float(frame["best_fitness"]),
        }
        for frame in pso_res["history"]
    ]

    opt_2d = [1.0, 1.0] if spec.name == "Rosenbrock" else [0.0, 0.0]

    return {
        "benchmark": {
            "name": spec.name,
            "lower_bound": spec.lower_bound,
            "upper_bound": spec.upper_bound,
            "optimum_2d": opt_2d,
            "modality": spec.modality,
            "separability": spec.separability,
        },
        "config": req.model_dump(),
        "contour": _compute_contour_grid(spec.name),
        "gwo": {
            "best_fitness": float(gwo_res["best_fitness"]),
            "best_position": np.round(gwo_res["best_position"][:2], 5).tolist(),
            "execution_time": float(gwo_res["execution_time"]),
            "frames": gwo_frames,
        },
        "pso": {
            "best_fitness": float(pso_res["best_fitness"]),
            "best_position": np.round(pso_res["best_position"][:2], 5).tolist(),
            "execution_time": float(pso_res["execution_time"]),
            "frames": pso_frames,
        },
    }


@app.get("/results-runtime/plots/{plot_name}")
def serve_runtime_plot(plot_name: str) -> FileResponse:
    """Serve regenerated plots from temp storage when running on a read-only filesystem."""
    safe_name = Path(plot_name).name
    plot_path = TMP_RESULTS_DIR / "plots" / safe_name
    if not plot_path.exists():
        plot_path = RESULTS_DIR / "plots" / safe_name
    if not plot_path.exists():
        raise HTTPException(status_code=404, detail="Plot not found.")
    return FileResponse(str(plot_path))


@app.get("/api/results")
def get_saved_results() -> Dict[str, object]:
    """Return saved 30D experimental summary table and plot URLs."""
    active_dir = _active_results_dir()
    summary_path = active_dir / "summary_comparison.csv"
    if not summary_path.exists():
        return {"available": False, "summary": [], "plots": []}

    df = pd.read_csv(summary_path)
    plots_dir = active_dir / "plots"
    url_prefix = "/results-runtime/plots" if active_dir == TMP_RESULTS_DIR else "/results/plots"
    plot_urls = []
    if plots_dir.exists():
        for name in [
            "convergence_sphere.png",
            "convergence_rastrigin.png",
            "convergence_rosenbrock.png",
            "execution_time_comparison.png",
            "average_fitness_comparison.png",
            "fitness_boxplots.png",
        ]:
            if (plots_dir / name).exists():
                plot_urls.append({"name": name, "url": f"{url_prefix}/{name}"})

    return {
        "available": True,
        "summary": df.to_dict(orient="records"),
        "plots": plot_urls,
    }


@app.post("/api/run-benchmark")
def run_full_benchmark(req: FullExperimentRequest) -> Dict[str, object]:
    """Execute the full multi-run comparative experiment and regenerate CSVs & plots."""
    from main import run_all

    target_dir = _writable_results_dir()
    res = run_all(
        pop_size=req.pop_size,
        dim=req.dim,
        max_iter=req.max_iter,
        n_runs=req.n_runs,
        base_seed=req.seed,
        output_dir=str(target_dir),
        verbose=False,
    )
    return {
        "status": "completed",
        "summary": res["summary_df"].to_dict(orient="records"),
    }


if __name__ == "__main__":
    print("Starting GWO vs PSO Simulation Frontend at http://127.0.0.1:8000")
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="info")
