"""
Benchmark Functions Module
==========================
Provides standard mathematical optimization benchmark functions (Sphere, Rastrigin,
and Rosenbrock) along with their domain bounds, global optimum metadata, and
input validation utilities.
"""

from dataclasses import dataclass
from typing import Callable, Dict, Tuple
import numpy as np


def _validate_vector(x: np.ndarray, min_dim: int = 1) -> np.ndarray:
    """Validate and convert an input vector to a 1D float64 NumPy array."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"Expected a 1D decision vector, got shape {arr.shape}.")
    if arr.size < min_dim:
        raise ValueError(
            f"Expected at least {min_dim} dimensions, got {arr.size}."
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError("Decision vector contains NaN or infinite values.")
    return arr


def sphere(x: np.ndarray) -> float:
    """
    Sphere Benchmark Function (Unimodal, Convex, Separable).

    Formula:
        f(x) = sum(x_i^2) for i = 1..n

    Global minimum:
        f(x*) = 0.0 at x* = (0, 0, ..., 0)
    """
    vec = _validate_vector(x, min_dim=1)
    return float(np.sum(vec ** 2))


def rastrigin(x: np.ndarray) -> float:
    """
    Rastrigin Benchmark Function (Multimodal, Non-Convex, Separable).

    Formula:
        f(x) = 10*n + sum(x_i^2 - 10*cos(2*pi*x_i)) for i = 1..n

    Global minimum:
        f(x*) = 0.0 at x* = (0, 0, ..., 0)
    """
    vec = _validate_vector(x, min_dim=1)
    n = vec.size
    return float(10.0 * n + np.sum(vec ** 2 - 10.0 * np.cos(2.0 * np.pi * vec)))


def rosenbrock(x: np.ndarray) -> float:
    """
    Rosenbrock Benchmark Function (Unimodal Valley, Non-Convex, Non-Separable).

    Formula:
        f(x) = sum(100*(x_{i+1} - x_i^2)^2 + (x_i - 1)^2) for i = 1..n-1

    Global minimum:
        f(x*) = 0.0 at x* = (1, 1, ..., 1)
    """
    vec = _validate_vector(x, min_dim=2)
    return float(np.sum(100.0 * (vec[1:] - vec[:-1] ** 2) ** 2 + (vec[:-1] - 1.0) ** 2))


@dataclass(frozen=True)
class BenchmarkSpec:
    """Metadata and callable specification for a benchmark optimization function."""

    name: str
    func: Callable[[np.ndarray], float]
    lower_bound: float
    upper_bound: float
    global_optimum: float
    optimum_location: str
    modality: str
    separability: str
    success_threshold: float

    @property
    def bounds(self) -> Tuple[float, float]:
        """Return (lower_bound, upper_bound) tuple."""
        return (self.lower_bound, self.upper_bound)


BENCHMARKS: Dict[str, BenchmarkSpec] = {
    "Sphere": BenchmarkSpec(
        name="Sphere",
        func=sphere,
        lower_bound=-100.0,
        upper_bound=100.0,
        global_optimum=0.0,
        optimum_location="(0, 0, ..., 0)",
        modality="Unimodal",
        separability="Separable",
        success_threshold=1e-2,
    ),
    "Rastrigin": BenchmarkSpec(
        name="Rastrigin",
        func=rastrigin,
        lower_bound=-5.12,
        upper_bound=5.12,
        global_optimum=0.0,
        optimum_location="(0, 0, ..., 0)",
        modality="Multimodal",
        separability="Separable",
        success_threshold=1e-2,
    ),
    "Rosenbrock": BenchmarkSpec(
        name="Rosenbrock",
        func=rosenbrock,
        lower_bound=-30.0,
        upper_bound=30.0,
        global_optimum=0.0,
        optimum_location="(1, 1, ..., 1)",
        modality="Unimodal (narrow valley)",
        separability="Non-separable",
        success_threshold=1e-2,
    ),
}


def get_benchmark(name: str) -> BenchmarkSpec:
    """Retrieve a BenchmarkSpec by name (case-insensitive)."""
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Benchmark name must be a non-empty string.")
    lookup = {k.lower(): v for k, v in BENCHMARKS.items()}
    key = name.strip().lower()
    if key not in lookup:
        available = ", ".join(BENCHMARKS.keys())
        raise KeyError(f"Unknown benchmark '{name}'. Available: {available}")
    return lookup[key]
