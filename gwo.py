"""
Grey Wolf Optimizer (GWO) Module
================================
From-scratch NumPy implementation of the Grey Wolf Optimizer (Mirjalili et al., 2014).

Models the social leadership hierarchy (Alpha, Beta, Delta, Omega) and the three
core hunting phases: encircling prey, hunting, and attacking prey.
"""

import time
from typing import Callable, Dict, List, Optional
import numpy as np


def _validate_gwo_params(
    obj_func: Callable[[np.ndarray], float],
    dim: int,
    lower_bound: float,
    upper_bound: float,
    pop_size: int,
    max_iter: int,
) -> None:
    """Validate input arguments for Grey Wolf Optimizer."""
    if not callable(obj_func):
        raise TypeError("obj_func must be a callable function.")
    if dim < 1:
        raise ValueError(f"dim must be >= 1, got {dim}.")
    if pop_size < 4:
        raise ValueError(
            f"pop_size must be >= 4 to maintain Alpha, Beta, Delta, and Omega wolves, got {pop_size}."
        )
    if max_iter < 1:
        raise ValueError(f"max_iter must be >= 1, got {max_iter}.")
    if lower_bound >= upper_bound:
        raise ValueError(
            f"lower_bound ({lower_bound}) must be strictly less than upper_bound ({upper_bound})."
        )


def optimize_gwo(
    obj_func: Callable[[np.ndarray], float],
    dim: int,
    lower_bound: float,
    upper_bound: float,
    pop_size: int = 30,
    max_iter: int = 500,
    seed: Optional[int] = None,
    initial_population: Optional[np.ndarray] = None,
    record_history: bool = False,
) -> Dict[str, object]:
    """
    Minimize an objective function using the Grey Wolf Optimizer (GWO).

    Parameters
    ----------
    obj_func : callable
        Objective function accepting a 1D NumPy array of shape (dim,) and returning a float.
    dim : int
        Number of decision variables (problem dimensions).
    lower_bound : float
        Lower search boundary applied uniformly across all dimensions.
    upper_bound : float
        Upper search boundary applied uniformly across all dimensions.
    pop_size : int, default=30
        Number of grey wolves in the pack (must be >= 4).
    max_iter : int, default=500
        Maximum number of optimization iterations.
    seed : int, optional
        Random seed for reproducible execution.
    initial_population : np.ndarray, optional
        Optional initial wolf positions of shape (pop_size, dim) for controlled comparisons.

    Returns
    -------
    dict
        Contains:
        - 'algorithm': 'GWO'
        - 'best_position': np.ndarray of shape (dim,)
        - 'best_fitness': float
        - 'convergence_curve': np.ndarray of shape (max_iter,)
        - 'execution_time': float (seconds)
    """
    _validate_gwo_params(obj_func, dim, lower_bound, upper_bound, pop_size, max_iter)

    rng = np.random.default_rng(seed)
    start_time = time.perf_counter()

    # Initialize wolf positions within search bounds
    if initial_population is not None:
        positions = np.array(initial_population, dtype=np.float64, copy=True)
        if positions.shape != (pop_size, dim):
            raise ValueError(
                f"initial_population must have shape ({pop_size}, {dim}), got {positions.shape}."
            )
        positions = np.clip(positions, lower_bound, upper_bound)
    else:
        positions = rng.uniform(lower_bound, upper_bound, size=(pop_size, dim))

    # Initialize Alpha (1st best), Beta (2nd best), and Delta (3rd best) wolves
    alpha_pos = np.zeros(dim, dtype=np.float64)
    alpha_score = np.inf

    beta_pos = np.zeros(dim, dtype=np.float64)
    beta_score = np.inf

    delta_pos = np.zeros(dim, dtype=np.float64)
    delta_score = np.inf

    # Evaluate initial population to establish leadership hierarchy
    for i in range(pop_size):
        fitness = float(obj_func(positions[i]))
        if fitness < alpha_score:
            delta_score, delta_pos = beta_score, beta_pos.copy()
            beta_score, beta_pos = alpha_score, alpha_pos.copy()
            alpha_score, alpha_pos = fitness, positions[i].copy()
        elif fitness < beta_score:
            delta_score, delta_pos = beta_score, beta_pos.copy()
            beta_score, beta_pos = fitness, positions[i].copy()
        elif fitness < delta_score:
            delta_score, delta_pos = fitness, positions[i].copy()

    convergence_curve = np.empty(max_iter, dtype=np.float64)
    history: Optional[List[Dict[str, object]]] = [] if record_history else None

    if history is not None:
        history.append(
            {
                "iteration": 0,
                "a": 2.0,
                "positions": positions.copy(),
                "alpha_pos": alpha_pos.copy(),
                "beta_pos": beta_pos.copy(),
                "delta_pos": delta_pos.copy(),
                "best_fitness": float(alpha_score),
            }
        )

    # Main GWO optimization loop
    for iteration in range(max_iter):
        # Parameter 'a' decreases linearly from 2 to 0 (controls exploration -> exploitation)
        a = 2.0 - iteration * (2.0 / max_iter)

        # Update position of every wolf (Omega wolves follow Alpha, Beta, and Delta)
        for i in range(pop_size):
            # Influence from Alpha wolf
            r1 = rng.random(dim)
            r2 = rng.random(dim)
            a1 = 2.0 * a * r1 - a
            c1 = 2.0 * r2
            d_alpha = np.abs(c1 * alpha_pos - positions[i])
            x1 = alpha_pos - a1 * d_alpha

            # Influence from Beta wolf
            r1 = rng.random(dim)
            r2 = rng.random(dim)
            a2 = 2.0 * a * r1 - a
            c2 = 2.0 * r2
            d_beta = np.abs(c2 * beta_pos - positions[i])
            x2 = beta_pos - a2 * d_beta

            # Influence from Delta wolf
            r1 = rng.random(dim)
            r2 = rng.random(dim)
            a3 = 2.0 * a * r1 - a
            c3 = 2.0 * r2
            d_delta = np.abs(c3 * delta_pos - positions[i])
            x3 = delta_pos - a3 * d_delta

            # Average position update and enforce search space boundaries
            positions[i] = np.clip((x1 + x2 + x3) / 3.0, lower_bound, upper_bound)

        # Evaluate updated positions and refresh Alpha, Beta, and Delta hierarchy
        for i in range(pop_size):
            fitness = float(obj_func(positions[i]))
            if fitness < alpha_score:
                delta_score, delta_pos = beta_score, beta_pos.copy()
                beta_score, beta_pos = alpha_score, alpha_pos.copy()
                alpha_score, alpha_pos = fitness, positions[i].copy()
            elif fitness < beta_score:
                delta_score, delta_pos = beta_score, beta_pos.copy()
                beta_score, beta_pos = fitness, positions[i].copy()
            elif fitness < delta_score:
                delta_score, delta_pos = fitness, positions[i].copy()

        convergence_curve[iteration] = alpha_score

        if history is not None:
            history.append(
                {
                    "iteration": iteration + 1,
                    "a": float(a),
                    "positions": positions.copy(),
                    "alpha_pos": alpha_pos.copy(),
                    "beta_pos": beta_pos.copy(),
                    "delta_pos": delta_pos.copy(),
                    "best_fitness": float(alpha_score),
                }
            )

    execution_time = time.perf_counter() - start_time

    result: Dict[str, object] = {
        "algorithm": "GWO",
        "best_position": alpha_pos,
        "best_fitness": float(alpha_score),
        "convergence_curve": convergence_curve,
        "execution_time": float(execution_time),
    }
    if history is not None:
        result["history"] = history
    return result
