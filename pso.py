"""
Particle Swarm Optimization (PSO) Module
======================================
From-scratch NumPy implementation of canonical Particle Swarm Optimization
(Kennedy & Eberhart, 1995; Shi & Eberhart, 1998 linearly decreasing inertia weight).

Maintains particle velocities, personal best (pbest) positions, and the swarm's
global best (gbest) position with cognitive and social acceleration coefficients.
"""

import time
from typing import Callable, Dict, List, Optional
import numpy as np


def _validate_pso_params(
    obj_func: Callable[[np.ndarray], float],
    dim: int,
    lower_bound: float,
    upper_bound: float,
    pop_size: int,
    max_iter: int,
    w_max: float,
    w_min: float,
    c1: float,
    c2: float,
) -> None:
    """Validate input arguments for Particle Swarm Optimization."""
    if not callable(obj_func):
        raise TypeError("obj_func must be a callable function.")
    if dim < 1:
        raise ValueError(f"dim must be >= 1, got {dim}.")
    if pop_size < 1:
        raise ValueError(f"pop_size must be >= 1, got {pop_size}.")
    if max_iter < 1:
        raise ValueError(f"max_iter must be >= 1, got {max_iter}.")
    if lower_bound >= upper_bound:
        raise ValueError(
            f"lower_bound ({lower_bound}) must be strictly less than upper_bound ({upper_bound})."
        )
    if w_min < 0.0 or w_max < w_min:
        raise ValueError(
            f"Inertia weights must satisfy 0 <= w_min <= w_max, got w_min={w_min}, w_max={w_max}."
        )
    if c1 < 0.0 or c2 < 0.0:
        raise ValueError(
            f"Acceleration coefficients c1 and c2 must be >= 0, got c1={c1}, c2={c2}."
        )


def optimize_pso(
    obj_func: Callable[[np.ndarray], float],
    dim: int,
    lower_bound: float,
    upper_bound: float,
    pop_size: int = 30,
    max_iter: int = 500,
    w_max: float = 0.9,
    w_min: float = 0.4,
    c1: float = 2.0,
    c2: float = 2.0,
    v_max_ratio: float = 0.2,
    seed: Optional[int] = None,
    initial_population: Optional[np.ndarray] = None,
    record_history: bool = False,
) -> Dict[str, object]:
    """
    Minimize an objective function using Particle Swarm Optimization (PSO).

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
        Number of particles in the swarm.
    max_iter : int, default=500
        Maximum number of optimization iterations.
    w_max : float, default=0.9
        Initial inertia weight (exploration phase).
    w_min : float, default=0.4
        Final inertia weight (exploitation phase).
    c1 : float, default=2.0
        Cognitive acceleration coefficient (attraction toward personal best).
    c2 : float, default=2.0
        Social acceleration coefficient (attraction toward global best).
    v_max_ratio : float, default=0.2
        Maximum velocity as a fraction of the search range (upper_bound - lower_bound).
    seed : int, optional
        Random seed for reproducible execution.
    initial_population : np.ndarray, optional
        Optional initial particle positions of shape (pop_size, dim) for controlled comparisons.

    Returns
    -------
    dict
        Contains:
        - 'algorithm': 'PSO'
        - 'best_position': np.ndarray of shape (dim,)
        - 'best_fitness': float
        - 'convergence_curve': np.ndarray of shape (max_iter,)
        - 'execution_time': float (seconds)
    """
    _validate_pso_params(
        obj_func, dim, lower_bound, upper_bound, pop_size, max_iter, w_max, w_min, c1, c2
    )

    rng = np.random.default_rng(seed)
    start_time = time.perf_counter()

    # Initialize particle positions within search bounds
    if initial_population is not None:
        positions = np.array(initial_population, dtype=np.float64, copy=True)
        if positions.shape != (pop_size, dim):
            raise ValueError(
                f"initial_population must have shape ({pop_size}, {dim}), got {positions.shape}."
            )
        positions = np.clip(positions, lower_bound, upper_bound)
    else:
        positions = rng.uniform(lower_bound, upper_bound, size=(pop_size, dim))

    # Velocity limits and zero initial velocity
    v_max = v_max_ratio * (upper_bound - lower_bound)
    velocities = np.zeros((pop_size, dim), dtype=np.float64)

    # Evaluate initial particles to set personal bests (pbest) and global best (gbest)
    pbest_pos = positions.copy()
    pbest_scores = np.array([float(obj_func(positions[i])) for i in range(pop_size)], dtype=np.float64)

    gbest_idx = int(np.argmin(pbest_scores))
    gbest_pos = pbest_pos[gbest_idx].copy()
    gbest_score = float(pbest_scores[gbest_idx])

    convergence_curve = np.empty(max_iter, dtype=np.float64)
    history: Optional[List[Dict[str, object]]] = [] if record_history else None

    if history is not None:
        history.append(
            {
                "iteration": 0,
                "w": float(w_max),
                "positions": positions.copy(),
                "velocities": velocities.copy(),
                "pbest_pos": pbest_pos.copy(),
                "gbest_pos": gbest_pos.copy(),
                "best_fitness": float(gbest_score),
            }
        )

    # Main PSO optimization loop
    for iteration in range(max_iter):
        # Linearly decreasing inertia weight from w_max to w_min
        if max_iter > 1:
            w = w_max - (w_max - w_min) * (iteration / (max_iter - 1))
        else:
            w = w_max

        for i in range(pop_size):
            r1 = rng.random(dim)
            r2 = rng.random(dim)

            # Velocity update: inertia + cognitive component + social component
            cognitive = c1 * r1 * (pbest_pos[i] - positions[i])
            social = c2 * r2 * (gbest_pos - positions[i])
            velocities[i] = w * velocities[i] + cognitive + social

            # Clamp velocities to prevent divergence
            velocities[i] = np.clip(velocities[i], -v_max, v_max)

            # Position update and boundary handling
            positions[i] = positions[i] + velocities[i]
            below = positions[i] < lower_bound
            above = positions[i] > upper_bound
            if np.any(below) or np.any(above):
                positions[i] = np.clip(positions[i], lower_bound, upper_bound)
                # Dampen velocity along dimensions that hit the boundary
                velocities[i][below | above] = 0.0

            # Evaluate fitness and update personal/global bests
            fitness = float(obj_func(positions[i]))
            if fitness < pbest_scores[i]:
                pbest_scores[i] = fitness
                pbest_pos[i] = positions[i].copy()
                if fitness < gbest_score:
                    gbest_score = fitness
                    gbest_pos = positions[i].copy()

        convergence_curve[iteration] = gbest_score

        if history is not None:
            history.append(
                {
                    "iteration": iteration + 1,
                    "w": float(w),
                    "positions": positions.copy(),
                    "velocities": velocities.copy(),
                    "pbest_pos": pbest_pos.copy(),
                    "gbest_pos": gbest_pos.copy(),
                    "best_fitness": float(gbest_score),
                }
            )

    execution_time = time.perf_counter() - start_time

    result: Dict[str, object] = {
        "algorithm": "PSO",
        "best_position": gbest_pos,
        "best_fitness": float(gbest_score),
        "convergence_curve": convergence_curve,
        "execution_time": float(execution_time),
    }
    if history is not None:
        result["history"] = history
    return result
