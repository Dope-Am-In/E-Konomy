"""Layer S4b: Vectorized Monte Carlo (Particle / Agent-Based) Simulator.

Simulates N discrete agents evolving under the exact Ito SDE dual to fluid_pde.py:
    dx_i = v(x_i, t) * dt + sigma(x_i) * sqrt(dt) * Z_i,   Z_i ~ N(0, 1)

with reflecting boundaries at [x_min, x_max], coupled at each macro step to the
exact same two-class equilibrium solver.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .equilibrium import EquilibriumParams, EquilibriumResult, solve_static_equilibrium
from .fluid_pde import FluidParams, compute_drift
from .production import ProductionFunction


@dataclass
class MonteCarloHistory:
    """Time series from vectorized N-agent Monte Carlo simulation."""

    t: np.ndarray
    alpha_path: np.ndarray
    x_final: np.ndarray
    equilibria: list[EquilibriumResult]
    x_snapshots: dict[int, np.ndarray]


def _agent_volatility(x: np.ndarray, theta: float, sigma_w: float, sigma_c: float) -> np.ndarray:
    """Smoothly blended volatility sigma(x) matching fluid_pde.diffusion_and_derivative."""
    width = max(0.05 * theta, 1e-3)
    z = np.clip((x - theta) / width, -40.0, 40.0)
    w_cap = 1.0 / (1.0 + np.exp(-z))
    d_w = 0.5 * (sigma_w**2)
    d_c = 0.5 * (sigma_c**2) * (x**2)
    D = (1.0 - w_cap) * d_w + w_cap * d_c
    return np.sqrt(2.0 * np.maximum(D, 0.0))


def run_monte_carlo(
    prod_n: ProductionFunction,
    prod_l: ProductionFunction | None = None,
    n_agents: int = 10_000,
    alpha_0: float = 1.0,
    g_alpha: float = 0.02,
    t_max: float = 40.0,
    dt: float = 0.5,
    substeps: int = 5,
    theta: float | None = 2.0,
    capitalist_share: float = 0.05,
    eq_params: EquilibriumParams | None = None,
    fluid_params: FluidParams | None = None,
    seed: int = 42,
    x_init: np.ndarray | None = None,
) -> MonteCarloHistory:
    """Run vectorized N-agent Monte Carlo simulation dual to the Fokker-Planck PDE."""
    if eq_params is None:
        eq_params = EquilibriumParams()
    if fluid_params is None:
        fluid_params = FluidParams()

    rng = np.random.default_rng(seed)

    if x_init is None:
        x = rng.lognormal(mean=0.0, sigma=0.55, size=n_agents)
        x = np.clip(x, fluid_params.x_min, fluid_params.x_max)
    else:
        x = np.clip(np.asarray(x_init, dtype=float).copy(), fluid_params.x_min, fluid_params.x_max)
        n_agents = len(x)

    weights = np.full(n_agents, fluid_params.total_pop / n_agents)
    n_steps = int(round(t_max / dt)) + 1
    t_grid = np.linspace(0.0, dt * (n_steps - 1), n_steps)
    alpha_path = alpha_0 * np.exp(g_alpha * t_grid)

    equilibria: list[EquilibriumResult] = []
    snapshot_indices = {0, n_steps // 2, n_steps - 1}
    x_snapshots: dict[int, np.ndarray] = {}

    dt_sub = dt / substeps
    sqrt_dt_sub = np.sqrt(dt_sub)

    for step in range(n_steps):
        eq = solve_static_equilibrium(
            x=x,
            weights=weights,
            alpha=float(alpha_path[step]),
            prod_n=prod_n,
            prod_l=prod_l,
            theta=theta,
            capitalist_share=capitalist_share,
            params=eq_params,
        )
        equilibria.append(eq)
        if step in snapshot_indices:
            x_snapshots[step] = x.copy()

        if step < n_steps - 1:
            v = compute_drift(x, eq, fluid_params)
            for _ in range(substeps):
                sig = _agent_volatility(x, eq.theta, fluid_params.sigma_w, fluid_params.sigma_c)
                noise = rng.standard_normal(n_agents)
                x = x + v * dt_sub + sig * sqrt_dt_sub * noise
                # Reflecting boundaries at [x_min, x_max]
                below = x < fluid_params.x_min
                x = np.where(below, 2.0 * fluid_params.x_min - x, x)
                above = x > fluid_params.x_max
                x = np.where(above, 2.0 * fluid_params.x_max - x, x)
                x = np.clip(x, fluid_params.x_min, fluid_params.x_max)

    return MonteCarloHistory(
        t=t_grid,
        alpha_path=alpha_path,
        x_final=x,
        equilibria=equilibria,
        x_snapshots=x_snapshots,
    )
