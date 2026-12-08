"""Layer S4a: 1D Fluid Dynamics (Fokker-Planck / Continuity) PDE Solver.

Solves the continuity equation for the population density g(x, t):
    dg/dt + dJ/dx = 0
    J(x, t) = v(x, t) * g(x, t) - d/dx [ D(x) * g(x, t) ]
            = (v(x, t) - D'(x)) * g(x, t) - D(x) * dg/dx

with reflecting (no-flux) boundaries J(x_min) = J(x_max) = 0, guaranteeing exact
conservation of total population P = integral g(x, t) dx.

Uses a finite-volume Chang-Cooper / upwind-centered scheme on a stretched grid
with implicit Backward Euler time-stepping (unconditionally stable and positive).
Also supports co-moving Balanced Growth Path (BGP) rescaling: v_eff = v - g_star * x.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import diags, eye
from scipy.sparse.linalg import spsolve

from .equilibrium import EquilibriumParams, EquilibriumResult, solve_static_equilibrium
from .production import ProductionFunction

_EPS = 1e-12


@dataclass(frozen=True)
class FluidParams:
    """Grid, volatility, depreciation, and time-stepping parameters for the fluid PDE."""

    x_min: float = 0.05
    x_max: float = 40.0
    n_grid: int = 250
    sigma_w: float = 0.12  # Worker additive volatility
    sigma_c: float = 0.22  # Capitalist multiplicative volatility (scales with x)
    delta: float = 0.06  # Depreciation / mean-reversion rate on state x
    mu_base: float = 0.05  # Baseline worker drift (keeps lower-class support non-degenerate)
    g_growth: float = 0.0  # Co-moving BGP growth rate g* (0 = stationary frame)
    total_pop: float = 1.0


@dataclass
class FluidHistory:
    """Time series produced by evolving the Fokker-Planck PDE."""

    t: np.ndarray
    x: np.ndarray
    dx: np.ndarray
    alpha_path: np.ndarray
    densities: np.ndarray  # shape (n_steps, n_grid)
    equilibria: list[EquilibriumResult]
    mass_error: float


def make_stretched_grid(
    x_min: float, x_max: float, n_grid: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create a log-spaced finite-volume grid (cell centers x, edges, widths dx)."""
    edges = np.geomspace(x_min, x_max, n_grid + 1)
    x = 0.5 * (edges[:-1] + edges[1:])
    dx = np.diff(edges)
    return x, edges, dx


def diffusion_and_derivative(
    x: np.ndarray, theta: float, sigma_w: float, sigma_c: float
) -> tuple[np.ndarray, np.ndarray]:
    """Compute Ito diffusion D(x) = 0.5 * sigma(x)^2 and its derivative D'(x).

    Uses a smooth logistic transition across theta (width = 0.05 * theta) so D'(x)
    is well-defined for the PDE while matching additive worker / multiplicative capitalist noise.
    """
    width = max(0.05 * theta, 1e-3)
    z = np.clip((x - theta) / width, -40.0, 40.0)
    w_cap = 1.0 / (1.0 + np.exp(-z))
    dw_cap = w_cap * (1.0 - w_cap) / width

    d_w = 0.5 * (sigma_w**2)
    d_c = 0.5 * (sigma_c**2) * (x**2)
    dd_c = (sigma_c**2) * x

    D = (1.0 - w_cap) * d_w + w_cap * d_c
    dD = dw_cap * (d_c - d_w) + w_cap * dd_c
    return D, dD


def compute_drift(
    x: np.ndarray,
    eq: EquilibriumResult,
    fluid_params: FluidParams,
) -> np.ndarray:
    """Compute economic drift velocity v(x, t) from the current equilibrium."""
    savings = eq.demand.voluntary_savings + eq.demand.buffer
    # Workers get baseline mobility drift + any savings/buffer; capitalists get reinvestment
    base_drift = np.where(eq.is_capitalist, 0.0, fluid_params.mu_base)
    v = base_drift + savings - (fluid_params.delta + fluid_params.g_growth) * x
    return v


def build_fokker_planck_operator(
    x: np.ndarray,
    dx: np.ndarray,
    v: np.ndarray,
    D: np.ndarray,
    dD: np.ndarray,
):
    """Assemble sparse finite-volume Chang-Cooper operator L such that dg/dt = L @ g.

    Strictly conservative: column sums of (dx * L) are zero to machine precision,
    so d/dt (sum_i g_i dx_i) = 0 identically.
    """
    n = len(x)
    # Effective advection velocity in J = v_eff * g - D * dg/dx
    v_eff = v - dD

    # Interface values between cell i and i+1 (length n - 1)
    dx_face = x[1:] - x[:-1]
    v_face = 0.5 * (v_eff[:-1] + v_eff[1:])
    D_face = np.maximum(0.5 * (D[:-1] + D[1:]), _EPS)

    # Chang-Cooper interpolation weight delta_j in [0, 1]
    # Exact formula: delta(w) = 1 / (1 - exp(-w)) - 1 / w
    # Limits: w -> +inf => delta -> 1 (upwind from left); w -> -inf => delta -> 0 (upwind from right)
    w_peclet = v_face * dx_face / D_face
    small = np.abs(w_peclet) < 1e-4
    pos_big = w_peclet > 50.0
    neg_big = w_peclet < -50.0
    mid = (~small) & (~pos_big) & (~neg_big)

    delta_cc = np.empty_like(w_peclet)
    delta_cc[small] = 0.5 + w_peclet[small] / 12.0
    delta_cc[pos_big] = 1.0 - 1.0 / w_peclet[pos_big]
    delta_cc[neg_big] = -1.0 / w_peclet[neg_big]
    wm = w_peclet[mid]
    delta_cc[mid] = (1.0 / (-np.expm1(-wm))) - (1.0 / wm)
    delta_cc = np.clip(delta_cc, 0.0, 1.0)

    # Flux J_{i+1/2} = c_i * g_i - b_i * g_{i+1}
    # where J = v_face * ((1 - delta) * g_{i+1} + delta * g_i) - (D_face / dx_face) * (g_{i+1} - g_i)
    c_face = v_face * delta_cc + D_face / dx_face
    b_face = -v_face * (1.0 - delta_cc) + D_face / dx_face

    # Cell i equation: dg_i/dt = -(J_{i+1/2} - J_{i-1/2}) / dx_i
    main = np.zeros(n)
    upper = np.zeros(n - 1)
    lower = np.zeros(n - 1)

    # Outflow at i+1/2
    main[:-1] -= c_face / dx[:-1]
    upper[:] += b_face / dx[:-1]

    # Inflow at i-1/2
    lower[:] += c_face / dx[1:]
    main[1:] -= b_face / dx[1:]

    return diags([lower, main, upper], offsets=[-1, 0, 1], format="csc")


def solve_fluid_pde(
    prod_n: ProductionFunction,
    prod_l: ProductionFunction | None = None,
    alpha_0: float = 1.0,
    g_alpha: float = 0.02,
    t_max: float = 40.0,
    dt: float = 0.5,
    theta: float | None = 2.0,
    capitalist_share: float = 0.05,
    eq_params: EquilibriumParams | None = None,
    fluid_params: FluidParams | None = None,
    g_init: np.ndarray | None = None,
) -> FluidHistory:
    """Evolve the coupled Fokker-Planck PDE + two-class equilibrium over [0, t_max]."""
    if eq_params is None:
        eq_params = EquilibriumParams()
    if fluid_params is None:
        fluid_params = FluidParams()

    x, _, dx = make_stretched_grid(fluid_params.x_min, fluid_params.x_max, fluid_params.n_grid)

    if g_init is None:
        # Initial log-normal distribution concentrated around x = 1.0
        raw = np.exp(-0.5 * ((np.log(x) - 0.0) / 0.55) ** 2) / x
        g = raw * (fluid_params.total_pop / float(np.sum(raw * dx)))
    else:
        g = np.asarray(g_init, dtype=float).copy()
        g *= fluid_params.total_pop / float(np.sum(g * dx))

    n_steps = int(round(t_max / dt)) + 1
    t_grid = np.linspace(0.0, dt * (n_steps - 1), n_steps)
    alpha_path = alpha_0 * np.exp(g_alpha * t_grid)

    densities = np.zeros((n_steps, fluid_params.n_grid))
    equilibria: list[EquilibriumResult] = []
    ident = eye(fluid_params.n_grid, format="csc")
    max_mass_err = 0.0

    for step in range(n_steps):
        weights = g * dx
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
        densities[step] = g
        equilibria.append(eq)

        mass_err = abs(float(np.sum(weights)) - fluid_params.total_pop)
        max_mass_err = max(max_mass_err, mass_err)

        if step < n_steps - 1:
            v = compute_drift(x, eq, fluid_params)
            D, dD = diffusion_and_derivative(x, eq.theta, fluid_params.sigma_w, fluid_params.sigma_c)
            L = build_fokker_planck_operator(x, dx, v, D, dD)
            g = spsolve(ident - dt * L, g)
            g = np.maximum(g, 0.0)

    return FluidHistory(
        t=t_grid,
        x=x,
        dx=dx,
        alpha_path=alpha_path,
        densities=densities,
        equilibria=equilibria,
        mass_error=max_mass_err,
    )
