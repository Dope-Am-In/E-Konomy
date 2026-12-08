"""Unit tests for Layer S4: Fluid Fokker-Planck PDE, Monte Carlo, and PDE-MC duality."""

from __future__ import annotations

import numpy as np

from econ_model import (
    EquilibriumParams,
    FluidParams,
    TaskBased,
    cdf_l1_distance,
    run_monte_carlo,
    solve_fluid_pde,
    top_share,
    weighted_gini,
)


def test_fluid_pde_mass_conservation_and_positivity():
    prod = TaskBased(alpha_star=2.5, m=2.5)
    fp = FluidParams(x_min=0.05, x_max=30.0, n_grid=150, total_pop=1.0)
    hist = solve_fluid_pde(
        prod_n=prod,
        alpha_0=1.0,
        g_alpha=0.03,
        t_max=20.0,
        dt=1.0,
        theta=2.0,
        eq_params=EquilibriumParams(gamma=0.2),
        fluid_params=fp,
    )
    assert hist.mass_error < 1e-10
    assert np.all(hist.densities >= 0.0)
    # Check Walras's Law along the entire trajectory
    assert max(eq.walras_residual for eq in hist.equilibria) < 1e-5


def test_pde_and_monte_carlo_agree_closely():
    prod = TaskBased(alpha_star=2.5, m=2.5)
    fp = FluidParams(x_min=0.05, x_max=30.0, n_grid=160, sigma_w=0.12, sigma_c=0.20, delta=0.06)
    eq_p = EquilibriumParams(gamma=0.2)

    pde = solve_fluid_pde(
        prod_n=prod,
        alpha_0=1.0,
        g_alpha=0.02,
        t_max=15.0,
        dt=0.5,
        theta=2.0,
        eq_params=eq_p,
        fluid_params=fp,
    )
    mc = run_monte_carlo(
        prod_n=prod,
        n_agents=8_000,
        alpha_0=1.0,
        g_alpha=0.02,
        t_max=15.0,
        dt=0.5,
        substeps=5,
        theta=2.0,
        eq_params=eq_p,
        fluid_params=fp,
        seed=123,
    )

    ks_dist = cdf_l1_distance(pde.x, pde.densities[-1], pde.dx, mc.x_final)
    # CDFs of PDE and 8,000-agent Monte Carlo should match within ~5% KS distance
    assert ks_dist < 0.06

    # Macro aggregates (labor share, GDP) should also match closely
    assert abs(pde.equilibria[-1].labor_share - mc.equilibria[-1].labor_share) < 0.05


def test_diagnostics_gini_and_top_share():
    vals = np.array([1.0, 1.0, 1.0, 1.0, 100.0])
    w = np.ones(5)
    g = weighted_gini(vals, w)
    ts = top_share(vals, w, top_frac=0.20)
    assert 0.7 < g < 0.85
    assert np.isclose(ts, 100.0 / 104.0, rtol=1e-6)
