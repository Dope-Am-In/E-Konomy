"""Unit tests for Layers S2 & S3: Hierarchical demand, equilibrium, and Sraffian coupling."""

from __future__ import annotations

import numpy as np
import pytest

from econ_model import (
    CES,
    CobbDouglas,
    DemandParams,
    EquilibriumParams,
    Leontief,
    LinearSubstitutes,
    TaskBased,
    compute_demand,
    solve_static_equilibrium,
)


def test_demand_budget_identity_and_regimes():
    incomes = np.array([0.5, 1.8, 2.5, 3.2, 5.0, 20.0])
    is_cap = np.array([False, False, False, False, True, True])
    params = DemandParams(q_n_max=2.0, E_lux_min=3.5, eta=0.0, s_w=0.0, s_c=0.25, gap_mode="buffer")
    p_n, p_lux = 1.0, 1.3

    res = compute_demand(incomes, is_cap, p_n=p_n, p_lux=p_lux, params=params)
    # Exact budget identity for every agent
    total_accounted = p_n * res.q_n + p_lux * res.q_lux + res.buffer + res.voluntary_savings
    np.testing.assert_allclose(total_accounted, incomes, rtol=1e-12)

    # Check regimes: 0.5, 1.8 -> normal; 2.5, 3.2 -> gap; 5.0*(0.75)=3.75, 20*(0.75)=15 -> luxury
    assert list(res.regime) == [0, 0, 1, 1, 2, 2]
    assert np.all(res.buffer[res.regime == 1] > 0.0)
    assert np.all(res.q_lux[res.regime == 2] > 0.0)


@pytest.mark.parametrize(
    "prod",
    [CobbDouglas(), CES(sigma=1.5), Leontief(), LinearSubstitutes(), TaskBased()],
    ids=lambda f: f.name,
)
def test_walras_law_holds_across_all_production_functions(prod):
    rng = np.random.default_rng(7)
    x = rng.lognormal(mean=0.0, sigma=0.6, size=500)
    w = np.full(500, 1.0 / 500)

    eq = solve_static_equilibrium(
        x=x,
        weights=w,
        alpha=2.0,
        prod_n=prod,
        capitalist_share=0.05,
        params=EquilibriumParams(gamma=0.25, wage_closure="flexible"),
    )
    assert eq.walras_residual < 1e-6
    assert np.isclose(eq.labor_share + eq.profit_share, 1.0, atol=1e-6)
    assert np.isclose(eq.p_lux, 1.25, atol=1e-6)


def test_sraffian_gamma_creates_normal_output_floor():
    rng = np.random.default_rng(12)
    x = rng.lognormal(mean=0.0, sigma=0.7, size=1000)
    w = np.full(1000, 1.0 / 1000)
    prod = TaskBased(alpha_star=2.0, m=3.0)

    eq_no_gamma = solve_static_equilibrium(
        x=x,
        weights=w,
        alpha=8.0,
        prod_n=prod,
        capitalist_share=0.05,
        params=EquilibriumParams(gamma=0.0),
    )
    eq_with_gamma = solve_static_equilibrium(
        x=x,
        weights=w,
        alpha=8.0,
        prod_n=prod,
        capitalist_share=0.05,
        params=EquilibriumParams(gamma=0.45),
    )
    # With gamma > 0, luxury production requires normal goods as intermediate inputs,
    # raising normal-sector gross output and capital share mu_normal.
    assert eq_with_gamma.Q_n_int > 0.0
    assert eq_with_gamma.Q_n_gross > eq_no_gamma.Q_n_gross
    assert eq_with_gamma.mu_normal > eq_no_gamma.mu_normal


def test_asymmetric_sraffian_bottleneck_props_up_wages():
    """When normal goods are harder to automate (alpha_star_n > alpha_star_l),
    Sraffian coupling gamma > 0 pulls labor demand into the normal sector and raises wages."""
    rng = np.random.default_rng(19)
    x = rng.lognormal(mean=0.0, sigma=0.6, size=800)
    w = np.full(800, 1.0 / 800)

    prod_n = TaskBased(alpha_star=5.0, m=2.5)  # Harder to automate
    prod_l = TaskBased(alpha_star=1.5, m=2.5)  # Easy to automate

    eq_g0 = solve_static_equilibrium(
        x=x, weights=w, alpha=4.0, prod_n=prod_n, prod_l=prod_l,
        params=EquilibriumParams(gamma=0.0),
    )
    eq_g4 = solve_static_equilibrium(
        x=x, weights=w, alpha=4.0, prod_n=prod_n, prod_l=prod_l,
        params=EquilibriumParams(gamma=0.45),
    )
    assert eq_g4.wage > eq_g0.wage
    assert eq_g4.walras_residual < 1e-4


def test_sticky_wage_floor_generates_unemployment_in_eclipse_regime():
    rng = np.random.default_rng(5)
    x = rng.lognormal(mean=0.0, sigma=0.6, size=600)
    w = np.full(600, 1.0 / 600)
    prod = TaskBased(alpha_star=2.0, m=3.5)

    eq_flex = solve_static_equilibrium(
        x=x, weights=w, alpha=10.0, prod_n=prod,
        params=EquilibriumParams(wage_closure="flexible"),
    )
    eq_sticky = solve_static_equilibrium(
        x=x, weights=w, alpha=10.0, prod_n=prod,
        params=EquilibriumParams(wage_closure="sticky", w_min=eq_flex.wage * 2.5),
    )
    assert eq_sticky.unemployment_rate > 0.05
    assert np.isclose(eq_sticky.wage, eq_flex.wage * 2.5, rtol=1e-6)
