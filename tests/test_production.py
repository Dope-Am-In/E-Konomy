"""Unit tests for Layer S1 production functions.

Verifies:
1. Analytical MPL and MPX match central finite differences for all smooth functions.
2. Euler's theorem for constant returns to scale (k * MPL + x * MPX == Y).
3. Optimal labor_demand satisfies p * MPL(k*, x, alpha) == w at interior solutions.
4. Qualitative economic properties:
   - Cobb-Douglas keeps labor share constant across alpha.
   - CES (sigma > 1, lambda_x > lambda_k) reduces labor share as alpha rises.
   - TaskBased exhibits a true augmenting-then-eclipsing hump in MPL(alpha)
     while total output Y(alpha) remains monotonically increasing.
"""

from __future__ import annotations

import numpy as np
import pytest

from econ_model.production import (
    CES,
    CobbDouglas,
    Leontief,
    LinearSubstitutes,
    TaskBased,
    get_production_function,
    list_production_functions,
)


SMOOTH_FUNCTIONS = [
    CobbDouglas(),
    CES(sigma=1.5),
    CES(sigma=0.6),
    LinearSubstitutes(),
    TaskBased(),
]


@pytest.mark.parametrize("fn", SMOOTH_FUNCTIONS, ids=lambda f: f"{f.name}_{getattr(f, 'sigma', '')}")
def test_analytical_derivatives_match_finite_differences(fn):
    k = np.array([1.0, 5.0, 19.0])
    x = np.array([1.0, 2.5, 4.0])
    alpha = np.array([0.8, 2.0, 5.0])
    h = 1e-6

    mpl_num = (fn.output(k + h, x, alpha) - fn.output(k - h, x, alpha)) / (2 * h)
    mpx_num = (fn.output(k, x + h, alpha) - fn.output(k, x - h, alpha)) / (2 * h)

    np.testing.assert_allclose(fn.mpl(k, x, alpha), mpl_num, rtol=1e-5, atol=1e-7)
    np.testing.assert_allclose(fn.mpx(k, x, alpha), mpx_num, rtol=1e-5, atol=1e-7)


@pytest.mark.parametrize("fn", SMOOTH_FUNCTIONS, ids=lambda f: f"{f.name}_{getattr(f, 'sigma', '')}")
def test_euler_constant_returns_to_scale(fn):
    k = np.array([2.0, 10.0, 25.0])
    x = np.array([1.0, 3.0, 2.0])
    alpha = 2.0
    lhs = k * fn.mpl(k, x, alpha) + x * fn.mpx(k, x, alpha)
    rhs = fn.output(k, x, alpha)
    np.testing.assert_allclose(lhs, rhs, rtol=1e-10)


@pytest.mark.parametrize(
    "fn",
    [CobbDouglas(), CES(sigma=1.5), CES(sigma=0.6), TaskBased()],
    ids=lambda f: f"{f.name}_{getattr(f, 'sigma', '')}",
)
def test_labor_demand_foc(fn):
    x = np.array([1.0, 2.0, 5.0])
    alpha = 2.0
    # Choose wages strictly inside interior range by evaluating MPL at k=10*x
    k_target = 10.0 * x
    w = fn.mpl(k_target, x, alpha)
    k_star = fn.labor_demand(w, x, alpha, p=1.0)
    np.testing.assert_allclose(k_star, k_target, rtol=1e-7)


def test_cobb_douglas_constant_labor_share():
    cd = CobbDouglas(beta=0.65)
    alphas = np.linspace(0.5, 10.0, 20)
    shares = cd.labor_share(k=19.0, x=1.0, alpha=alphas)
    np.testing.assert_allclose(shares, 0.65, rtol=1e-12)


def test_ces_substitutes_eclipses_labor_share():
    ces = CES(sigma=1.6, lambda_x=1.0, lambda_k=0.0)
    alphas = np.linspace(0.5, 10.0, 30)
    shares = ces.labor_share(k=19.0, x=1.0, alpha=alphas)
    # Strictly decreasing as capital-augmenting alpha rises with sigma > 1
    assert np.all(np.diff(shares) < 0.0)


def test_leontief_kink_and_demand():
    leo = Leontief(a0=2.0, b0=1.0, lambda_x=0.5, lambda_k=0.5)
    # Kink at k = 2 * x
    assert np.isclose(leo.output(1.0, 1.0, 1.0), 1.0)
    assert np.isclose(leo.output(5.0, 1.0, 1.0), 2.0)
    assert np.isclose(leo.labor_demand(w=0.5, x=1.0, alpha=1.0), 2.0)
    assert np.isclose(leo.labor_demand(w=2.0, x=1.0, alpha=1.0), 0.0)


def test_linear_knife_edge_eclipse():
    lin = LinearSubstitutes(a0=1.0, b0=1.0, lambda_x=1.2, lambda_k=0.2, span_cap_per_x=15.0)
    assert np.isclose(lin.labor_demand(w=0.5, x=2.0, alpha=1.0), 30.0)
    assert np.isclose(lin.labor_demand(w=1.5, x=2.0, alpha=1.0), 0.0)


def test_task_based_augmenting_then_eclipsing_hump():
    tb = TaskBased(A0=1.0, nu=0.65, sigma=1.4, phi0=0.70, alpha_star=2.5, m=2.5)
    alphas = np.linspace(0.2, 12.0, 200)
    mpl_vals = tb.mpl(k=19.0, x=1.0, alpha=alphas)
    y_vals = tb.output(k=19.0, x=1.0, alpha=alphas)

    peak_idx = int(np.argmax(mpl_vals))
    # Peak must be strictly interior (rises first, then falls)
    assert 5 < peak_idx < len(alphas) - 5
    # Output continues to grow monotonically even as MPL falls
    assert np.all(np.diff(y_vals) > 0.0)


def test_registry():
    names = list_production_functions()
    assert set(names) == {"cobb_douglas", "ces", "leontief", "linear", "task_based"}
    for name in names:
        fn = get_production_function(name)
        assert fn.name == name
