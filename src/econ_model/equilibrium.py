"""Layers S2 & S3: Static Two-Class General Equilibrium with Sraffian Coupling.

Closes the macroeconomy for a given population distribution (x, weights) and LAT alpha:
- Class partition via threshold `theta` (or fixed top-quantile `capitalist_share`)
- Wage closure:
    * "flexible": competitive market-clearing wage w* (full employment)
    * "sticky"  : wage floor w >= w_min (allows involuntary unemployment u >= 0)
- Sraffian input-output coupling `gamma >= 0`:
    * Luxury production requires `gamma` units of normal goods per unit of luxury output.
    * Supports symmetric technology (prod_n == prod_l) AND asymmetric automation
      (e.g., Baumol bottleneck where normal goods are harder to automate than luxuries).
- Accounting closure:
    * Numeraire p_n = 1.0.
    * Free entry across sectors equalizes profit per unit capital: pi_n/x = pi_l/x.
    * Total savings (voluntary + gap buffer) buy investment goods (normal-sector output),
      guaranteeing exact Walras's Law (zero accounting leaks).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.optimize import brentq

from .demand import DemandParams, DemandResult, compute_demand
from .production import ProductionFunction

_EPS = 1e-12


@dataclass(frozen=True)
class EquilibriumParams:
    """Parameters governing market clearing and Sraffian coupling."""

    gamma: float = 0.0  # Normal-good input per unit of luxury output
    wage_closure: Literal["flexible", "sticky"] = "flexible"
    w_min: float = 0.5  # Subsistence wage floor (used when wage_closure == "sticky")
    p_n: float = 1.0  # Numeraire price of normal goods
    demand: DemandParams = DemandParams()

    def __post_init__(self) -> None:
        if self.gamma < 0.0:
            raise ValueError("Sraffian coupling gamma must be >= 0.")
        if self.p_n <= 0.0:
            raise ValueError("Numeraire price p_n must be > 0.")


@dataclass
class EquilibriumResult:
    """Complete snapshot of two-class equilibrium at a given (alpha, distribution)."""

    alpha: float
    theta: float
    wage: float
    p_n: float
    p_lux: float
    employment_rate: float
    unemployment_rate: float
    mu_normal: float  # Share of capital allocated to normal-goods sector
    labor_share: float
    profit_share: float
    gdp: float  # Real value added (in normal-good numeraire units)
    Q_n_gross: float
    Q_n_cons: float
    Q_n_int: float
    Q_n_inv: float
    Q_lux: float
    worker_mass: float
    capitalist_mass: float
    mean_worker_income: float
    mean_capitalist_profit: float
    walras_residual: float
    incomes: np.ndarray
    is_capitalist: np.ndarray
    demand: DemandResult


def _solve_labor_market_for_sector_split(
    prod_n: ProductionFunction,
    prod_l: ProductionFunction,
    X_n: float,
    X_l: float,
    L_supply: float,
    alpha: float,
    p_n: float,
    p_lux_net: float,
    wage_closure: str,
    w_min: float,
) -> tuple[float, float, float, float]:
    """Find wage w and sectoral labor hires (K_n, K_l) given sectoral capital (X_n, X_l)."""

    def total_labor_demand(w: float) -> tuple[float, float, float]:
        k_n = float(prod_n.labor_demand(w, X_n, alpha, p=p_n)) if X_n > _EPS else 0.0
        k_l = float(prod_l.labor_demand(w, X_l, alpha, p=p_lux_net)) if X_l > _EPS else 0.0
        return k_n + k_l, k_n, k_l

    if L_supply <= _EPS or (X_n + X_l) <= _EPS:
        return max(w_min, _EPS), 0.0, 0.0, 1.0

    # Check if flexible market-clearing wage exists
    def excess_labor(w: float) -> float:
        ld, _, _ = total_labor_demand(w)
        return ld - L_supply

    # Bracket wage cleanly
    w_low = 1e-7
    w_high = 1.0
    while excess_labor(w_high) > 0.0 and w_high < 1e7:
        w_high *= 4.0

    if excess_labor(w_low) <= 0.0:
        # Even at near-zero wage, labor demand is below supply (e.g. Leontief kink or Linear eclipse)
        w_clear = w_low
    elif excess_labor(w_high) >= 0.0:
        w_clear = w_high
    else:
        w_clear = float(brentq(excess_labor, w_low, w_high, xtol=1e-10, rtol=1e-10, maxiter=200))

    if wage_closure == "sticky" and w_clear < w_min:
        w = w_min
        ld, k_n, k_l = total_labor_demand(w)
        if ld > L_supply:
            scale = L_supply / ld
            k_n *= scale
            k_l *= scale
            emp = 1.0
        else:
            emp = ld / L_supply
        return w, k_n, k_l, emp

    w = w_clear
    ld, k_n, k_l = total_labor_demand(w)
    emp = min(ld / L_supply, 1.0)
    if ld > L_supply and ld > _EPS:
        scale = L_supply / ld
        k_n *= scale
        k_l *= scale
    return w, k_n, k_l, emp


def _equalize_sector_profit_price(
    prod_n: ProductionFunction,
    prod_l: ProductionFunction,
    w: float,
    alpha: float,
    p_n: float,
    gamma: float,
) -> float:
    """Find luxury price p_lux such that profit per unit capital equalizes: pi_n(x=1) == pi_l(x=1)."""
    if prod_n == prod_l:
        return (1.0 + gamma) * p_n

    k_n1 = float(prod_n.labor_demand(w, 1.0, alpha, p=p_n))
    pi_n1 = float(prod_n.profit(k_n1, 1.0, alpha, w, p=p_n))

    def profit_diff(p_net: float) -> float:
        k_l1 = float(prod_l.labor_demand(w, 1.0, alpha, p=p_net))
        pi_l1 = float(prod_l.profit(k_l1, 1.0, alpha, w, p=p_net))
        return pi_l1 - pi_n1

    lo, hi = 1e-6, max(p_n * 2.0, 1.0)
    while profit_diff(hi) < 0.0 and hi < 1e6:
        hi *= 3.0
    while profit_diff(lo) > 0.0 and lo > 1e-10:
        lo *= 0.25

    if profit_diff(lo) * profit_diff(hi) > 0.0:
        p_net = p_n
    else:
        p_net = float(brentq(profit_diff, lo, hi, xtol=1e-10, rtol=1e-10, maxiter=200))

    return p_net + gamma * p_n


def solve_static_equilibrium(
    x: np.ndarray,
    weights: np.ndarray,
    alpha: float,
    prod_n: ProductionFunction,
    prod_l: ProductionFunction | None = None,
    theta: float | None = None,
    capitalist_share: float = 0.05,
    params: EquilibriumParams | None = None,
) -> EquilibriumResult:
    """Solve static two-class general equilibrium for a cross-section (x, weights).

    Parameters
    ----------
    x : np.ndarray
        Individual state / endowment values (positive).
    weights : np.ndarray
        Population mass at each point (sum(weights) = P).
    alpha : float
        Current LAT level.
    prod_n : ProductionFunction
        Production function for the normal-goods sector.
    prod_l : ProductionFunction | None
        Production function for the luxury-goods sector (defaults to `prod_n`).
    theta : float | None
        Explicit class cutoff. If None, computed as the (1 - capitalist_share) quantile of x.
    capitalist_share : float
        Used only if `theta is None`.
    params : EquilibriumParams | None
        Market-clearing, Sraffian coupling, and demand parameters.
    """
    if params is None:
        params = EquilibriumParams()
    if prod_l is None:
        prod_l = prod_n

    x_arr = np.asarray(x, dtype=float)
    wt = np.asarray(weights, dtype=float)
    total_pop = float(np.sum(wt))
    if total_pop <= _EPS:
        raise ValueError("Total population sum(weights) must be strictly positive.")

    if theta is None:
        order = np.argsort(x_arr)
        cdf = np.cumsum(wt[order]) / total_pop
        idx = int(np.searchsorted(cdf, 1.0 - capitalist_share))
        idx = min(max(idx, 0), len(x_arr) - 1)
        theta_val = float(x_arr[order[idx]])
    else:
        theta_val = float(theta)

    is_cap = x_arr >= theta_val
    # Ensure at least one worker and one capitalist if possible
    if not np.any(is_cap):
        is_cap[int(np.argmax(x_arr))] = True
    if np.all(is_cap):
        is_cap[int(np.argmin(x_arr))] = False

    L_supply = float(np.sum(wt[~is_cap]))
    X_total = float(np.sum(wt[is_cap] * x_arr[is_cap]))
    P_W = L_supply
    P_C = float(np.sum(wt[is_cap]))
    p_n = params.p_n
    gamma = params.gamma

    # Fixed-point iteration over (mu_normal, p_lux) to clear labor + normal + luxury markets
    mu = 0.5
    p_lux = (1.0 + gamma) * p_n
    w = 1.0
    k_n = 0.0
    k_l = 0.0
    emp = 1.0

    for _ in range(60):
        X_n = mu * X_total
        X_l = (1.0 - mu) * X_total
        p_lux_net = max(p_lux - gamma * p_n, _EPS)

        w, k_n, k_l, emp = _solve_labor_market_for_sector_split(
            prod_n=prod_n,
            prod_l=prod_l,
            X_n=X_n,
            X_l=X_l,
            L_supply=L_supply,
            alpha=alpha,
            p_n=p_n,
            p_lux_net=p_lux_net,
            wage_closure=params.wage_closure,
            w_min=params.w_min,
        )

        # Update free-entry luxury price
        p_lux_new = _equalize_sector_profit_price(prod_n, prod_l, w, alpha, p_n, gamma)
        p_lux_net_new = max(p_lux_new - gamma * p_n, _EPS)

        # Gross outputs
        Q_n_gross = float(prod_n.output(k_n, X_n, alpha)) if X_n > _EPS else 0.0
        Q_lux_gross = float(prod_l.output(k_l, X_l, alpha)) if X_l > _EPS else 0.0

        # Profit per unit capital (equalized across sectors in equilibrium)
        total_profit = p_n * Q_n_gross + p_lux_net_new * Q_lux_gross - w * (k_n + k_l)
        pi_per_x = total_profit / max(X_total, _EPS)

        # Individual incomes
        incomes = np.where(is_cap, np.maximum(pi_per_x * x_arr, 0.0), w * emp)

        # Demand
        dem = compute_demand(
            income=incomes,
            is_capitalist=is_cap,
            p_n=p_n,
            p_lux=p_lux_new,
            params=params.demand,
        )

        Q_n_cons = float(np.sum(wt * dem.q_n))
        Q_lux_dem = float(np.sum(wt * dem.q_lux))
        total_savings = float(np.sum(wt * (dem.voluntary_savings + dem.buffer)))
        Q_n_inv = total_savings / p_n
        Q_n_int = gamma * Q_lux_dem
        Q_n_needed = Q_n_cons + Q_n_inv + Q_n_int

        # Output per unit capital in each sector (used to compute required capital split mu)
        y_per_x_n = (Q_n_gross / X_n) if X_n > _EPS else float(
            prod_n.output(prod_n.labor_demand(w, 1.0, alpha, p=p_n), 1.0, alpha)
        )
        y_per_x_l = (Q_lux_gross / X_l) if X_l > _EPS else float(
            prod_l.output(prod_l.labor_demand(w, 1.0, alpha, p=p_lux_net_new), 1.0, alpha)
        )

        req_X_n = Q_n_needed / max(y_per_x_n, _EPS)
        req_X_l = Q_lux_dem / max(y_per_x_l, _EPS)
        mu_target = req_X_n / max(req_X_n + req_X_l, _EPS)
        mu_target = float(np.clip(mu_target, 0.0, 1.0))

        err = abs(mu_target - mu) + abs(p_lux_new - p_lux) / max(p_lux, _EPS)
        mu = 0.5 * mu + 0.5 * mu_target
        p_lux = 0.5 * p_lux + 0.5 * p_lux_new
        if err < 1e-9:
            break

    # Final consistent evaluation at converged (mu, p_lux)
    X_n = mu * X_total
    X_l = (1.0 - mu) * X_total
    p_lux_net = max(p_lux - gamma * p_n, _EPS)
    w, k_n, k_l, emp = _solve_labor_market_for_sector_split(
        prod_n=prod_n,
        prod_l=prod_l,
        X_n=X_n,
        X_l=X_l,
        L_supply=L_supply,
        alpha=alpha,
        p_n=p_n,
        p_lux_net=p_lux_net,
        wage_closure=params.wage_closure,
        w_min=params.w_min,
    )
    Q_n_gross = float(prod_n.output(k_n, X_n, alpha)) if X_n > _EPS else 0.0
    Q_lux_gross = float(prod_l.output(k_l, X_l, alpha)) if X_l > _EPS else 0.0
    total_wages = w * (k_n + k_l)
    gdp = p_n * Q_n_gross + p_lux_net * Q_lux_gross
    total_profit = gdp - total_wages
    pi_per_x = total_profit / max(X_total, _EPS)

    incomes = np.where(is_cap, np.maximum(pi_per_x * x_arr, 0.0), w * emp)
    dem = compute_demand(
        income=incomes,
        is_capitalist=is_cap,
        p_n=p_n,
        p_lux=p_lux,
        params=params.demand,
    )

    Q_n_cons = float(np.sum(wt * dem.q_n))
    Q_lux_dem = float(np.sum(wt * dem.q_lux))
    total_savings = float(np.sum(wt * (dem.voluntary_savings + dem.buffer)))
    Q_n_inv = total_savings / p_n
    Q_n_int = gamma * Q_lux_gross

    # Walras's Law residual: nominal value of final demand + investment - GDP
    final_expenditure = p_n * (Q_n_cons + Q_n_inv) + p_lux * Q_lux_dem
    walras_res = abs(final_expenditure - gdp) / max(gdp, _EPS)

    labor_share = total_wages / max(gdp, _EPS)
    profit_share = total_profit / max(gdp, _EPS)
    mean_w_inc = float(np.sum(wt[~is_cap] * incomes[~is_cap])) / max(P_W, _EPS)
    mean_c_prof = float(np.sum(wt[is_cap] * incomes[is_cap])) / max(P_C, _EPS)

    return EquilibriumResult(
        alpha=float(alpha),
        theta=theta_val,
        wage=float(w),
        p_n=float(p_n),
        p_lux=float(p_lux),
        employment_rate=float(emp),
        unemployment_rate=float(1.0 - emp),
        mu_normal=float(mu),
        labor_share=float(labor_share),
        profit_share=float(profit_share),
        gdp=float(gdp),
        Q_n_gross=float(Q_n_gross),
        Q_n_cons=float(Q_n_cons),
        Q_n_int=float(Q_n_int),
        Q_n_inv=float(Q_n_inv),
        Q_lux=float(Q_lux_gross),
        worker_mass=float(P_W),
        capitalist_mass=float(P_C),
        mean_worker_income=mean_w_inc,
        mean_capitalist_profit=mean_c_prof,
        walras_residual=float(walras_res),
        incomes=incomes,
        is_capitalist=is_cap,
        demand=dem,
    )
