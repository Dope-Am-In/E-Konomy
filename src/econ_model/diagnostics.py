"""Diagnostics: inequality metrics (Gini, Top-k% share, Pareto tail), Wasserstein PDE-MC distance."""

from __future__ import annotations

import numpy as np

_EPS = 1e-12


def weighted_gini(values: np.ndarray, weights: np.ndarray) -> float:
    """Compute exact weighted Gini coefficient in [0, 1]."""
    v = np.maximum(np.asarray(values, dtype=float), 0.0)
    w = np.maximum(np.asarray(weights, dtype=float), 0.0)
    order = np.argsort(v)
    v = v[order]
    w = w[order]
    tot_w = float(np.sum(w))
    tot_vw = float(np.sum(v * w))
    if tot_w <= _EPS or tot_vw <= _EPS:
        return 0.0
    cum_w = np.cumsum(w) / tot_w
    cum_vw = np.cumsum(v * w) / tot_vw
    # Trapezoidal area under Lorenz curve
    cum_w_pad = np.concatenate(([0.0], cum_w))
    cum_vw_pad = np.concatenate(([0.0], cum_vw))
    lorenz_area = float(np.trapezoid(cum_vw_pad, cum_w_pad))
    return float(np.clip(1.0 - 2.0 * lorenz_area, 0.0, 1.0))


def top_share(values: np.ndarray, weights: np.ndarray, top_frac: float = 0.05) -> float:
    """Fraction of total value held by the top `top_frac` of population."""
    v = np.maximum(np.asarray(values, dtype=float), 0.0)
    w = np.maximum(np.asarray(weights, dtype=float), 0.0)
    order = np.argsort(v)
    v = v[order]
    w = w[order]
    tot_w = float(np.sum(w))
    tot_vw = float(np.sum(v * w))
    if tot_w <= _EPS or tot_vw <= _EPS:
        return 0.0
    cdf = np.cumsum(w) / tot_w
    cutoff = 1.0 - top_frac
    # Exact upper-tail share including fractional weight of the boundary cell
    cdf_prev = np.concatenate(([0.0], cdf[:-1]))
    overlap = np.clip(cdf - np.maximum(cdf_prev, cutoff), 0.0, None)
    return float(np.sum(v * overlap * tot_w) / tot_vw)


def pareto_tail_exponent(x: np.ndarray, x_min_tail: float) -> float:
    """Hill estimator for the Pareto tail exponent alpha_P: P(X > x) ~ x^(-alpha_P)."""
    tail = x[x >= x_min_tail]
    if len(tail) < 10:
        return float("nan")
    log_ratios = np.log(tail / x_min_tail)
    mean_log = float(np.mean(log_ratios))
    if mean_log <= _EPS:
        return float("nan")
    return 1.0 / mean_log


def cdf_l1_distance(
    x_grid: np.ndarray,
    g_pde: np.ndarray,
    dx_pde: np.ndarray,
    x_mc: np.ndarray,
) -> float:
    """Compute L1 distance (1-Wasserstein on normalized CDF) between PDE density and MC particles."""
    w_pde = g_pde * dx_pde
    w_pde = w_pde / max(float(np.sum(w_pde)), _EPS)
    cdf_pde = np.cumsum(w_pde)
    x_sorted = np.sort(x_mc)
    cdf_mc = np.searchsorted(x_sorted, x_grid, side="right") / max(len(x_sorted), 1)
    # Maximum Kolmogorov-Smirnov distance (scale-free in [0, 1])
    return float(np.max(np.abs(cdf_pde - cdf_mc)))
