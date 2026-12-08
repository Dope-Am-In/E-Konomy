"""Layer S2: Hierarchical (non-homothetic) demand for Normal vs. Luxury baskets.

Implements:
- Normal-good regime (E <= p_n * q_n_max)
- Consumption gap / buffer regime (p_n * q_n_max < E < E_lux_min)
- Luxury-good regime (E >= E_lux_min) with toggleable eta in {0, 1}:
    eta = 0: strict class switch (luxury consumers buy only luxury goods)
    eta = 1: hierarchical satiation (luxury consumers buy q_n_max + luxury goods)

Exact budget identity holds for every agent:
    p_n * q_n + p_lux * q_lux + buffer + voluntary_savings == income
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

_EPS = 1e-12


@dataclass(frozen=True)
class DemandParams:
    """Parameters for hierarchical normal/luxury consumption."""

    q_n_max: float = 2.0
    E_lux_min: float = 3.5
    eta: float = 0.0
    s_w: float = 0.0
    s_c: float = 0.30
    gap_mode: Literal["buffer", "spillover"] = "buffer"

    def __post_init__(self) -> None:
        if self.q_n_max <= 0.0:
            raise ValueError("q_n_max must be strictly positive.")
        if self.E_lux_min <= 0.0:
            raise ValueError("E_lux_min must be strictly positive.")
        if not (0.0 <= self.eta <= 1.0):
            raise ValueError("eta must lie in [0, 1].")
        if not (0.0 <= self.s_w < 1.0) or not (0.0 <= self.s_c < 1.0):
            raise ValueError("Savings rates s_w, s_c must lie in [0, 1).")


@dataclass
class DemandResult:
    """Per-agent consumption, savings, and regime classification."""

    q_n: np.ndarray
    q_lux: np.ndarray
    buffer: np.ndarray
    voluntary_savings: np.ndarray
    regime: np.ndarray  # 0 = normal, 1 = gap, 2 = luxury


def compute_demand(
    income: np.ndarray,
    is_capitalist: np.ndarray,
    p_n: float = 1.0,
    p_lux: float = 1.0,
    params: DemandParams | None = None,
) -> DemandResult:
    """Compute vectorized hierarchical demand for a cross-section of agents."""
    if params is None:
        params = DemandParams()

    inc = np.maximum(np.asarray(income, dtype=float), 0.0)
    is_cap = np.asarray(is_capitalist, dtype=bool)

    s_rate = np.where(is_cap, params.s_c, params.s_w)
    vol_sav = s_rate * inc
    E = inc - vol_sav

    E_n_max = p_n * params.q_n_max
    E_lux_min = max(params.E_lux_min, E_n_max)

    in_normal = E <= E_n_max
    in_luxury = E >= E_lux_min
    in_gap = (~in_normal) & (~in_luxury)

    q_n = np.zeros_like(inc)
    q_lux = np.zeros_like(inc)
    buf = np.zeros_like(inc)
    regime = np.zeros(inc.shape, dtype=int)

    # 1. Normal regime
    q_n = np.where(in_normal, E / max(p_n, _EPS), q_n)

    # 2. Gap regime
    if params.gap_mode == "buffer":
        q_n = np.where(in_gap, params.q_n_max, q_n)
        buf = np.where(in_gap, E - E_n_max, buf)
    else:
        # Spillover: excess expenditure buys additional normal goods
        q_n = np.where(in_gap, E / max(p_n, _EPS), q_n)
    regime = np.where(in_gap, 1, regime)

    # 3. Luxury regime
    q_n_lux = params.eta * params.q_n_max
    E_for_lux = np.maximum(E - params.eta * E_n_max, 0.0)
    q_n = np.where(in_luxury, q_n_lux, q_n)
    q_lux = np.where(in_luxury, E_for_lux / max(p_lux, _EPS), q_lux)
    regime = np.where(in_luxury, 2, regime)

    return DemandResult(
        q_n=q_n,
        q_lux=q_lux,
        buffer=buf,
        voluntary_savings=vol_sav,
        regime=regime,
    )
