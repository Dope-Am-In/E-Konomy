"""Papyrus Econ: Two-class heterogeneous-agent macroeconomic model."""

from .demand import DemandParams, DemandResult, compute_demand
from .diagnostics import cdf_l1_distance, pareto_tail_exponent, top_share, weighted_gini
from .equilibrium import EquilibriumParams, EquilibriumResult, solve_static_equilibrium
from .fluid_pde import FluidHistory, FluidParams, solve_fluid_pde
from .monte_carlo import MonteCarloHistory, run_monte_carlo
from .production import (
    CES,
    CobbDouglas,
    Leontief,
    LinearSubstitutes,
    ProductionFunction,
    TaskBased,
    get_production_function,
    list_production_functions,
)

__all__ = [
    "ProductionFunction",
    "CobbDouglas",
    "CES",
    "Leontief",
    "LinearSubstitutes",
    "TaskBased",
    "get_production_function",
    "list_production_functions",
    "DemandParams",
    "DemandResult",
    "compute_demand",
    "EquilibriumParams",
    "EquilibriumResult",
    "solve_static_equilibrium",
    "FluidParams",
    "FluidHistory",
    "solve_fluid_pde",
    "MonteCarloHistory",
    "run_monte_carlo",
    "weighted_gini",
    "top_share",
    "pareto_tail_exponent",
    "cdf_l1_distance",
]
