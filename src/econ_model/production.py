"""Layer S1: Production functions with Labor-Augmenting / Eclipsing Technology (LAT).

Every production function implements a common interface:
    - output(k, x, alpha)       : Gross output Y(k, x, alpha)
    - mpl(k, x, alpha)          : Marginal product of labor dY/dk
    - mpx(k, x, alpha)          : Marginal product of capital/firm scale dY/dx
    - labor_share(k, x, alpha)  : Competitive labor share (k * MPL) / Y
    - labor_demand(w, x, alpha) : Optimal k* maximizing p * Y(k, x, alpha) - w * k
    - profit(k, x, alpha, w, p) : Firm profit p * Y - w * k

Notation:
    k     : Number of workers employed by a capital owner (k >= 0)
    x     : Capital owner's productive state / capital endowment (x > 0)
    alpha : Labor-Augmenting Technology (LAT) level (alpha > 0)
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, Type, Union

import numpy as np

ArrayLike = Union[float, np.ndarray]

_EPS = 1e-12


def _as_array(val: ArrayLike) -> np.ndarray:
    return np.asarray(val, dtype=float)


class ProductionFunction(ABC):
    """Abstract base class for Layer S1 production technologies."""

    name: str = "base"

    @abstractmethod
    def output(self, k: ArrayLike, x: ArrayLike, alpha: ArrayLike) -> np.ndarray:
        """Gross output Y(k, x, alpha)."""

    @abstractmethod
    def mpl(self, k: ArrayLike, x: ArrayLike, alpha: ArrayLike) -> np.ndarray:
        """Marginal product of labor dY/dk."""

    @abstractmethod
    def mpx(self, k: ArrayLike, x: ArrayLike, alpha: ArrayLike) -> np.ndarray:
        """Marginal product of capital/scale dY/dx."""

    @abstractmethod
    def labor_demand(
        self,
        w: ArrayLike,
        x: ArrayLike,
        alpha: ArrayLike,
        p: float = 1.0,
        k_max: float = 1e6,
    ) -> np.ndarray:
        """Profit-maximizing labor demand k* solving p * MPL(k*, x, alpha) = w."""

    def labor_share(self, k: ArrayLike, x: ArrayLike, alpha: ArrayLike) -> np.ndarray:
        """Competitive labor share (k * MPL) / Y."""
        k_arr = _as_array(k)
        y = self.output(k_arr, x, alpha)
        mpl_val = self.mpl(k_arr, x, alpha)
        return np.where(y > _EPS, (k_arr * mpl_val) / np.maximum(y, _EPS), 0.0)

    def profit(
        self,
        k: ArrayLike,
        x: ArrayLike,
        alpha: ArrayLike,
        w: ArrayLike,
        p: float = 1.0,
    ) -> np.ndarray:
        """Firm profit pi = p * Y(k, x, alpha) - w * k."""
        return p * self.output(k, x, alpha) - _as_array(w) * _as_array(k)


@dataclass(frozen=True)
class CobbDouglas(ProductionFunction):
    """Cobb-Douglas baseline (sigma = 1): Y = A0 * alpha^nu * x^(1 - beta) * k^beta.

    Purely augmenting baseline: labor share is locked at `beta` for all alpha.
    """

    A0: float = 1.0
    beta: float = 0.65
    nu: float = 0.5
    name: str = "cobb_douglas"

    def __post_init__(self) -> None:
        if not (0.0 < self.beta < 1.0):
            raise ValueError("beta must lie strictly in (0, 1).")

    def output(self, k: ArrayLike, x: ArrayLike, alpha: ArrayLike) -> np.ndarray:
        k_a = np.maximum(_as_array(k), 0.0)
        x_a = np.maximum(_as_array(x), _EPS)
        a_a = np.maximum(_as_array(alpha), _EPS)
        return self.A0 * (a_a**self.nu) * (x_a ** (1.0 - self.beta)) * (k_a**self.beta)

    def mpl(self, k: ArrayLike, x: ArrayLike, alpha: ArrayLike) -> np.ndarray:
        k_a = np.maximum(_as_array(k), _EPS)
        y = self.output(k_a, x, alpha)
        return self.beta * y / k_a

    def mpx(self, k: ArrayLike, x: ArrayLike, alpha: ArrayLike) -> np.ndarray:
        x_a = np.maximum(_as_array(x), _EPS)
        y = self.output(k, x_a, alpha)
        return (1.0 - self.beta) * y / x_a

    def labor_demand(
        self,
        w: ArrayLike,
        x: ArrayLike,
        alpha: ArrayLike,
        p: float = 1.0,
        k_max: float = 1e6,
    ) -> np.ndarray:
        w_a = np.maximum(_as_array(w), _EPS)
        x_a = np.maximum(_as_array(x), _EPS)
        a_a = np.maximum(_as_array(alpha), _EPS)
        ratio = (p * self.beta * self.A0 * (a_a**self.nu)) / w_a
        k_star = x_a * (ratio ** (1.0 / (1.0 - self.beta)))
        return np.clip(k_star, 0.0, k_max)


@dataclass(frozen=True)
class CES(ProductionFunction):
    """Constant Elasticity of Substitution (CES) production function:

        Y = A0 * alpha^nu * [omega * (alpha^lambda_x * x)^rho
                             + (1 - omega) * (alpha^lambda_k * k)^rho]^(1/rho)

    where rho = (sigma - 1) / sigma.
    - sigma > 1 (rho > 0): capital/LAT and labor are gross substitutes;
      capital-augmenting LAT (lambda_x > lambda_k) smoothly eclipses labor share.
    - sigma < 1 (rho < 0): gross complements; rising alpha raises labor share.
    """

    A0: float = 1.0
    sigma: float = 1.5
    omega: float = 0.35
    nu: float = 0.25
    lambda_x: float = 1.0
    lambda_k: float = 0.0
    name: str = "ces"

    def __post_init__(self) -> None:
        if self.sigma <= 0.0 or np.isclose(self.sigma, 1.0, atol=1e-6):
            raise ValueError("sigma must be > 0 and != 1 (use CobbDouglas for sigma=1).")
        if not (0.0 < self.omega < 1.0):
            raise ValueError("omega must lie strictly in (0, 1).")

    @property
    def rho(self) -> float:
        return (self.sigma - 1.0) / self.sigma

    def _core_z(
        self, k_a: np.ndarray, x_a: np.ndarray, a_a: np.ndarray
    ) -> np.ndarray:
        rho = self.rho
        cap_term = self.omega * ((a_a**self.lambda_x) * x_a) ** rho
        lab_term = (1.0 - self.omega) * ((a_a**self.lambda_k) * k_a) ** rho
        return cap_term + lab_term

    def output(self, k: ArrayLike, x: ArrayLike, alpha: ArrayLike) -> np.ndarray:
        k_a = np.maximum(_as_array(k), _EPS if self.rho < 0 else 0.0)
        x_a = np.maximum(_as_array(x), _EPS)
        a_a = np.maximum(_as_array(alpha), _EPS)
        z = self._core_z(k_a, x_a, a_a)
        return self.A0 * (a_a**self.nu) * (np.maximum(z, _EPS) ** (1.0 / self.rho))

    def mpl(self, k: ArrayLike, x: ArrayLike, alpha: ArrayLike) -> np.ndarray:
        k_a = np.maximum(_as_array(k), _EPS)
        x_a = np.maximum(_as_array(x), _EPS)
        a_a = np.maximum(_as_array(alpha), _EPS)
        rho = self.rho
        z = self._core_z(k_a, x_a, a_a)
        y = self.A0 * (a_a**self.nu) * (np.maximum(z, _EPS) ** (1.0 / rho))
        return (1.0 - self.omega) * (a_a ** (self.lambda_k * rho)) * (y / z) * (k_a ** (rho - 1.0))

    def mpx(self, k: ArrayLike, x: ArrayLike, alpha: ArrayLike) -> np.ndarray:
        k_a = np.maximum(_as_array(k), _EPS if self.rho < 0 else 0.0)
        x_a = np.maximum(_as_array(x), _EPS)
        a_a = np.maximum(_as_array(alpha), _EPS)
        rho = self.rho
        z = self._core_z(k_a, x_a, a_a)
        y = self.A0 * (a_a**self.nu) * (np.maximum(z, _EPS) ** (1.0 / rho))
        return self.omega * (a_a ** (self.lambda_x * rho)) * (y / z) * (x_a ** (rho - 1.0))

    def labor_demand(
        self,
        w: ArrayLike,
        x: ArrayLike,
        alpha: ArrayLike,
        p: float = 1.0,
        k_max: float = 1e6,
    ) -> np.ndarray:
        w_a = np.maximum(_as_array(w), _EPS)
        x_a = np.maximum(_as_array(x), _EPS)
        a_a = np.maximum(_as_array(alpha), _EPS)
        rho = self.rho
        tfp = self.A0 * (a_a**self.nu)
        # From p * MPL = w:
        # (Y/k) = [w / (p * (1-omega) * alpha^(lambda_k*rho) * tfp^rho)]^(1/(1-rho))
        c_over_tfp_rho = (
            w_a / (p * (1.0 - self.omega) * (a_a ** (self.lambda_k * rho)) * tfp)
        ) ** (rho / (1.0 - rho))
        rhs = c_over_tfp_rho - (1.0 - self.omega) * (a_a ** (self.lambda_k * rho))

        if rho > 0.0:
            # If rhs <= 0, wage is below asymptotic MPL(inf) => hits k_max
            valid = rhs > _EPS
            safe_rhs = np.where(valid, rhs, 1.0)
            k_star = (a_a**self.lambda_x) * x_a * ((self.omega / safe_rhs) ** (1.0 / rho))
            k_star = np.where(valid, k_star, k_max)
        else:
            # For rho < 0, MPL(0) is finite: p * tfp * (1-omega)^(1/rho) * alpha^lambda_k.
            # Wait: as k -> 0 with rho < 0, Y/k -> tfp * (1-omega)^(1/rho) * alpha^lambda_k.
            # If rhs <= 0, wage exceeds maximum possible MPL => k* = 0.
            valid = rhs > _EPS
            safe_rhs = np.where(valid, rhs, 1.0)
            k_star = (a_a**self.lambda_x) * x_a * ((self.omega / safe_rhs) ** (1.0 / rho))
            k_star = np.where(valid, k_star, 0.0)

        return np.clip(k_star, 0.0, k_max)


@dataclass(frozen=True)
class Leontief(ProductionFunction):
    """Leontief fixed-proportions production (sigma -> 0):

        Y = min(a0 * alpha^lambda_x * x, b0 * alpha^lambda_k * k)

    Represents extreme complementarity / hard human-labor bottlenecks.
    """

    a0: float = 2.0
    b0: float = 1.0
    lambda_x: float = 0.5
    lambda_k: float = 0.5
    name: str = "leontief"

    def output(self, k: ArrayLike, x: ArrayLike, alpha: ArrayLike) -> np.ndarray:
        k_a = np.maximum(_as_array(k), 0.0)
        x_a = np.maximum(_as_array(x), 0.0)
        a_a = np.maximum(_as_array(alpha), _EPS)
        cap_cap = self.a0 * (a_a**self.lambda_x) * x_a
        lab_cap = self.b0 * (a_a**self.lambda_k) * k_a
        return np.minimum(cap_cap, lab_cap)

    def mpl(self, k: ArrayLike, x: ArrayLike, alpha: ArrayLike) -> np.ndarray:
        k_a = np.maximum(_as_array(k), 0.0)
        x_a = np.maximum(_as_array(x), 0.0)
        a_a = np.maximum(_as_array(alpha), _EPS)
        cap_cap = self.a0 * (a_a**self.lambda_x) * x_a
        lab_cap = self.b0 * (a_a**self.lambda_k) * k_a
        # Left derivative at the kink; 0 when labor is in surplus
        return np.where(lab_cap <= cap_cap, self.b0 * (a_a**self.lambda_k), 0.0)

    def mpx(self, k: ArrayLike, x: ArrayLike, alpha: ArrayLike) -> np.ndarray:
        k_a = np.maximum(_as_array(k), 0.0)
        x_a = np.maximum(_as_array(x), 0.0)
        a_a = np.maximum(_as_array(alpha), _EPS)
        cap_cap = self.a0 * (a_a**self.lambda_x) * x_a
        lab_cap = self.b0 * (a_a**self.lambda_k) * k_a
        return np.where(cap_cap <= lab_cap, self.a0 * (a_a**self.lambda_x), 0.0)

    def labor_demand(
        self,
        w: ArrayLike,
        x: ArrayLike,
        alpha: ArrayLike,
        p: float = 1.0,
        k_max: float = 1e6,
    ) -> np.ndarray:
        w_a = _as_array(w)
        x_a = np.maximum(_as_array(x), 0.0)
        a_a = np.maximum(_as_array(alpha), _EPS)
        b_eff = self.b0 * (a_a**self.lambda_k)
        k_kink = (self.a0 * (a_a**self.lambda_x) * x_a) / np.maximum(b_eff, _EPS)
        k_star = np.where(p * b_eff >= w_a, k_kink, 0.0)
        return np.clip(k_star, 0.0, k_max)


@dataclass(frozen=True)
class LinearSubstitutes(ProductionFunction):
    """Linear / Perfect Substitutes production (sigma -> inf):

        Y = a0 * alpha^lambda_x * x + b0 * alpha^lambda_k * k

    Produces a knife-edge eclipse: labor demand drops discontinuously to zero
    whenever wage w exceeds p * b0 * alpha^lambda_k.
    """

    a0: float = 1.0
    b0: float = 1.0
    lambda_x: float = 1.2
    lambda_k: float = 0.2
    span_cap_per_x: float = 20.0
    name: str = "linear"

    def output(self, k: ArrayLike, x: ArrayLike, alpha: ArrayLike) -> np.ndarray:
        k_a = np.maximum(_as_array(k), 0.0)
        x_a = np.maximum(_as_array(x), 0.0)
        a_a = np.maximum(_as_array(alpha), _EPS)
        return self.a0 * (a_a**self.lambda_x) * x_a + self.b0 * (a_a**self.lambda_k) * k_a

    def mpl(self, k: ArrayLike, x: ArrayLike, alpha: ArrayLike) -> np.ndarray:
        a_a = np.maximum(_as_array(alpha), _EPS)
        # Broadcast to common shape of (k, x, alpha)
        shape = np.broadcast_shapes(
            np.shape(k), np.shape(x), np.shape(a_a)
        )
        return np.broadcast_to(self.b0 * (a_a**self.lambda_k), shape).copy()

    def mpx(self, k: ArrayLike, x: ArrayLike, alpha: ArrayLike) -> np.ndarray:
        a_a = np.maximum(_as_array(alpha), _EPS)
        shape = np.broadcast_shapes(
            np.shape(k), np.shape(x), np.shape(a_a)
        )
        return np.broadcast_to(self.a0 * (a_a**self.lambda_x), shape).copy()

    def labor_demand(
        self,
        w: ArrayLike,
        x: ArrayLike,
        alpha: ArrayLike,
        p: float = 1.0,
        k_max: float = 1e6,
    ) -> np.ndarray:
        w_a = _as_array(w)
        x_a = np.maximum(_as_array(x), 0.0)
        a_a = np.maximum(_as_array(alpha), _EPS)
        b_eff = self.b0 * (a_a**self.lambda_k)
        cap = np.minimum(self.span_cap_per_x * x_a, k_max)
        return np.where(p * b_eff > w_a, cap, 0.0)


@dataclass(frozen=True)
class TaskBased(ProductionFunction):
    """Acemoglu-Restrepo inspired Task-Based production (augmenting then eclipsing):

        Y = A0 * alpha^nu * [phi(alpha) * k^rho + (1 - phi(alpha)) * (alpha * x)^rho]^(1/rho)
        phi(alpha) = phi0 / (1 + (alpha / alpha_star)^m)

    - For alpha < alpha_star: phi(alpha) stays near phi0 while A0 * alpha^nu rises,
      so MPL increases with alpha (labor-augmenting regime).
    - For alpha > alpha_star: human task share phi(alpha) decays, so MPL peaks and
      declines (labor-eclipsing regime) while total output Y keeps growing.
    """

    A0: float = 1.0
    nu: float = 0.65
    sigma: float = 1.4
    phi0: float = 0.70
    alpha_star: float = 2.5
    m: float = 2.5
    name: str = "task_based"

    def __post_init__(self) -> None:
        if self.sigma <= 0.0 or np.isclose(self.sigma, 1.0, atol=1e-6):
            raise ValueError("sigma must be > 0 and != 1.")
        if not (0.0 < self.phi0 < 1.0):
            raise ValueError("phi0 must lie strictly in (0, 1).")
        if self.alpha_star <= 0.0 or self.m <= 0.0:
            raise ValueError("alpha_star and m must be strictly positive.")

    @property
    def rho(self) -> float:
        return (self.sigma - 1.0) / self.sigma

    def task_share(self, alpha: ArrayLike) -> np.ndarray:
        """Fraction of tasks performed by human labor, phi(alpha)."""
        a_a = np.maximum(_as_array(alpha), _EPS)
        return self.phi0 / (1.0 + (a_a / self.alpha_star) ** self.m)

    def _core_z(
        self, k_a: np.ndarray, x_a: np.ndarray, a_a: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        phi = self.task_share(a_a)
        rho = self.rho
        z = phi * (k_a**rho) + (1.0 - phi) * ((a_a * x_a) ** rho)
        return z, phi

    def output(self, k: ArrayLike, x: ArrayLike, alpha: ArrayLike) -> np.ndarray:
        k_a = np.maximum(_as_array(k), _EPS if self.rho < 0 else 0.0)
        x_a = np.maximum(_as_array(x), _EPS)
        a_a = np.maximum(_as_array(alpha), _EPS)
        z, _ = self._core_z(k_a, x_a, a_a)
        return self.A0 * (a_a**self.nu) * (np.maximum(z, _EPS) ** (1.0 / self.rho))

    def mpl(self, k: ArrayLike, x: ArrayLike, alpha: ArrayLike) -> np.ndarray:
        k_a = np.maximum(_as_array(k), _EPS)
        x_a = np.maximum(_as_array(x), _EPS)
        a_a = np.maximum(_as_array(alpha), _EPS)
        rho = self.rho
        z, phi = self._core_z(k_a, x_a, a_a)
        y = self.A0 * (a_a**self.nu) * (np.maximum(z, _EPS) ** (1.0 / rho))
        return phi * (y / z) * (k_a ** (rho - 1.0))

    def mpx(self, k: ArrayLike, x: ArrayLike, alpha: ArrayLike) -> np.ndarray:
        k_a = np.maximum(_as_array(k), _EPS if self.rho < 0 else 0.0)
        x_a = np.maximum(_as_array(x), _EPS)
        a_a = np.maximum(_as_array(alpha), _EPS)
        rho = self.rho
        z, phi = self._core_z(k_a, x_a, a_a)
        y = self.A0 * (a_a**self.nu) * (np.maximum(z, _EPS) ** (1.0 / rho))
        return (1.0 - phi) * (a_a**rho) * (y / z) * (x_a ** (rho - 1.0))

    def labor_demand(
        self,
        w: ArrayLike,
        x: ArrayLike,
        alpha: ArrayLike,
        p: float = 1.0,
        k_max: float = 1e6,
    ) -> np.ndarray:
        w_a = np.maximum(_as_array(w), _EPS)
        x_a = np.maximum(_as_array(x), _EPS)
        a_a = np.maximum(_as_array(alpha), _EPS)
        rho = self.rho
        phi = self.task_share(a_a)
        tfp = self.A0 * (a_a**self.nu)
        c_over_tfp_rho = (w_a / (p * phi * tfp)) ** (rho / (1.0 - rho))
        rhs = c_over_tfp_rho - phi

        if rho > 0.0:
            valid = rhs > _EPS
            safe_rhs = np.where(valid, rhs, 1.0)
            k_star = a_a * x_a * (((1.0 - phi) / safe_rhs) ** (1.0 / rho))
            k_star = np.where(valid, k_star, k_max)
        else:
            valid = rhs > _EPS
            safe_rhs = np.where(valid, rhs, 1.0)
            k_star = a_a * x_a * (((1.0 - phi) / safe_rhs) ** (1.0 / rho))
            k_star = np.where(valid, k_star, 0.0)

        return np.clip(k_star, 0.0, k_max)


_REGISTRY: Dict[str, Type[ProductionFunction]] = {
    "cobb_douglas": CobbDouglas,
    "ces": CES,
    "leontief": Leontief,
    "linear": LinearSubstitutes,
    "task_based": TaskBased,
}


def list_production_functions() -> list[str]:
    """Return the canonical names of all 5 Layer S1 production functions."""
    return list(_REGISTRY.keys())


def get_production_function(name: str, **kwargs: float) -> ProductionFunction:
    """Instantiate a production function by registry name."""
    key = name.lower().strip()
    if key not in _REGISTRY:
        raise KeyError(
            f"Unknown production function '{name}'. Available: {list(_REGISTRY.keys())}"
        )
    return _REGISTRY[key](**kwargs)
