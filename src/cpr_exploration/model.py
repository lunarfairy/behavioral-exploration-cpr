"""Core macroscopic model, master characteristic map, and equilibrium theory."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq, minimize_scalar


@dataclass(frozen=True)
class Parameters:
    """Dimensionless CPR behavioral exploration parameters.

    Notation mapping to Shi et al. (2027, Chaos, Solitons & Fractals):
        T -> a, c -> e_hat_C, d -> e_hat_D, eps -> new exploration rate.
    """

    T: float
    c: float
    d: float
    eps: float

    def __post_init__(self) -> None:
        if self.T <= 0.0:
            raise ValueError(f"T must be positive, got {self.T}")
        if not (0.0 < self.c < 1.0 < self.d):
            raise ValueError(f"Commons constraints require 0 < c < 1 < d, got c={self.c}, d={self.d}")
        if not (0.0 <= self.eps <= 1.0):
            raise ValueError(f"eps must lie in [0, 1], got {self.eps}")

    @property
    def delta(self) -> float:
        return self.d - self.c

    @property
    def e_mid(self) -> float:
        return 0.5 * (self.c + self.d)

    @property
    def r_mid(self) -> float:
        return 1.0 - self.e_mid

    @property
    def x_crit(self) -> float:
        return (self.d - 1.0) / self.delta

    @property
    def r_max(self) -> float:
        return min(0.5, 1.0 - self.c)


def extraction(x: np.ndarray | float, c: float, d: float) -> np.ndarray | float:
    return d - (d - c) * x


def rhs(t: float, y: np.ndarray, p: Parameters) -> np.ndarray:
    """Vector field F(R, x) for the coupled CPR-exploration ODE."""
    del t
    values = np.asarray(y, dtype=float)
    r, x = np.moveaxis(values, -1, 0)
    dr = p.T * r * (1.0 - r - extraction(x, p.c, p.d))
    dx = (1.0 - p.eps) * r * (1.0 - 2.0 * r) * x * (1.0 - x) + p.eps * (0.5 - x)
    return np.stack((dr, dx), axis=-1)


def jacobian(y: np.ndarray, p: Parameters) -> np.ndarray:
    """Exact 2x2 Jacobian matrix at state (R, x)."""
    r, x = float(y[0]), float(y[1])
    j11 = p.T * (1.0 - 2.0 * r - p.d + p.delta * x)
    j12 = p.T * p.delta * r
    j21 = (1.0 - p.eps) * (1.0 - 4.0 * r) * x * (1.0 - x)
    j22 = (1.0 - p.eps) * r * (1.0 - 2.0 * r) * (1.0 - 2.0 * x) - p.eps
    return np.array([[j11, j12], [j21, j22]], dtype=float)


def master_phi(r: np.ndarray | float, c: float, d: float) -> np.ndarray | float:
    """Exact master characteristic function eps = Phi(R) on admissible interval I."""
    r_mid = 1.0 - 0.5 * (c + d)
    omega = (r * (1.0 - 2.0 * r) * (r + d - 1.0) * (1.0 - c - r)) / (
        (d - c) * (r - r_mid)
    )
    return omega / (1.0 + omega)


def critical_threshold_and_rsn(c: float, d: float) -> tuple[float, float]:
    """Return (eps_c, R_SN) across Regimes I, II, and III."""
    e_mid = 0.5 * (c + d)
    if e_mid < 1.0 - 1e-12:
        return 1.0, 1.0 - e_mid
    if abs(e_mid - 1.0) <= 1e-12:
        return (1.0 - c) / (3.0 - c), 0.0
    r_max = min(0.5, 1.0 - c)
    res = minimize_scalar(
        lambda r: -float(master_phi(r, c, d)),
        bounds=(1e-12, r_max - 1e-12),
        method="bounded",
        options={"xatol": 1e-13},
    )
    return float(-res.fun), float(res.x)


def benchmark_trigonometric_r(eps: np.ndarray | float) -> np.ndarray | float:
    """Exact closed-form positive equilibrium R*(eps) at (c, d) = (0.5, 1.5)."""
    arg = np.clip((31.0 * eps - 4.0) / (4.0 * (1.0 - eps)), -1.0, 1.0)
    return (1.0 / 6.0) + (2.0 / 3.0) * np.cos((2.0 * np.pi - np.arccos(arg)) / 3.0)


def interior_equilibria(p: Parameters) -> list[np.ndarray]:
    """Return sorted list of positive-resource interior equilibria [R*, x*]."""
    if p.eps == 0.0:
        if p.c < 0.5:
            return [np.array([0.5, (p.d - 0.5) / p.delta], dtype=float)]
        return []
    if p.eps == 1.0:
        if p.r_mid > 0.0:
            return [np.array([p.r_mid, 0.5], dtype=float)]
        return []

    r_min = max(0.0, p.r_mid)
    r_max = p.r_max
    if r_min >= r_max:
        return []

    def f_null(r: float) -> float:
        x = (r + p.d - 1.0) / p.delta
        return (1.0 - p.eps) * r * (1.0 - 2.0 * r) * x * (1.0 - x) + p.eps * (0.5 - x)

    grid = np.linspace(r_min + 1e-10, r_max - 1e-10, 600)
    vals = np.array([f_null(float(r)) for r in grid])
    roots: list[float] = []
    for i in range(len(grid) - 1):
        if vals[i] * vals[i + 1] <= 0.0:
            root = brentq(f_null, float(grid[i]), float(grid[i + 1]), xtol=1e-14)
            if not roots or abs(root - roots[-1]) > 1e-7:
                roots.append(float(root))
    return [np.array([r, (r + p.d - 1.0) / p.delta], dtype=float) for r in roots]
