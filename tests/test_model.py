"""Unit tests for core CPR behavioral exploration equations, equilibria, and Jacobians."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

from cpr_exploration.model import (  # noqa: E402
    Parameters,
    benchmark_trigonometric_r,
    critical_threshold_and_rsn,
    interior_equilibria,
    jacobian,
    master_phi,
    rhs,
)


def test_critical_thresholds_across_regimes() -> None:
    eps_c1, r_sn1 = critical_threshold_and_rsn(0.3, 1.3)
    assert np.isclose(eps_c1, 1.0) and np.isclose(r_sn1, 0.2)

    eps_c2, r_sn2 = critical_threshold_and_rsn(0.5, 1.5)
    assert np.isclose(eps_c2, 0.2) and np.isclose(r_sn2, 0.0)

    eps_c3, r_sn3 = critical_threshold_and_rsn(0.5, 1.6)
    assert np.isclose(eps_c3, 0.119572, atol=1e-6)
    assert np.isclose(r_sn3, 0.096712, atol=1e-6)


def test_equilibria_residuals_and_jacobian_stability() -> None:
    # Regime I: unique stable interior equilibrium
    p1 = Parameters(T=1.0, c=0.3, d=1.3, eps=0.15)
    eq1 = interior_equilibria(p1)
    assert len(eq1) == 1
    assert np.max(np.abs(rhs(0.0, eq1[0], p1))) < 1e-12
    eigs1 = np.linalg.eigvals(jacobian(eq1[0], p1))
    assert np.all(np.real(eigs1) < 0.0)
    assert np.isclose(master_phi(eq1[0][0], p1.c, p1.d), p1.eps, atol=1e-12)

    # Regime II: closed-form trigonometric match
    p2 = Parameters(T=1.0, c=0.5, d=1.5, eps=0.10)
    eq2 = interior_equilibria(p2)
    assert len(eq2) == 1
    assert np.isclose(eq2[0][0], benchmark_trigonometric_r(0.10), atol=1e-12)
    assert np.max(np.abs(rhs(0.0, eq2[0], p2))) < 1e-12

    # Regime III: saddle + sink pair below eps_c, none above eps_c
    p3_sub = Parameters(T=1.0, c=0.5, d=1.6, eps=0.08)
    eq3 = interior_equilibria(p3_sub)
    assert len(eq3) == 2
    for pt in eq3:
        assert np.max(np.abs(rhs(0.0, pt, p3_sub))) < 1e-12
    assert np.linalg.det(jacobian(eq3[0], p3_sub)) < 0.0  # saddle E_-*
    assert np.linalg.det(jacobian(eq3[1], p3_sub)) > 0.0  # sink E_+*
    assert np.trace(jacobian(eq3[1], p3_sub)) < 0.0

    p3_sup = Parameters(T=1.0, c=0.5, d=1.6, eps=0.20)
    assert len(interior_equilibria(p3_sup)) == 0


if __name__ == "__main__":
    test_critical_thresholds_across_regimes()
    test_equilibria_residuals_and_jacobian_stability()
    print("test_model.py: ALL PASSED")
