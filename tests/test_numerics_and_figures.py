"""Unit tests for log-resource RK4 integration, nullclines, separatrices, and basin areas."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

from cpr_exploration.cases import figure1_six_cases  # noqa: E402
from cpr_exploration.figure3 import (  # noqa: E402
    cooperation_nullcline,
    polygon_area,
    resource_nullcline,
    trace_separatrix,
)
from cpr_exploration.figure4 import exact_persistence_basin_area  # noqa: E402
from cpr_exploration.initial_conditions import generate_shared_initial_conditions  # noqa: E402
from cpr_exploration.model import Parameters, interior_equilibria, rhs  # noqa: E402
from cpr_exploration.numerics import integrate_log_resource_rk4, ode_trajectory  # noqa: E402


def test_log_resource_rk4_matches_solve_ivp_and_avoids_underflow() -> None:
    p = Parameters(T=0.5, c=0.1, d=1.5, eps=0.01)
    y0 = np.array([[0.5, 0.5], [1e-8, 0.5]], dtype=float)
    time, traj = integrate_log_resource_rk4(p, y0, t_end=60.0, dt=0.02, sample_dt=0.5)
    np.testing.assert_allclose(traj[0], y0, atol=1e-14)
    assert np.all(np.isfinite(traj))
    assert np.all((traj[:, :, 0] >= 0.0) & (traj[:, :, 0] <= 1.0))
    assert np.all((traj[:, :, 1] >= 0.0) & (traj[:, :, 1] <= 1.0))

    # Compare against adaptive SciPy solver on interior trajectory
    ref = ode_trajectory(p, time, y0[0])
    np.testing.assert_allclose(traj[:, 0, :], ref, atol=1e-5)

    # Ultra-low initial R near E_0 must grow exponentially (~e^{0.1*60}) without underflowing to 0
    assert traj[-1, 1, 0] > 1e-6


def test_shared_initial_conditions_reproducible_and_bounded() -> None:
    ic1 = generate_shared_initial_conditions(n_initial=50, seed=261242)
    ic2 = generate_shared_initial_conditions(n_initial=50, seed=261242)
    np.testing.assert_array_equal(ic1, ic2)
    assert ic1.shape == (50, 2)
    assert np.all((ic1 > 0.0) & (ic1 < 1.0))


def test_nullclines_and_all_benchmark_equilibria_residuals() -> None:
    for case in figure1_six_cases():
        p = case.parameters
        # Check cooperation nullcline dx/dt == 0 identically across [0, 1]
        r_vals = np.linspace(0.0, 1.0, 101)
        x_null = cooperation_nullcline(r_vals, p.eps)
        vf_x = rhs(0.0, np.column_stack((r_vals, x_null)), p)[:, 1]
        assert float(np.max(np.abs(vf_x))) < 1e-13

        # Check resource nullcline dR/dt == 0 identically
        r_r, x_r = resource_nullcline(p, n_points=50)
        vf_r = rhs(0.0, np.column_stack((r_r, x_r)), p)[:, 0]
        assert float(np.max(np.abs(vf_r))) < 1e-13

        # Check interior equilibria residual < 1e-12
        for eq in interior_equilibria(p):
            assert float(np.linalg.norm(rhs(0.0, eq, p))) < 1e-12


def test_separatrix_and_exact_basin_area_solver() -> None:
    # Benchmark Regime III (0.5, 2.0, T=0.5, eps=0.05)
    p3 = Parameters(T=0.5, c=0.5, d=2.0, eps=0.05)
    saddle = interior_equilibria(p3)[0]
    sep = trace_separatrix(p3, saddle, dt=0.01, max_steps=60000, n_samples=200)
    assert sep.shape == (200, 2)
    assert np.all((sep >= -1e-9) & (sep <= 1.0 + 1e-9))
    area_poly = polygon_area(np.vstack((sep, [[1.0, 1.0]])))
    area_fast = exact_persistence_basin_area(p3)
    assert abs(area_poly - area_fast) < 1e-3
    assert abs(area_fast - 0.478) < 0.005

    # Regime I -> basin = 1.0; supercritical Regime III -> basin = 0.0
    assert exact_persistence_basin_area(Parameters(0.5, 0.1, 1.5, 0.10)) == 1.0
    assert exact_persistence_basin_area(Parameters(0.5, 0.5, 2.0, 0.08)) == 0.0

    # Non-monotonic resilience peak in moderate Regime III' (0.5, 1.6) at T=0.5
    a_low = exact_persistence_basin_area(Parameters(0.5, 0.5, 1.6, 0.001))
    a_mid = exact_persistence_basin_area(Parameters(0.5, 0.5, 1.6, 0.060))
    assert a_mid > a_low + 0.05


if __name__ == "__main__":
    test_log_resource_rk4_matches_solve_ivp_and_avoids_underflow()
    test_shared_initial_conditions_reproducible_and_bounded()
    test_nullclines_and_all_benchmark_equilibria_residuals()
    test_separatrix_and_exact_basin_area_solver()
    print("test_numerics_and_figures.py: ALL PASSED")
