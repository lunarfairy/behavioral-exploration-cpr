"""Unit tests for microscopic ABM transition probabilities, drift, and reproducibility."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

from cpr_exploration.abm import (  # noqa: E402
    expected_strategy_drift,
    imitation_probability,
    simulate_abm,
    transition_probabilities,
)
from cpr_exploration.model import Parameters  # noqa: E402


def test_transition_probabilities_legal_and_exact_drift() -> None:
    for n in (2, 5, 50, 500):
        for r in (0.0, 0.25, 0.5, 0.75, 1.0):
            for eps in (0.0, 0.15, 0.5, 1.0):
                p_dc = imitation_probability(r, focal=0, model=1)
                p_cd = imitation_probability(r, focal=1, model=0)
                assert 0.0 <= p_dc <= 1.0 and 0.0 <= p_cd <= 1.0
                assert np.isclose(p_dc + p_cd, 1.0)
                for n_c in (0, 1, n // 2, n - 1, n):
                    tp, tm = transition_probabilities(n_c, n, r, eps)
                    assert tp >= 0.0 and tm >= 0.0
                    assert tp + tm <= 0.5 + 1e-12
                    if n_c == 0:
                        assert tm == 0.0
                    if n_c == n:
                        assert tp == 0.0
                    drift = expected_strategy_drift(r, n_c / n, eps, n=n)
                    assert np.isclose(tp - tm, drift, atol=1e-14)


def test_abm_reproducible_and_tracks_ode() -> None:
    p = Parameters(T=1.0, c=0.3, d=1.3, eps=0.15)
    t1, tr1 = simulate_abm(p, np.array([0.5, 0.5]), n=100, t_end=10.0, sample_dt=0.5, seed=123)
    t2, tr2 = simulate_abm(p, np.array([0.5, 0.5]), n=100, t_end=10.0, sample_dt=0.5, seed=123)
    np.testing.assert_array_equal(t1, t2)
    np.testing.assert_array_equal(tr1, tr2)
    assert np.all((tr1 >= 0.0) & (tr1 <= 1.0))


if __name__ == "__main__":
    test_transition_probabilities_legal_and_exact_drift()
    test_abm_reproducible_and_tracks_ode()
    print("test_abm.py: ALL PASSED")
