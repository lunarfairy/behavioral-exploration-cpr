"""Deterministic ODE integrators with exact divisibility and log-resource support."""
from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp

from .model import Parameters, extraction, rhs


def _bounded_state(y: np.ndarray) -> np.ndarray:
    bounded = np.asarray(y, dtype=float).copy()
    bounded[..., 0] = np.clip(bounded[..., 0], 0.0, 1.0)
    bounded[..., 1] = np.clip(bounded[..., 1], 0.0, 1.0)
    return bounded


def ode_trajectory(p: Parameters, time: np.ndarray, y0: np.ndarray) -> np.ndarray:
    """High-accuracy DOP853 trajectory matching cpr-updown conventions."""
    solution = solve_ivp(
        lambda t, y: rhs(t, y, p),
        (float(time[0]), float(time[-1])),
        np.asarray(y0, dtype=float),
        t_eval=time,
        rtol=1e-10,
        atol=1e-12,
        method="DOP853",
    )
    if not solution.success:
        raise RuntimeError(solution.message)
    return solution.y.T


def rk4_step(y: np.ndarray, dt: float, p: Parameters) -> np.ndarray:
    k1 = rhs(0.0, y, p)
    k2 = rhs(0.0, y + 0.5 * dt * k1, p)
    k3 = rhs(0.0, y + 0.5 * dt * k2, p)
    k4 = rhs(0.0, y + dt * k3, p)
    return _bounded_state(y + dt * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0)


def integrate_rk4(
    p: Parameters,
    y0: np.ndarray,
    t_end: float,
    dt: float = 0.02,
    sample_dt: float = 0.1,
) -> tuple[np.ndarray, np.ndarray]:
    """Fixed-step RK4 integrator for batches of initial conditions."""
    steps = int(round(t_end / dt))
    sample_every = int(round(sample_dt / dt))
    if not np.isclose(steps * dt, t_end):
        raise ValueError("t_end must be divisible by dt")
    if sample_every < 1 or not np.isclose(sample_every * dt, sample_dt):
        raise ValueError("sample_dt must be a positive multiple of dt")

    y = _bounded_state(np.asarray(y0, dtype=float))
    samples = [y.copy()]
    times = [0.0]
    for step in range(1, steps + 1):
        y = rk4_step(y, dt, p)
        if step % sample_every == 0:
            samples.append(y.copy())
            times.append(step * dt)
    return np.asarray(times), np.asarray(samples)


def integrate_log_resource_rk4(
    p: Parameters,
    y0: np.ndarray,
    t_end: float,
    dt: float = 0.02,
    sample_dt: float = 0.1,
) -> tuple[np.ndarray, np.ndarray]:
    """Integrate positive-resource states in u = ln(R) to prevent underflow at small eps."""
    initial = _bounded_state(np.asarray(y0, dtype=float))
    if np.any(initial[..., 0] <= 0.0):
        raise ValueError("log-resource integration requires strictly positive initial resource R0 > 0")

    steps = int(round(t_end / dt))
    sample_every = int(round(sample_dt / dt))
    if not np.isclose(steps * dt, t_end):
        raise ValueError("t_end must be divisible by dt")
    if sample_every < 1 or not np.isclose(sample_every * dt, sample_dt):
        raise ValueError("sample_dt must be a positive multiple of dt")

    state = initial.copy()
    state[..., 0] = np.log(initial[..., 0])

    def log_rhs(s: np.ndarray) -> np.ndarray:
        u, x = np.moveaxis(s, -1, 0)
        r = np.where(u > -700.0, np.exp(np.clip(u, -700.0, 0.0)), 0.0)
        du = p.T * (1.0 - r - extraction(x, p.c, p.d))
        dx = (1.0 - p.eps) * r * (1.0 - 2.0 * r) * x * (1.0 - x) + p.eps * (0.5 - x)
        return np.stack((du, dx), axis=-1)

    def from_log(s: np.ndarray) -> np.ndarray:
        out = s.copy()
        out[..., 0] = np.where(s[..., 0] > -700.0, np.exp(np.clip(s[..., 0], -700.0, 0.0)), 0.0)
        out[..., 1] = np.clip(out[..., 1], 0.0, 1.0)
        return out

    samples = [from_log(state)]
    times = [0.0]
    for step in range(1, steps + 1):
        k1 = log_rhs(state)
        k2 = log_rhs(state + 0.5 * dt * k1)
        k3 = log_rhs(state + 0.5 * dt * k2)
        k4 = log_rhs(state + dt * k3)
        state = state + dt * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0
        state[..., 0] = np.minimum(state[..., 0], 0.0)
        state[..., 1] = np.clip(state[..., 1], 0.0, 1.0)
        if step % sample_every == 0:
            samples.append(from_log(state))
            times.append(step * dt)
    return np.asarray(times), np.asarray(samples)
