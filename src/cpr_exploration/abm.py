"""Microscopic finite-population pairwise-imitation + autonomous-exploration ABM."""
from __future__ import annotations

import numpy as np

from .model import Parameters, extraction


ABM_METHOD = "well_mixed_exploration_euler_v1"


def imitation_probability(resource: float, focal: int, model: int) -> float:
    """Resource-weighted pairwise imitation probability q_{m <- n}(R).

    Aligned with Tu et al. (2025, Fundamental Research) & Shi et al. (2027, CSF):
        q_{m <- n}(R) = 1/2 + (w(R) / 2) * (U_n - U_m) / (e_D - e_C), w(R) = 2R - 1.
    """
    weight = resource * (1.0 - 2.0 * resource)
    probability = 0.5 + 0.5 * weight * (model - focal)
    if probability < -1e-12 or probability > 1.0 + 1e-12:
        raise ValueError(f"illegal imitation probability {probability} at R={resource}")
    return float(np.clip(probability, 0.0, 1.0))


def transition_probabilities(
    n_c: int, n: int, resource: float, eps: float
) -> tuple[float, float]:
    """Exact single-step birth/death probabilities (T+, T-) for N_C in {0..N}."""
    if n < 2:
        raise ValueError(f"Population size n must be >= 2, got {n}")
    if not (0 <= n_c <= n):
        raise ValueError(f"n_c={n_c} outside [0, {n}]")
    pair_prob = ((n - n_c) * n_c) / (n * (n - 1.0))
    p_dc = imitation_probability(resource, focal=0, model=1)
    p_cd = imitation_probability(resource, focal=1, model=0)
    t_plus = (1.0 - eps) * pair_prob * p_dc + 0.5 * eps * ((n - n_c) / n)
    t_minus = (1.0 - eps) * pair_prob * p_cd + 0.5 * eps * (n_c / n)
    if t_plus < -1e-12 or t_minus < -1e-12 or t_plus + t_minus > 1.0 + 1e-12:
        raise ValueError(f"illegal transition probabilities: T+={t_plus}, T-={t_minus}")
    return float(max(0.0, t_plus)), float(max(0.0, t_minus))


def expected_strategy_drift(resource: float, cooperation: float, eps: float, n: int | None = None) -> float:
    """Analytical microscopic drift a_N(x | R) (or thermodynamic limit if n is None)."""
    finite_factor = 1.0 if n is None else n / (n - 1.0)
    return (1.0 - eps) * finite_factor * resource * (1.0 - 2.0 * resource) * cooperation * (1.0 - cooperation) + eps * (0.5 - cooperation)


def _resource_euler(resource: float, cooperation: float, dt: float, p: Parameters) -> float:
    dr = p.T * resource * (1.0 - resource - float(extraction(cooperation, p.c, p.d)))
    return float(np.clip(resource + dt * dr, 0.0, 1.0))


def _strategy_event(n_c: int, n: int, resource: float, eps: float, rng: np.random.Generator) -> int:
    """Execute one asynchronous focal-agent update (imitation with 1-eps, exploration with eps)."""
    # Pick focal agent: cooperator with prob n_c / n, defector otherwise
    focal_is_c = rng.random() < (n_c / n)
    if rng.random() < eps:
        # Autonomous unbiased exploration: choose C or D with probability 1/2 each
        choose_c = rng.random() < 0.5
        if choose_c and not focal_is_c:
            return 1
        if (not choose_c) and focal_is_c:
            return -1
        return 0
    # Social imitation: pick distinct partner uniformly from remaining n - 1 agents
    if focal_is_c:
        partner_is_d = rng.random() < ((n - n_c) / (n - 1.0))
        if partner_is_d and rng.random() < imitation_probability(resource, focal=1, model=0):
            return -1
    else:
        partner_is_c = rng.random() < (n_c / (n - 1.0))
        if partner_is_c and rng.random() < imitation_probability(resource, focal=0, model=1):
            return 1
    return 0


def simulate_abm(
    p: Parameters,
    y0: np.ndarray,
    n: int = 500,
    t_end: float = 100.0,
    sample_dt: float = 0.1,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Run one asynchronous finite-population well-mixed ABM realization."""
    dt = 1.0 / n
    steps = int(round(t_end / dt))
    sample_every = int(round(sample_dt / dt))
    if not np.isclose(steps * dt, t_end):
        raise ValueError("t_end must be divisible by 1/n")
    if sample_every < 1 or not np.isclose(sample_every * dt, sample_dt):
        raise ValueError("sample_dt must be a positive multiple of 1/n")

    initial = np.asarray(y0, dtype=float)
    rng = np.random.default_rng(seed)
    n_c = int(round(initial[1] * n))
    resource = float(initial[0])

    n_samples = steps // sample_every + 1
    trajectory = np.empty((n_samples, 2), dtype=float)
    times = np.arange(n_samples, dtype=float) * sample_dt
    trajectory[0] = [resource, n_c / n]
    sample_index = 1

    for step in range(1, steps + 1):
        n_c += _strategy_event(n_c, n, resource, p.eps, rng)
        cooperation = n_c / n
        resource = _resource_euler(resource, cooperation, dt, p)
        if step % sample_every == 0:
            trajectory[sample_index] = [resource, cooperation]
            sample_index += 1
    return times, trajectory


def simulate_abm_ensemble(
    p: Parameters,
    y0: np.ndarray,
    n: int = 500,
    repeats: int = 50,
    t_end: float = 100.0,
    sample_dt: float = 0.1,
    seed: int = 0,
) -> dict[str, np.ndarray]:
    """Run an independent ABM ensemble using SeedSequence.spawn, matching cpr-updown."""
    children = np.random.SeedSequence(seed).spawn(repeats)
    run_seeds = np.array(
        [int(child.generate_state(1, dtype=np.uint32)[0]) for child in children],
        dtype=np.uint32,
    )
    runs = []
    times = None
    for run_seed in run_seeds:
        times, trajectory = simulate_abm(
            p=p,
            y0=y0,
            n=n,
            t_end=t_end,
            sample_dt=sample_dt,
            seed=int(run_seed),
        )
        runs.append(trajectory)
    stacked = np.asarray(runs)
    mean = stacked.mean(axis=0)
    se = stacked.std(axis=0, ddof=1) / np.sqrt(repeats) if repeats > 1 else np.zeros_like(mean)
    return {
        "time": np.asarray(times),
        "runs": stacked,
        "mean": mean,
        "run_seeds": run_seeds,
        "q_low": np.quantile(stacked, 0.025, axis=0),
        "q_high": np.quantile(stacked, 0.975, axis=0),
        "ci_low": mean - 1.96 * se,
        "ci_high": mean + 1.96 * se,
    }
