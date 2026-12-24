"""Extended stochastic and network computational suite archived into
data/prl/prl_upgrades.npz and data/prl/prl_upgrades_summary.json:

  1. Exact 1D Canonical Airy Survival PDE (mean F(z) vs median F_{1/2}(z)) +
     exact 2D ODE finite-horizon deterministic limits eps_det(t_hor) +
     exact zero-parameter multi-horizon curves eps_c^eff(N; t_hor).
  2. Multi-horizon ZERO-PARAMETER verification of the cubic median crossover
     N*_{1/2}(t_hor) ~ t_hor^3 across t_hor in {150, 200, 300, 400} (vs N*_mean).
  3. Exact same-horizon deterministic survival S_inf(eps, T; t_hor=200, R>0.03)
     on the exact same 1000 uniform ICs as prl_finiteN_survival.npz, PLUS
     two-stage cooperative recovery drift decomposition (T=0.2 vs T=1.5), PLUS
     2D (eps, T) small-eps baseline & log-grid vs linear-area comparison.
  4. Full Kramers-wing extension (z = -2.0..-1.0 across N = 100..1600) and
     per-N relative residuals across the full collapse range z in [-1.6, 5.0].
  5. Paired-seed cutoff sensitivity (R_th in {0.03, 0.01, 0.001} on identical
     trajectories via C Kernel 6) + alt-IC sensitivity + exact ODE exit lag.
  6. Multiplicative ecological noise generality (sigma_R = 1.5, 3.0).
  7. Non-vanishing scarcity-protection kernels (Fermi beta_F=1.2 and shifted
     r0=0.05) solved via exact backward stable manifolds.
  8. Multi-realization ER ensemble (10 independent connected ER graphs per N)
     and 2D periodic square lattices (N = 100..2500) using C Kernel 7 to
     measure finite-horizon thresholds eps_50(N; t_hor=300), cross-graph SD/SE,
     longer-horizon mean collapse times, and direct active C-D link ratios
     eta_samp (degree-weighted) and eta_edge (unweighted) vs Bethe (k-2)/(k-1).
"""
from __future__ import annotations

import ctypes
import json
import os
from pathlib import Path
import time

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import solve_banded
from scipy.optimize import brentq

from .figure4 import exact_persistence_basin_area
from .model import Parameters, critical_threshold_and_rsn, jacobian, rhs
from .prl_experiments import (
    airy_universal_mfpt,
    build_2d_lattice_csr,
    build_er_graph_csr,
    exact_general_basin_area,
    exact_general_fold,
    load_c_lib,
    saddle_node_normal_form,
)


def load_extended_c_lib() -> ctypes.CDLL:
    lib = load_c_lib()
    c_dbl = ctypes.c_double
    c_int = ctypes.c_int
    c_u64 = ctypes.c_uint64
    p_dbl = ctypes.POINTER(ctypes.c_double)
    p_i32 = ctypes.POINTER(ctypes.c_int32)

    lib.network_mfpt.argtypes = [
        c_dbl, c_dbl, c_dbl, c_dbl, c_dbl,
        c_int, p_i32, p_i32,
        c_dbl, c_int, c_dbl, c_dbl,
        c_int, c_u64, c_int,
        p_dbl, p_i32, p_dbl, p_dbl,
    ]
    lib.network_mfpt.restype = None

    lib.wellmixed_mfpt_econoise.argtypes = [
        c_dbl, c_dbl, c_dbl, c_dbl, c_dbl, c_dbl,
        c_int, c_dbl, c_int, c_dbl, c_dbl,
        c_int, c_u64, c_int,
        p_dbl, p_i32,
    ]
    lib.wellmixed_mfpt_econoise.restype = None

    lib.wellmixed_mfpt_paired_cutoffs.argtypes = [
        c_dbl, c_dbl, c_dbl, c_dbl, c_dbl,
        c_int, c_dbl, c_int, c_dbl,
        c_dbl, c_dbl, c_dbl,
        c_int, c_u64, c_int,
        p_dbl, p_dbl, p_dbl,
        p_i32, p_i32, p_i32,
    ]
    lib.wellmixed_mfpt_paired_cutoffs.restype = None

    lib.network_mfpt_with_links.argtypes = [
        c_dbl, c_dbl, c_dbl, c_dbl, c_dbl,
        c_int, p_i32, p_i32,
        c_dbl, c_int, c_dbl, c_dbl,
        c_int, c_u64, c_int,
        p_dbl, p_i32,
        p_dbl, p_dbl, p_dbl, p_dbl, p_i32,
    ]
    lib.network_mfpt_with_links.restype = None
    return lib


# =========================================================================
# 1. Exact 1D Canonical Airy Survival PDE + Exact 2D ODE Horizon Limits
# =========================================================================
def solve_airy_survival_median(z_val: float, u_lim: float = 10.0, dt: float = 0.008) -> tuple[float, float]:
    """Solve dS/dt = (-z - u^2) dS/du + 0.5 d^2S/du^2 on [-u_lim, u_lim] via Crank-Nicolson.

    BCs: absorbing S(-u_lim, t) = 0; reflecting dS/du(u_lim, t) = 0; IC: S(u, 0) = 1.
    Includes exact z-dependent deterministic entry+exit tail outside [-u_lim, u_lim].
    """
    n_u = int(round(2.0 * u_lim / 0.01)) + 1
    u = np.linspace(-u_lim, u_lim, n_u)
    du = u[1] - u[0]
    M = n_u - 1
    u_int = u[1:]
    drift = -z_val - u_int ** 2

    a_sub = np.zeros(M, dtype=float)
    b_diag = np.zeros(M, dtype=float)
    c_sup = np.zeros(M, dtype=float)

    inv_du2 = 0.5 / (du * du)
    inv_2du = 0.5 / du
    a_sub[:-1] = inv_du2 - drift[:-1] * inv_2du
    b_diag[:-1] = -2.0 * inv_du2
    c_sup[:-1] = inv_du2 + drift[:-1] * inv_2du
    # Reflecting boundary at u = +u_lim
    a_sub[-1] = 2.0 * inv_du2
    b_diag[-1] = -2.0 * inv_du2
    c_sup[-1] = 0.0

    ab = np.zeros((3, M), dtype=float)
    ab[0, 1:] = -0.5 * dt * c_sup[:-1]
    ab[1, :] = 1.0 - 0.5 * dt * b_diag
    ab[2, :-1] = -0.5 * dt * a_sub[1:]

    S = np.ones(M, dtype=float)
    if z_val > 1e-12:
        tail = 2.0 * (0.5 * np.pi - np.arctan(u_lim / np.sqrt(z_val))) / np.sqrt(z_val)
    elif z_val < -1e-12:
        sq = np.sqrt(-z_val)
        tail = (1.0 / sq) * np.log((u_lim + sq) / (u_lim - sq))
    else:
        tail = 2.0 / u_lim

    mean_est = float(airy_universal_mfpt(z_val))
    t_max = max(40.0, min(650.0, 12.0 * mean_est))
    n_steps = int(np.ceil(t_max / dt))

    t = 0.0
    s_prev = 1.0
    mean_acc = 0.0
    t_med = np.nan

    for _ in range(n_steps):
        rhs_vec = (1.0 + 0.5 * dt * b_diag) * S
        rhs_vec[1:] += 0.5 * dt * a_sub[1:] * S[:-1]
        rhs_vec[:-1] += 0.5 * dt * c_sup[:-1] * S[1:]
        S = solve_banded((1, 1), ab, rhs_vec, overwrite_ab=False, overwrite_b=True)
        t += dt
        s_now = float(S[-1])
        mean_acc += 0.5 * (s_prev + s_now) * dt
        if np.isnan(t_med) and s_now <= 0.5:
            t_med = (t - dt) + dt * (s_prev - 0.5) / max(1e-15, s_prev - s_now)
        s_prev = s_now
        if s_now < 1e-6 and not np.isnan(t_med):
            break

    return float(mean_acc + tail), float(t_med + tail)


def exact_ode_horizon_eps(T: float, eC: float, eD: float, R0: float, x0: float, r_th: float, t_hor: float) -> float:
    """Exact 2D ODE control value eps_det(t_hor) solving R(t_hor) = r_th from (R0, x0)."""
    ec, _ = critical_threshold_and_rsn(eC, eD)

    def r_at_thor(eps: float) -> float:
        p = Parameters(T=T, c=eC, d=eD, eps=float(eps))
        sol = solve_ivp(
            lambda t, y: rhs(t, y, p),
            (0.0, t_hor),
            np.array([R0, x0], dtype=float),
            method="DOP853",
            rtol=1e-10,
            atol=1e-13,
        )
        return float(sol.y[0, -1]) - r_th

    return float(brentq(r_at_thor, ec + 1e-5, ec + 0.08, xtol=1e-10))


def compute_airy_median_theory(nf_iii: dict[str, float]) -> dict:
    t0 = time.time()
    z_med_grid = np.array([-1.2, -1.0, -0.8, -0.6, -0.4, -0.2, 0.0, 0.25, 0.5, 0.8, 1.2, 1.8, 2.5, 3.5, 5.0])
    mean_pde = np.empty_like(z_med_grid)
    med_pde = np.empty_like(z_med_grid)
    for idx, zv in enumerate(z_med_grid):
        dt_z = 0.015 if zv <= -0.8 else 0.008
        m_v, md_v = solve_airy_survival_median(float(zv), u_lim=10.0, dt=dt_z)
        mean_pde[idx] = m_v
        med_pde[idx] = md_v

    i0 = int(np.where(np.isclose(z_med_grid, 0.0))[0][0])
    f_mean_0_exact = nf_iii["F_airy_0"]
    f_mean_0_pde = float(mean_pde[i0])
    f_med_0 = float(med_pde[i0])

    horizons = np.array([150.0, 200.0, 300.0, 400.0], dtype=float)
    n_star_mean_h = (horizons / (nf_iii["lam_t_unit"] * f_mean_0_exact)) ** 3
    n_star_med_h = (horizons / (nf_iii["lam_t_unit"] * f_med_0)) ** 3
    eps_det_exact_h = np.array([exact_ode_horizon_eps(0.5, 0.5, 2.0, 0.40, 0.90, 0.01, float(h)) for h in horizons])
    eps_det_asym_h = nf_iii["eps_c"] + (nf_iii["C_ghost"] / horizons) ** 2

    # Exact zero-parameter theoretical curve eps_c^eff(N; t_hor=300)
    t_hor = 300.0
    N_curve = np.geomspace(80.0, 4200.0, 90)
    eps_eff_theory = np.empty_like(N_curve)
    for iN, Nv in enumerate(N_curve):
        target_f = t_hor / (nf_iii["lam_t_unit"] * (Nv ** (1.0 / 3.0)))
        z_sol = float(np.interp(np.log(target_f), np.log(med_pde)[::-1], z_med_grid[::-1]))
        eps_eff_theory[iN] = nf_iii["eps_c"] + z_sol * nf_iii["lam_eps_unit"] / (Nv ** (2.0 / 3.0))

    print(
        f"[Airy Median PDE] F_mean(0)={f_mean_0_pde:.5f} (exact {f_mean_0_exact:.5f}) | "
        f"F_med(0)={f_med_0:.5f} | N*_med(150,200,300,400)={np.round(n_star_med_h, 1)} | "
        f"eps_det_exact(300)={eps_det_exact_h[2]:.6f} vs asym={eps_det_asym_h[2]:.6f} [{time.time()-t0:.1f}s]",
        flush=True,
    )
    return {
        "z_med_grid": z_med_grid,
        "mean_pde": mean_pde,
        "med_pde": med_pde,
        "F_med_0": np.array([f_med_0]),
        "F_mean_0_pde": np.array([f_mean_0_pde]),
        "horizons": horizons,
        "N_star_mean_h": n_star_mean_h,
        "N_star_med_h": n_star_med_h,
        "eps_det_exact_h": eps_det_exact_h,
        "eps_det_asym_h": eps_det_asym_h,
        "N_curve": N_curve,
        "eps_eff_theory": eps_eff_theory,
    }


# =========================================================================
# 2. Multi-Horizon ZERO-PARAMETER Verification of N*_{1/2}(t_hor) ~ t_hor^3
# =========================================================================
def compute_multihorizon_cubic_verification(
    lib: ctypes.CDLL, nf_iii: dict[str, float], med_theory: dict, n_threads: int
) -> dict:
    """Measure P_coll(eps_c, N; t_hor) across 16 sizes N in [50, 4500] (1000 runs each)
    to independently extract empirical crossover N*_{1/2,emp}(t_hor) with bootstrap 95% CIs
    across 4 observation horizons t_hor in {150, 200, 300, 400}.
    """
    t0 = time.time()
    ec = nf_iii["eps_c"]
    horizons = med_theory["horizons"]
    Ns_mh = np.array(
        [50, 75, 100, 136, 175, 225, 322, 450, 634, 800, 1086, 1500, 2000, 2573, 3400, 4500],
        dtype=int,
    )
    n_runs = 1000
    t_max_run = float(horizons.max()) + 20.0

    # Record raw passage times (up to 420) for all 1000 trajectories at every N
    p_coll_mh = np.empty((len(horizons), len(Ns_mh)), dtype=float)
    p_coll_mh_se = np.empty_like(p_coll_mh)
    all_taus = np.empty((len(Ns_mh), n_runs), dtype=float)

    for iN, N in enumerate(Ns_mh):
        taus = np.empty(n_runs, dtype=np.float64)
        coll = np.empty(n_runs, dtype=np.int32)
        re_ = np.empty(n_runs, dtype=np.float64)
        xe_ = np.empty(n_runs, dtype=np.float64)
        lib.wellmixed_mfpt(
            0.5, 0.5, 2.0, float(ec), 0.5,
            int(N), 0.40, int(round(0.90 * N)), t_max_run, 0.01,
            n_runs, 980000 + iN * 100, n_threads,
            taus.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            coll.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            re_.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            xe_.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        all_taus[iN] = taus
        for ih, th in enumerate(horizons):
            frac = float(np.mean((coll == 1) & (taus <= th)))
            p_coll_mh[ih, iN] = frac
            p_coll_mh_se[ih, iN] = float(np.sqrt(frac * (1.0 - frac) / n_runs))

    # Extract empirical 50% crossover N*_{1/2,emp}(t_hor) via monotone log-N interpolation
    # Use JOINT multinomial trajectory-level resampling across the 5 mutually exclusive time bins
    # [0, 150], (150, 200], (200, 300], (300, 400], >400 at each N so within-trajectory correlation is preserved!
    def _extract_nstar(logN: np.ndarray, p_arr: np.ndarray) -> float:
        for k in range(len(p_arr) - 1):
            if p_arr[k] >= 0.5 >= p_arr[k + 1] and p_arr[k] > p_arr[k + 1]:
                frac = (p_arr[k] - 0.5) / (p_arr[k] - p_arr[k + 1])
                return float(np.exp(logN[k] + frac * (logN[k + 1] - logN[k])))
        return float("nan")

    logN = np.log(Ns_mh.astype(float))
    n_emp = np.array([_extract_nstar(logN, p_coll_mh[ih]) for ih in range(len(horizons))], dtype=float)
    rng_b = np.random.default_rng(202612)
    n_boot = 20000
    boot_mat = np.empty((len(horizons), n_boot), dtype=float)

    # Compute exact 5-bin probabilities per N from raw taus
    bin_probs = np.empty((len(Ns_mh), len(horizons) + 1), dtype=float)
    for iN in range(len(Ns_mh)):
        t_i = all_taus[iN]
        bin_probs[iN, 0] = np.mean(t_i <= horizons[0])
        for ih in range(1, len(horizons)):
            bin_probs[iN, ih] = np.mean((t_i > horizons[ih - 1]) & (t_i <= horizons[ih]))
        bin_probs[iN, len(horizons)] = np.mean(t_i > horizons[-1])
        bin_probs[iN] = np.maximum(0.0, bin_probs[iN])
        bin_probs[iN] /= bin_probs[iN].sum()

    # Jointly draw multinomial counts for all N and convert to cumulative probabilities across all 4 horizons
    cum_boot = np.empty((len(Ns_mh), len(horizons), n_boot), dtype=float)
    for iN in range(len(Ns_mh)):
        draws = rng_b.multinomial(n_runs, bin_probs[iN], size=n_boot).T  # (5, n_boot)
        cum_boot[iN] = np.cumsum(draws[:len(horizons)], axis=0) / float(n_runs)

    for b in range(n_boot):
        for ih in range(len(horizons)):
            boot_mat[ih, b] = _extract_nstar(logN, cum_boot[:, ih, b])

    n_emp_lo = np.array([float(np.percentile(boot_mat[ih, np.isfinite(boot_mat[ih])], 2.5)) for ih in range(len(horizons))])
    n_emp_hi = np.array([float(np.percentile(boot_mat[ih, np.isfinite(boot_mat[ih])], 97.5)) for ih in range(len(horizons))])

    # Empirical power-law slope of N*_{1/2,emp}(t_hor) vs t_hor (theory = 3.000!)
    slope_mh = float(np.polyfit(np.log(horizons), np.log(n_emp), 1)[0])
    valid_b = np.all(np.isfinite(boot_mat), axis=0)
    log_h = np.log(horizons)
    lh_c = log_h - log_h.mean()
    boot_slopes = (lh_c @ np.log(boot_mat[:, valid_b])) / float(np.dot(lh_c, lh_c))
    slope_ci = (float(np.percentile(boot_slopes, 2.5)), float(np.percentile(boot_slopes, 97.5)))

    # Direct high-precision simulation (4000 runs each) at the EXACT 8 integer prediction sizes!
    def _wilson_ci(k_cnt: int, n_tot: int, z_w: float = 1.959963984540054) -> tuple[float, float]:
        ph = k_cnt / float(n_tot)
        denom = 1.0 + z_w * z_w / n_tot
        center = (ph + z_w * z_w / (2.0 * n_tot)) / denom
        half = (z_w / denom) * np.sqrt(ph * (1.0 - ph) / n_tot + z_w * z_w / (4.0 * n_tot * n_tot))
        return float(center - half), float(center + half)

    exact_n_med = np.array([int(round(x)) for x in med_theory["N_star_med_h"]], dtype=int)
    exact_n_mean = np.array([int(round(x)) for x in med_theory["N_star_mean_h"]], dtype=int)
    n_runs_exact = 4000
    p_at_nmed = np.empty(len(horizons), dtype=float)
    p_at_nmed_ci = np.empty((len(horizons), 2), dtype=float)
    p_at_nmean = np.empty(len(horizons), dtype=float)
    p_at_nmean_ci = np.empty((len(horizons), 2), dtype=float)

    for ih, th in enumerate(horizons):
        for tag_i, (Nv, out_p, out_ci) in enumerate(((int(exact_n_med[ih]), p_at_nmed, p_at_nmed_ci), (int(exact_n_mean[ih]), p_at_nmean, p_at_nmean_ci))):
            taus_e = np.empty(n_runs_exact, dtype=np.float64)
            coll_e = np.empty(n_runs_exact, dtype=np.int32)
            re_ = np.empty(n_runs_exact, dtype=np.float64)
            xe_ = np.empty(n_runs_exact, dtype=np.float64)
            lib.wellmixed_mfpt(
                0.5, 0.5, 2.0, float(ec), 0.5,
                Nv, 0.40, int(round(0.90 * Nv)), float(th) + 5.0, 0.01,
                n_runs_exact, 985000 + ih * 100 + tag_i * 10, n_threads,
                taus_e.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                coll_e.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                re_.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                xe_.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            )
            k_c = int(np.sum((coll_e == 1) & (taus_e <= th)))
            out_p[ih] = k_c / float(n_runs_exact)
            out_ci[ih] = _wilson_ci(k_c, n_runs_exact)

    for ih, th in enumerate(horizons):
        print(
            f"[Multi-Horizon t_hor={th:3.0f}] N*_emp={n_emp[ih]:6.1f} [{n_emp_lo[ih]:6.1f}, {n_emp_hi[ih]:6.1f}] | "
            f"Exact N_med={exact_n_med[ih]:4d}: P={p_at_nmed[ih]*100:.2f}% [{p_at_nmed_ci[ih,0]*100:.2f},{p_at_nmed_ci[ih,1]*100:.2f}] | "
            f"Exact N_mean={exact_n_mean[ih]:4d}: P={p_at_nmean[ih]*100:.2f}% [{p_at_nmean_ci[ih,0]*100:.2f},{p_at_nmean_ci[ih,1]*100:.2f}]",
            flush=True,
        )
    print(
        f"[Joint-Bootstrap Cubic Fit] Empirical exponent = {slope_mh:.3f} (95% CI [{slope_ci[0]:.3f}, {slope_ci[1]:.3f}]) vs theory 3.000 [{time.time()-t0:.1f}s]",
        flush=True,
    )
    return {
        "mh_Ns": Ns_mh,
        "mh_horizons": horizons,
        "mh_p_coll": p_coll_mh,
        "mh_p_coll_se": p_coll_mh_se,
        "mh_N_emp": n_emp,
        "mh_N_emp_lo": n_emp_lo,
        "mh_N_emp_hi": n_emp_hi,
        "mh_exact_n_med": exact_n_med,
        "mh_exact_n_mean": exact_n_mean,
        "mh_p_at_nmed": p_at_nmed,
        "mh_p_at_nmed_ci": p_at_nmed_ci,
        "mh_p_at_nmean": p_at_nmean,
        "mh_p_at_nmean_ci": p_at_nmean_ci,
        "mh_slope": np.array([slope_mh, slope_ci[0], slope_ci[1]]),
    }


# =========================================================================
# 3. Same-Horizon Deterministic Survival S_inf(200) + Two-Stage Recovery
#    + 2D (eps, T) Baseline & Linear-Area Comparison
# =========================================================================
def compute_observable_separation_and_recovery(data_dir: Path) -> dict:
    t0 = time.time()
    fn = dict(np.load(data_dir / "prl_finiteN_survival.npz", allow_pickle=False))
    eps_vals = fn["eps_vals"]
    Ts = fn["Ts"]
    n_ic = int(fn["n_ic"][0])
    t_hor = float(fn["t_hor"][0])
    eC, eD = 0.5, 1.6
    delta = eD - eC

    # Exact same 1000 uniform ICs as prl_finiteN_survival.npz (seed=261299!)
    rng = np.random.default_rng(261299)
    init_R = rng.uniform(0.0, 1.0, size=n_ic)
    init_x = rng.uniform(0.0, 1.0, size=n_ic)

    # Vectorized RK4 (dt=0.05 -> 4000 steps to t=200) in direct (R, x) coordinates
    dt = 0.05
    n_steps = int(round(t_hor / dt))
    surv_det_200 = np.empty((len(Ts), len(eps_vals)), dtype=float)
    for iT, T in enumerate(Ts):
        for ie, eps in enumerate(eps_vals):
            r = init_R.copy()
            x = init_x.copy()
            for _ in range(n_steps):
                def d_rx(r_, x_):
                    dr = T * r_ * (1.0 - r_ - (eD - delta * x_))
                    dx = (1.0 - eps) * r_ * (1.0 - 2.0 * r_) * x_ * (1.0 - x_) + eps * (0.5 - x_)
                    return dr, dx

                k1r, k1x = d_rx(r, x)
                k2r, k2x = d_rx(np.clip(r + 0.5 * dt * k1r, 0.0, 1.0), np.clip(x + 0.5 * dt * k1x, 0.0, 1.0))
                k3r, k3x = d_rx(np.clip(r + 0.5 * dt * k2r, 0.0, 1.0), np.clip(x + 0.5 * dt * k2x, 0.0, 1.0))
                k4r, k4x = d_rx(np.clip(r + dt * k3r, 0.0, 1.0), np.clip(x + dt * k3x, 0.0, 1.0))
                r = np.clip(r + (dt / 6.0) * (k1r + 2.0 * k2r + 2.0 * k3r + k4r), 0.0, 1.0)
                x = np.clip(x + (dt / 6.0) * (k1x + 2.0 * k2x + 2.0 * k3x + k4x), 0.0, 1.0)
            surv_det_200[iT, ie] = float(np.mean(r > 0.03))
        print(
            f"[Same-horizon S_inf(200)] T={T:.1f}: S_inf(0)={surv_det_200[iT, 0]*100:.1f}%, "
            f"peak={surv_det_200[iT].max()*100:.1f}%, at eps=0.135 (>ec)={surv_det_200[iT, -1]*100:.1f}% "
            f"(vs S_100={fn['surv'][iT, 0, -1]*100:.1f}%)",
            flush=True,
        )

    # Two-stage cooperative recovery drift decomposition:
    # Single low-cooperation IC (R0=0.42, x0=0.05) in Regime III' (0.5, 1.6), eps=0.05:
    # Recovers at slow T=0.2, collapses at fast T=1.5!
    t_rec = np.linspace(0.0, 80.0, 801)
    y0_rec = np.array([0.42, 0.05], dtype=float)
    eps_rec = 0.05
    rec_out: dict[str, np.ndarray] = {"rec_t": t_rec, "rec_y0": y0_rec, "rec_eps": np.array([eps_rec])}
    for tag, Tv in (("slow", 0.2), ("fast", 1.5)):
        p = Parameters(T=Tv, c=0.5, d=1.6, eps=eps_rec)
        sol = solve_ivp(lambda t, y: rhs(t, y, p), (0.0, 80.0), y0_rec, t_eval=t_rec, method="DOP853", rtol=1e-10, atol=1e-13)
        R_t, x_t = sol.y[0], sol.y[1]
        d_exp = eps_rec * (0.5 - x_t)
        d_imi = (1.0 - eps_rec) * R_t * (1.0 - 2.0 * R_t) * x_t * (1.0 - x_t)
        rec_out[f"rec_{tag}_R"] = R_t
        rec_out[f"rec_{tag}_x"] = x_t
        rec_out[f"rec_{tag}_dexp"] = d_exp
        rec_out[f"rec_{tag}_dimi"] = d_imi
        print(
            f"[Two-stage recovery {tag:4s} T={Tv:.1f}] R(0)=0.42->R(80)={R_t[-1]:.4f}, "
            f"x(0)=0.05->x(80)={x_t[-1]:.4f}",
            flush=True,
        )

    # 2D (eps, T) basin grid using uniform Green's-theorem line-integral precision for both baselines & full 28x34 grid
    pe = dict(np.load(data_dir.parent / "figure4/figure4_panel_e_basin_IIIp.npz", allow_pickle=False))
    t_vals = pe["t_vals"]
    eps_grid_2a = pe["eps_vals"]
    ec_2a = float(pe["eps_c"][0])
    sub_m = eps_grid_2a < ec_2a
    eps_sub = eps_grid_2a[sub_m]
    lin_w, lin_dw = (lambda r: 2.0 * r - 1.0), (lambda r: 2.0)
    fold_iiip = exact_general_fold(0.5, 1.6, 0.5, lin_w, 0.5)
    basin_li = np.empty((len(t_vals), len(eps_sub)), dtype=float)
    base_1e6 = np.empty(len(t_vals), dtype=float)
    for iT, Tv in enumerate(t_vals):
        base_1e6[iT] = exact_general_basin_area(float(Tv), 0.5, 1.6, 1e-6, 0.5, lin_w, lin_dw, 0.5, fold_cache=fold_iiip)
        for ie, ev in enumerate(eps_sub):
            basin_li[iT, ie] = exact_general_basin_area(float(Tv), 0.5, 1.6, float(ev), 0.5, lin_w, lin_dw, 0.5, fold_cache=fold_iiip)
    dA_6e4 = basin_li - basin_li[:, :1]
    dA_1e6 = basin_li - base_1e6[:, None]

    # Log-grid fraction (> 0.002) vs linear-(T, eps) area fraction (> 0.002)
    frac_log_6e4 = float(np.mean(dA_6e4 > 0.002))
    frac_log_1e6 = float(np.mean(dA_1e6 > 0.002))
    # Linear area integral via 2D trapezoidal rule over [0.05, 2.0] x [eps_sub[0], eps_sub[-1]]
    ind_6e4 = (dA_6e4 > 0.002).astype(float)
    ind_1e6 = (dA_1e6 > 0.002).astype(float)
    area_tot = float((t_vals[-1] - t_vals[0]) * (eps_sub[-1] - eps_sub[0]))
    frac_lin_6e4 = float(np.trapezoid(np.trapezoid(ind_6e4, eps_sub, axis=1), t_vals) / area_tot)
    frac_lin_1e6 = float(np.trapezoid(np.trapezoid(ind_1e6, eps_sub, axis=1), t_vals) / area_tot)
    print(
        f"[2D Basin Grid] eps0=6e-4: log-grid={frac_log_6e4*100:.1f}%, lin-area={frac_lin_6e4*100:.1f}% (peak={dA_6e4.max()*100:+.2f} pp) | "
        f"eps0=1e-6: log-grid={frac_log_1e6*100:.1f}%, lin-area={frac_lin_1e6*100:.1f}% (peak={dA_1e6.max()*100:+.2f} pp) [{time.time()-t0:.1f}s]",
        flush=True,
    )
    return {
        "surv_det_200": surv_det_200,
        "surv_det_Ts": Ts,
        "surv_det_eps": eps_vals,
        "fig2a_base_1e6": base_1e6,
        "fig2a_audit_metrics": np.array([
            frac_log_6e4, frac_lin_6e4, float(dA_6e4.max()), float(dA_6e4.min()),
            frac_log_1e6, frac_lin_1e6, float(dA_1e6.max()), float(dA_1e6.min()),
        ]),
        **rec_out,
    }


# =========================================================================
# 4. Full Kramers Wing (N = 100..1600) + Per-N Relative Residuals
# =========================================================================
def compute_kramers_wing_full(lib: ctypes.CDLL, nf_iii: dict[str, float], n_threads: int) -> dict:
    t0 = time.time()
    z_kram = np.array([-2.0, -1.8, -1.6, -1.4, -1.2, -1.0], dtype=float)
    Ns_kram = np.array([100, 200, 400, 800, 1600], dtype=int)
    tau_mean = np.full((len(Ns_kram), len(z_kram)), np.nan)
    tau_se = np.full_like(tau_mean, np.nan)
    coll_frac = np.full_like(tau_mean, np.nan)
    eps_mat = np.full_like(tau_mean, np.nan)
    n_runs_mat = np.zeros((len(Ns_kram), len(z_kram)), dtype=int)

    for iN, N in enumerate(Ns_kram):
        lam_t = nf_iii["lam_t_unit"] * (N ** (1.0 / 3.0))
        lam_eps = nf_iii["lam_eps_unit"] / (N ** (2.0 / 3.0))
        for iz, z in enumerate(z_kram):
            if N == 400 and z < -1.61:
                continue
            if N == 800 and z < -1.61:
                continue
            if N == 1600 and z < -1.41:
                continue
            eps = nf_iii["eps_c"] + z * lam_eps
            eps_mat[iN, iz] = eps
            expected = float(lam_t * airy_universal_mfpt(z))
            t_max = max(5000.0, min(260000.0, 12.0 * expected))
            if N == 1600 and z <= -1.39:
                n_runs = 140
            elif N == 800 and z <= -1.59:
                n_runs = 160
            elif z <= -1.8:
                n_runs = 140
            else:
                n_runs = 220
            n_runs_mat[iN, iz] = n_runs
            taus = np.empty(n_runs, dtype=np.float64)
            coll = np.empty(n_runs, dtype=np.int32)
            r_end = np.empty(n_runs, dtype=np.float64)
            x_end = np.empty(n_runs, dtype=np.float64)
            Nc0 = int(round(0.90 * N))
            lib.wellmixed_mfpt(
                0.5, 0.5, 2.0, float(eps), 0.5,
                int(N), 0.40, Nc0, float(t_max), 0.01,
                n_runs, 910000 + iN * 100 + iz, n_threads,
                taus.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                coll.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                r_end.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                x_end.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            )
            tau_mean[iN, iz] = float(np.mean(taus))
            tau_se[iN, iz] = float(np.std(taus, ddof=1) / np.sqrt(n_runs))
            coll_frac[iN, iz] = float(np.mean(coll))
            rel_err = (tau_mean[iN, iz] / lam_t - float(airy_universal_mfpt(z))) / float(airy_universal_mfpt(z)) * 100
            print(
                f"[Kramers] N={N:4d}, z={z:+.1f} (eps={eps:.5f}): "
                f"<tau>/lam_t={tau_mean[iN,iz]/lam_t:7.1f} vs Airy={float(airy_universal_mfpt(z)):7.1f} "
                f"(rel={rel_err:+5.1f}%, coll={coll_frac[iN,iz]*100:.1f}%)",
                flush=True,
            )
    print(f"[Full Kramers wing done in {time.time()-t0:.1f}s]", flush=True)
    return {
        "kram_Ns": Ns_kram,
        "kram_z": z_kram,
        "kram_eps": eps_mat,
        "kram_tau_mean": tau_mean,
        "kram_tau_se": tau_se,
        "kram_coll_frac": coll_frac,
        "kram_n_runs": n_runs_mat,
    }


# =========================================================================
# 5. Paired-Seed Cutoff Sensitivity (C Kernel 6) + Alt-IC Sensitivity
# =========================================================================
def compute_paired_cutoff_ic_sensitivity(lib: ctypes.CDLL, nf_iii: dict[str, float], n_threads: int) -> dict:
    t0 = time.time()
    z_pts = np.array([-0.6, 0.0, 1.0, 3.0], dtype=float)
    N = 800
    n_runs = 400
    lam_t = nf_iii["lam_t_unit"] * (N ** (1.0 / 3.0))
    lam_eps = nf_iii["lam_eps_unit"] / (N ** (2.0 / 3.0))

    m_030 = np.empty(len(z_pts), dtype=float)
    m_010 = np.empty(len(z_pts), dtype=float)
    m_001 = np.empty(len(z_pts), dtype=float)
    m_alt = np.empty(len(z_pts), dtype=float)
    diff_001_010 = np.empty(len(z_pts), dtype=float)
    se_001_010 = np.empty(len(z_pts), dtype=float)
    diff_010_030 = np.empty(len(z_pts), dtype=float)
    se_010_030 = np.empty(len(z_pts), dtype=float)
    ode_lag_001_010 = np.empty(len(z_pts), dtype=float)

    for iz, z in enumerate(z_pts):
        eps = nf_iii["eps_c"] + z * lam_eps
        t0_a = np.empty(n_runs, dtype=np.float64)
        t1_a = np.empty(n_runs, dtype=np.float64)
        t2_a = np.empty(n_runs, dtype=np.float64)
        c0_a = np.empty(n_runs, dtype=np.int32)
        c1_a = np.empty(n_runs, dtype=np.int32)
        c2_a = np.empty(n_runs, dtype=np.int32)
        lib.wellmixed_mfpt_paired_cutoffs(
            0.5, 0.5, 2.0, float(eps), 0.5,
            N, 0.40, int(round(0.90 * N)), 14000.0,
            0.030, 0.010, 0.001,
            n_runs, 925000 + iz * 100, n_threads,
            t0_a.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            t1_a.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            t2_a.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            c0_a.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            c1_a.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            c2_a.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        )
        m_030[iz] = float(np.mean(t0_a))
        m_010[iz] = float(np.mean(t1_a))
        m_001[iz] = float(np.mean(t2_a))
        d21 = t2_a - t1_a
        d10 = t1_a - t0_a
        diff_001_010[iz] = float(np.mean(d21))
        se_001_010[iz] = float(np.std(d21, ddof=1) / np.sqrt(n_runs))
        diff_010_030[iz] = float(np.mean(d10))
        se_010_030[iz] = float(np.std(d10, ddof=1) / np.sqrt(n_runs))

        # Exact deterministic ODE exit lag from R=0.01 to R=0.001 along x=0.5 (E0): dt = ln(10)/(T*(e_mid-1))
        ode_lag_001_010[iz] = float(np.log(10.0) / (0.5 * 0.25))  # 18.4207 near E_0

        # Alternative initial state (0.30, 0.85)
        taus_a = np.empty(n_runs, dtype=np.float64)
        coll_a = np.empty(n_runs, dtype=np.int32)
        re_ = np.empty(n_runs, dtype=np.float64)
        xe_ = np.empty(n_runs, dtype=np.float64)
        lib.wellmixed_mfpt(
            0.5, 0.5, 2.0, float(eps), 0.5,
            N, 0.30, int(round(0.85 * N)), 14000.0, 0.010,
            n_runs, 926000 + iz * 100, n_threads,
            taus_a.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            coll_a.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            re_.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            xe_.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        m_alt[iz] = float(np.mean(taus_a))
        print(
            f"[Paired Cutoff z={z:+.1f}] dtau(0.001-0.01)={diff_001_010[iz]:.2f} +/- {se_001_010[iz]:.2f} "
            f"(E0-limit={ode_lag_001_010[iz]:.2f}) | dtau(0.01-0.03)={diff_010_030[iz]:.2f} +/- {se_010_030[iz]:.2f}",
            flush=True,
        )

    print(f"[Paired cutoff/IC sensitivity done in {time.time()-t0:.1f}s]", flush=True)
    return {
        "sens_z": z_pts,
        "sens_N": np.array([N]),
        "sens_r001_std": m_001,
        "sens_r010_std": m_010,
        "sens_r030_std": m_030,
        "sens_r010_altIC": m_alt,
        "sens_paired_diff_001_010": diff_001_010,
        "sens_paired_se_001_010": se_001_010,
        "sens_paired_diff_010_030": diff_010_030,
        "sens_paired_se_010_030": se_010_030,
        "sens_ode_lag_e0": ode_lag_001_010,
    }


# =========================================================================
# 6. Multiplicative Ecological Noise Airy Collapse
# =========================================================================
def compute_ecological_noise_collapse(lib: ctypes.CDLL, nf_iii: dict[str, float], n_threads: int) -> dict:
    t0 = time.time()
    ec = nf_iii["eps_c"]
    r_sn, x_sn = nf_iii["r_sn"], nf_iii["x_sn"]
    p_sn = Parameters(0.5, 0.5, 2.0, ec)
    J = jacobian(np.array([r_sn, x_sn]), p_sn)
    evals, evecs = np.linalg.eig(J)
    evals_L, evecs_L = np.linalg.eig(J.T)
    v = evecs[:, int(np.argmin(np.abs(evals)))].real
    if v[0] < 0:
        v = -v
    v = v / np.linalg.norm(v)
    w = evecs_L[:, int(np.argmin(np.abs(evals_L)))].real
    w = w / float(np.dot(w, v))

    sigmas = np.array([1.5, 3.0], dtype=float)
    Ns = np.array([200, 800], dtype=int)
    z_grid = np.array([-1.0, -0.5, 0.0, 0.6, 1.5, 3.0], dtype=float)
    a_q = nf_iii["a_quad"]
    al_e = nf_iii["alpha_eps"]
    D_dem = nf_iii["D_eff"]

    out: dict[str, np.ndarray] = {
        "eco_sigmas": sigmas,
        "eco_Ns": Ns,
        "eco_z": z_grid,
        "eco_w1": np.array([float(w[0])]),
    }
    D_tots = []
    for isig, sig in enumerate(sigmas):
        D_eco = float((w[0] ** 2) * (sig ** 2) * (r_sn ** 2))
        D_tot = D_dem + D_eco
        D_tots.append(D_tot)
        lam_t_1 = (a_q ** (-2.0 / 3.0)) * (D_tot ** (-1.0 / 3.0))
        lam_eps_1 = (a_q ** (1.0 / 3.0)) * (D_tot ** (2.0 / 3.0)) / al_e
        tau_mat = np.empty((len(Ns), len(z_grid)), dtype=float)
        for iN, N in enumerate(Ns):
            lam_t = lam_t_1 * (N ** (1.0 / 3.0))
            lam_eps = lam_eps_1 / (N ** (2.0 / 3.0))
            for iz, z in enumerate(z_grid):
                eps = ec + z * lam_eps
                expected = float(lam_t * airy_universal_mfpt(z))
                t_max = max(3000.0, 15.0 * expected)
                taus = np.empty(260, dtype=np.float64)
                coll = np.empty(260, dtype=np.int32)
                lib.wellmixed_mfpt_econoise(
                    0.5, 0.5, 2.0, float(eps), 0.5, float(sig),
                    int(N), 0.40, int(round(0.90 * N)), float(t_max), 0.01,
                    260, 930000 + isig * 1000 + iN * 100 + iz, n_threads,
                    taus.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    coll.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                )
                tau_mat[iN, iz] = float(np.mean(taus)) / lam_t
        out[f"eco_rescaled_sig{isig}"] = tau_mat
        print(
            f"[Eco-noise sig={sig:.1f}] D_eco/D_dem={D_eco/D_dem:.2f} | "
            f"N=800 rescaled={np.round(tau_mat[1], 2)} vs Airy={np.round(airy_universal_mfpt(z_grid), 2)}",
            flush=True,
        )
    out["eco_D_tots"] = np.array(D_tots)
    print(f"[Eco-noise done in {time.time()-t0:.1f}s]", flush=True)
    return out


# =========================================================================
# 7. Non-Vanishing Scarcity-Protection Kernel (r_0 = 0.05) Exact Check
# =========================================================================
def compute_nonvanishing_kernel() -> dict:
    """Test non-vanishing imitation kernel dx = -(1-eps)*(R + r0)*(2R-1)*x*(1-x) + eps*(0.5-x)
    with r0 = 0.05 in Regime III (0.5, 2.0): E_0 shifts from (0, 0.5) to (0, x_0*(eps) > 0.5),
    breaking E(p)=1 invariance while preserving the fold bifurcation and slow-vs-fast basin reversal.
    """
    t0 = time.time()
    eC, eD, r0 = 0.5, 2.0, 0.05
    delta = eD - eC

    def phi_nv(r: float) -> float:
        x_s = (r + eD - 1.0) / delta
        g = (r + r0) * (1.0 - 2.0 * r) * x_s * (1.0 - x_s)
        h = x_s - 0.5
        return float(g / (g + h)) if (g > 0 and h > 0) else 0.0

    r_scan = np.linspace(1e-5, 0.499, 2500)
    vals = np.array([phi_nv(float(r)) for r in r_scan])
    idx = int(np.argmax(vals))
    ec_nv = float(vals[idx])
    rsn_nv = float(r_scan[idx])
    eps_trans_nv = float(phi_nv(1e-10))

    # Boundary cooperation x_0*(eps) at R=0 where (1-eps)*r0*x*(1-x) + eps*(0.5-x) = 0
    x0_at_005 = float(brentq(lambda x: 0.95 * r0 * x * (1.0 - x) + 0.05 * (0.5 - x), 0.5, 0.9999))

    # Exact backward stable-manifold basin area for non-vanishing kernel
    # Note: for eps < eps_trans_nv, E_0 is repelling -> unique global attractor E_+^* (area = 1.0)
    w_nv = lambda r: (1.0 + r0 / r) * (2.0 * r - 1.0)
    dw_nv = lambda r: 2.0 + r0 / (r * r)
    eps_nv = np.concatenate(([1e-4, 0.02, 0.05, eps_trans_nv + 0.002], np.linspace(0.068, 0.10, 14)))
    c_slow = np.empty_like(eps_nv)
    c_fast = np.empty_like(eps_nv)
    for ie, eps in enumerate(eps_nv):
        if eps <= eps_trans_nv + 1e-9:
            c_slow[ie] = 1.0
            c_fast[ie] = 1.0
        elif eps >= ec_nv - 1e-9:
            c_slow[ie] = 0.0
            c_fast[ie] = 0.0
        else:
            c_slow[ie] = exact_general_basin_area(0.15, eC, eD, float(eps), 0.5, w_nv, dw_nv, 0.5, fold_cache=(ec_nv, rsn_nv))
            c_fast[ie] = exact_general_basin_area(1.50, eC, eD, float(eps), 0.5, w_nv, dw_nv, 0.5, fold_cache=(ec_nv, rsn_nv))

    slow_gain = float((c_slow.max() - c_slow[0]) * 100)
    fast_drop = float((c_fast[eps_nv < ec_nv].min() - c_fast[0]) * 100)
    print(
        f"[Non-vanishing r0=0.05 EXACT] eps_trans={eps_trans_nv:.5f}, eps_c={ec_nv:.5f} (R_SN={rsn_nv:.4f}), "
        f"x0*(0.05)={x0_at_005:.4f} | slow_max={c_slow.max()*100:.1f}%, fast_min(sub)={c_fast[eps_nv < ec_nv].min()*100:.1f}% [{time.time()-t0:.1f}s]",
        flush=True,
    )
    return {
        "nv_eps": eps_nv,
        "nv_eps_trans": np.array([eps_trans_nv]),
        "nv_ec": np.array([ec_nv]),
        "nv_rsn": np.array([rsn_nv]),
        "nv_x0_at_005": np.array([x0_at_005]),
        "nv_slow": c_slow,
        "nv_fast": c_fast,
    }


# =========================================================================
# 8. Multi-Realization ER Ensemble (10 Graphs/N) + 2D Lattice Active Links
# =========================================================================
def compute_network_multi_realization_and_links(lib: ctypes.CDLL, n_threads: int) -> dict:
    """Independent multi-realization ER ensemble (n_graphs=10 connected ER graphs per N)
    and 2D periodic square lattices across N in {100, 225, 400, 900, 1600, 2500}.
    Uses C Kernel 7 to measure:
      (a) Finite-horizon collapse probabilities P_coll(eps, N; t_hor=300) and
          per-graph 50%-collapse tipping thresholds eps_50(N; t_hor=300) with cross-graph SD/SE;
      (b) Longer-horizon mean collapse times <tau(eps, N)> (t_max=3000) across pre-specified eps;
      (c) Directly measured quasi-stationary active C-D link ratios eta_samp (exact degree-weighted
          update probability / 2x(1-x)) and eta_edge (unweighted edge density / 2x(1-x)) vs Bethe!
    """
    t0 = time.time()
    Ls = np.array([10, 15, 20, 30, 40, 50], dtype=int)
    Ns = Ls * Ls  # 100, 225, 400, 900, 1600, 2500
    n_er_graphs = 10

    eps_er = np.array([0.024, 0.028, 0.032, 0.036, 0.040, 0.044, 0.048, 0.052, 0.054, 0.056, 0.058, 0.060, 0.064, 0.068], dtype=float)
    eps_lat = np.array([0.024, 0.028, 0.032, 0.036, 0.040, 0.044, 0.046, 0.048, 0.050, 0.054, 0.058], dtype=float)
    t_hor_net = 300.0
    t_max_net = 3000.0

    # Storage: ER has per-graph dimension (len(Ns), n_er_graphs, len(eps))
    er_tau_g = np.empty((len(Ns), n_er_graphs, len(eps_er)), dtype=float)
    er_p300_g = np.empty_like(er_tau_g)
    er_cfull_g = np.empty_like(er_tau_g)
    er_eta_samp_g = np.empty_like(er_tau_g)
    er_eta_edge_g = np.empty_like(er_tau_g)
    er_eps50_g = np.empty((len(Ns), n_er_graphs), dtype=float)
    er_mean_deg_g = np.empty((len(Ns), n_er_graphs), dtype=float)

    lat_tau = np.empty((len(Ns), len(eps_lat)), dtype=float)
    lat_tau_se = np.empty_like(lat_tau)
    lat_p300 = np.empty_like(lat_tau)
    lat_cfull = np.empty_like(lat_tau)
    lat_eta_samp = np.empty_like(lat_tau)
    lat_eta_edge = np.empty_like(lat_tau)
    lat_eps50 = np.empty(len(Ns), dtype=float)

    def _interp_50(e_arr: np.ndarray, p_arr: np.ndarray) -> float:
        # Strict crossing: return NaN if 0.5 is NOT bracketed (never silently return a boundary grid point!)
        for k in range(len(p_arr) - 1):
            if p_arr[k] <= 0.5 <= p_arr[k + 1] and p_arr[k + 1] > p_arr[k]:
                return float(e_arr[k] + (0.5 - p_arr[k]) * (e_arr[k + 1] - e_arr[k]) / (p_arr[k + 1] - p_arr[k]))
        return float("nan")

    for iN, (L, N) in enumerate(zip(Ls, Ns)):
        Nc0 = int(round(0.90 * int(N)))
        n_runs_er_g = 120 if N <= 225 else (60 if N == 400 else (40 if N == 900 else (28 if N == 1600 else 24)))
        n_runs_lat = 240 if N <= 900 else (160 if N == 1600 else 120)

        # 10 independent strictly connected ER graphs per N
        for g in range(n_er_graphs):
            er_rp, er_ci = build_er_graph_csr(int(N), 6.0, seed=970000 + int(N) * 100 + g)
            er_mean_deg_g[iN, g] = float(len(er_ci) / N)
            for ie, eps in enumerate(eps_er):
                # For low eps (<0.044) used solely to bracket small-N finite-horizon eps50(300), t_max=300 is exact & fast!
                t_lim = t_hor_net if eps < 0.0439 else t_max_net
                taus = np.empty(n_runs_er_g, dtype=np.float64)
                coll = np.empty(n_runs_er_g, dtype=np.int32)
                e_s = np.empty(n_runs_er_g, dtype=np.float64)
                e_e = np.empty(n_runs_er_g, dtype=np.float64)
                xm = np.empty(n_runs_er_g, dtype=np.float64)
                rm = np.empty(n_runs_er_g, dtype=np.float64)
                ns = np.empty(n_runs_er_g, dtype=np.int32)
                lib.network_mfpt_with_links(
                    0.5, 0.5, 2.0, float(eps), 0.5,
                    int(N),
                    er_rp.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    er_ci.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    0.40, Nc0, t_lim, 0.01,
                    n_runs_er_g, 975000 + iN * 10000 + g * 100 + ie, n_threads,
                    taus.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    coll.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    e_s.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    e_e.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    xm.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    rm.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    ns.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                )
                er_tau_g[iN, g, ie] = float(np.mean(taus))
                er_p300_g[iN, g, ie] = float(np.mean((coll == 1) & (taus <= t_hor_net)))
                er_cfull_g[iN, g, ie] = float(np.mean(coll))
                valid_s = np.isfinite(e_s)
                er_eta_samp_g[iN, g, ie] = float(np.mean(e_s[valid_s])) if np.any(valid_s) else np.nan
                er_eta_edge_g[iN, g, ie] = float(np.mean(e_e[valid_s])) if np.any(valid_s) else np.nan
            er_eps50_g[iN, g] = _interp_50(eps_er, er_p300_g[iN, g])
            assert np.isfinite(er_eps50_g[iN, g]), f"ER N={N} g={g} did not bracket 50% collapse!"

        # 2D periodic square lattice (k = 4)
        lat_rp, lat_ci = build_2d_lattice_csr(int(L))
        for ie, eps in enumerate(eps_lat):
            t_lim = t_hor_net if eps < 0.0319 else t_max_net
            taus = np.empty(n_runs_lat, dtype=np.float64)
            coll = np.empty(n_runs_lat, dtype=np.int32)
            e_s = np.empty(n_runs_lat, dtype=np.float64)
            e_e = np.empty(n_runs_lat, dtype=np.float64)
            xm = np.empty(n_runs_lat, dtype=np.float64)
            rm = np.empty(n_runs_lat, dtype=np.float64)
            ns = np.empty(n_runs_lat, dtype=np.int32)
            lib.network_mfpt_with_links(
                0.5, 0.5, 2.0, float(eps), 0.5,
                int(N),
                lat_rp.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                lat_ci.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                0.40, Nc0, t_lim, 0.01,
                n_runs_lat, 990000 + iN * 1000 + ie, n_threads,
                taus.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                coll.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                e_s.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                e_e.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                xm.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                rm.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                ns.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            )
            lat_tau[iN, ie] = float(np.mean(taus))
            lat_tau_se[iN, ie] = float(np.std(taus, ddof=1) / np.sqrt(n_runs_lat))
            lat_p300[iN, ie] = float(np.mean((coll == 1) & (taus <= t_hor_net)))
            lat_cfull[iN, ie] = float(np.mean(coll))
            valid_s = np.isfinite(e_s)
            lat_eta_samp[iN, ie] = float(np.mean(e_s[valid_s])) if np.any(valid_s) else np.nan
            lat_eta_edge[iN, ie] = float(np.mean(e_e[valid_s])) if np.any(valid_s) else np.nan
        lat_eps50[iN] = _interp_50(eps_lat, lat_p300[iN])
        assert np.isfinite(lat_eps50[iN]), f"2D Lattice N={N} did not bracket 50% collapse!"

        # Log summary for this N
        idx_er56 = int(np.argmin(np.abs(eps_er - 0.056)))
        idx_lat46 = int(np.argmin(np.abs(eps_lat - 0.046)))
        er_m50 = float(np.mean(er_eps50_g[iN]))
        er_sd50 = float(np.std(er_eps50_g[iN], ddof=1))
        er_eta_s = float(np.nanmean(er_eta_samp_g[iN, :, idx_er56]))
        er_eta_e = float(np.nanmean(er_eta_edge_g[iN, :, idx_er56]))
        print(
            f"[Net Multi-ER/Lat N={int(N):4d}] ER eps50(300)={er_m50:.4f} +/- {er_sd50:.4f} (SD across 10 connected graphs) | "
            f"eta_samp={er_eta_s:.3f}, eta_edge={er_eta_e:.3f} | "
            f"2D-Lat eps50(300)={lat_eps50[iN]:.4f}, eta_samp={lat_eta_samp[iN, idx_lat46]:.3f}",
            flush=True,
        )

    print(f"[Multi-realization ER & active-link study done in {time.time()-t0:.1f}s]", flush=True)
    return {
        "net_Ls": Ls,
        "net_Ns": Ns,
        "net_eps_er": eps_er,
        "net_eps_lat": eps_lat,
        "net_er_tau_g": er_tau_g,
        "net_er_p300_g": er_p300_g,
        "net_er_cfull_g": er_cfull_g,
        "net_er_eta_samp_g": er_eta_samp_g,
        "net_er_eta_edge_g": er_eta_edge_g,
        "net_er_eps50_g": er_eps50_g,
        "net_er_mean_deg_g": er_mean_deg_g,
        "net_lat_tau": lat_tau,
        "net_lat_tau_se": lat_tau_se,
        "net_lat_p300": lat_p300,
        "net_lat_cfull": lat_cfull,
        "net_lat_eta_samp": lat_eta_samp,
        "net_lat_eta_edge": lat_eta_edge,
        "net_lat_eps50": lat_eps50,
    }


def main() -> None:
    out_dir = Path(__file__).resolve().parents[2] / "data" / "prl"
    out_dir.mkdir(parents=True, exist_ok=True)
    n_threads = min(8, os.cpu_count() or 4)
    lib = load_extended_c_lib()
    nf_iii = saddle_node_normal_form(0.5, 0.5, 2.0)

    t_all = time.time()
    d_med = compute_airy_median_theory(nf_iii)
    d_mh = compute_multihorizon_cubic_verification(lib, nf_iii, d_med, n_threads)
    d_obs = compute_observable_separation_and_recovery(out_dir)
    d_kram = compute_kramers_wing_full(lib, nf_iii, n_threads)
    d_sens = compute_paired_cutoff_ic_sensitivity(lib, nf_iii, n_threads)
    d_eco = compute_ecological_noise_collapse(lib, nf_iii, n_threads)
    d_nv = compute_nonvanishing_kernel()
    d_net = compute_network_multi_realization_and_links(lib, n_threads)

    arrays: dict[str, np.ndarray] = {}
    for block in (d_med, d_mh, d_obs, d_kram, d_sens, d_eco, d_nv, d_net):
        for k, v in block.items():
            if isinstance(v, np.ndarray):
                arrays[k] = v
    np.savez_compressed(out_dir / "prl_upgrades.npz", **arrays)

    # Compute rich JSON summary directly from the freshly computed arrays
    er_tau_mean = d_net["net_er_tau_g"].mean(axis=1)
    er_eps50_mean = d_net["net_er_eps50_g"].mean(axis=1)
    er_eps50_sd = d_net["net_er_eps50_g"].std(axis=1, ddof=1)
    idx_er54 = int(np.argmin(np.abs(d_net["net_eps_er"] - 0.054)))
    idx_er56 = int(np.argmin(np.abs(d_net["net_eps_er"] - 0.056)))
    idx_er58 = int(np.argmin(np.abs(d_net["net_eps_er"] - 0.058)))
    idx_lat46 = int(np.argmin(np.abs(d_net["net_eps_lat"] - 0.046)))
    idx_lat48 = int(np.argmin(np.abs(d_net["net_eps_lat"] - 0.048)))
    Ns_f = d_net["net_Ns"].astype(float)
    er_s_all = float(np.polyfit(np.log(Ns_f), np.log(er_tau_mean[:, idx_er56]), 1)[0])
    er_s_225 = float(np.polyfit(np.log(Ns_f[1:]), np.log(er_tau_mean[1:, idx_er56]), 1)[0])
    er_s_400 = float(np.polyfit(np.log(Ns_f[2:]), np.log(er_tau_mean[2:, idx_er56]), 1)[0])
    er_s58 = float(np.polyfit(np.log(Ns_f), np.log(er_tau_mean[:, idx_er58]), 1)[0])
    lat_s46 = float(np.polyfit(np.log(Ns_f), np.log(d_net["net_lat_tau"][:, idx_lat46]), 1)[0])
    lat_s48 = float(np.polyfit(np.log(Ns_f), np.log(d_net["net_lat_tau"][:, idx_lat48]), 1)[0])

    # Check active-link ratio eta and right-censoring fraction at largest N=2500 near threshold
    er_eta_s_2500 = float(np.nanmean(d_net["net_er_eta_samp_g"][-1, :, idx_er56]))
    er_eta_e_2500 = float(np.nanmean(d_net["net_er_eta_edge_g"][-1, :, idx_er56]))
    lat_eta_s_2500 = float(d_net["net_lat_eta_samp"][-1, idx_lat46])
    er_cens54_2500 = round(float((1.0 - d_net["net_er_cfull_g"][-1, :, idx_er54].mean()) * 100), 2)
    er_cens56_2500 = round(float((1.0 - d_net["net_er_cfull_g"][-1, :, idx_er56].mean()) * 100), 2)
    lat_cens46_2500 = round(float((1.0 - d_net["net_lat_cfull"][-1, idx_lat46]) * 100), 2)

    m_2a = d_obs["fig2a_audit_metrics"]
    summary = {
        "airy_median": {
            "F_mean_0_exact": round(nf_iii["F_airy_0"], 5),
            "F_mean_0_pde": round(float(d_med["F_mean_0_pde"][0]), 5),
            "F_med_0": round(float(d_med["F_med_0"][0]), 5),
            "median_over_mean": round(float(d_med["F_med_0"][0]) / nf_iii["F_airy_0"], 5),
            "horizons": [int(h) for h in d_med["horizons"]],
            "N_star_med_theory": [round(float(x), 1) for x in d_med["N_star_med_h"]],
            "N_star_mean_theory": [round(float(x), 1) for x in d_med["N_star_mean_h"]],
            "eps_det_exact": [round(float(x), 6) for x in d_med["eps_det_exact_h"]],
            "eps_det_asym": [round(float(x), 6) for x in d_med["eps_det_asym_h"]],
        },
        "multihorizon_cubic_verification": {
            "horizons": [int(h) for h in d_mh["mh_horizons"]],
            "N_star_emp": [round(float(x), 1) for x in d_mh["mh_N_emp"]],
            "N_star_emp_ci95_lo": [round(float(x), 1) for x in d_mh["mh_N_emp_lo"]],
            "N_star_emp_ci95_hi": [round(float(x), 1) for x in d_mh["mh_N_emp_hi"]],
            "exact_N_med_tested": [int(x) for x in d_mh["mh_exact_n_med"]],
            "exact_N_mean_tested": [int(x) for x in d_mh["mh_exact_n_mean"]],
            "P_coll_at_exact_Nmed_pct": [round(float(x * 100), 2) for x in d_mh["mh_p_at_nmed"]],
            "P_coll_at_exact_Nmed_ci95": [[round(float(a * 100), 2), round(float(b * 100), 2)] for a, b in d_mh["mh_p_at_nmed_ci"]],
            "P_coll_at_exact_Nmean_pct": [round(float(x * 100), 2) for x in d_mh["mh_p_at_nmean"]],
            "P_coll_at_exact_Nmean_ci95": [[round(float(a * 100), 2), round(float(b * 100), 2)] for a, b in d_mh["mh_p_at_nmean_ci"]],
            "fitted_exponent": round(float(d_mh["mh_slope"][0]), 3),
            "fitted_exponent_ci95": [round(float(d_mh["mh_slope"][1]), 3), round(float(d_mh["mh_slope"][2]), 3)],
        },
        "fig2a_audit": {
            "eps0_6e4_log_grid_pct": round(float(m_2a[0] * 100), 2),
            "eps0_6e4_lin_area_pct": round(float(m_2a[1] * 100), 2),
            "eps0_6e4_peak_pp": round(float(m_2a[2] * 100), 2),
            "eps0_6e4_min_pp": round(float(m_2a[3] * 100), 2),
            "eps0_1e6_log_grid_pct": round(float(m_2a[4] * 100), 2),
            "eps0_1e6_lin_area_pct": round(float(m_2a[5] * 100), 2),
            "eps0_1e6_peak_pp": round(float(m_2a[6] * 100), 2),
            "eps0_1e6_min_pp": round(float(m_2a[7] * 100), 2),
        },
        "paired_cutoff_N800": {
            "z_pts": [float(z) for z in d_sens["sens_z"]],
            "dtau_001_minus_010": [round(float(x), 2) for x in d_sens["sens_paired_diff_001_010"]],
            "se_001_minus_010": [round(float(x), 2) for x in d_sens["sens_paired_se_001_010"]],
            "dtau_010_minus_030": [round(float(x), 2) for x in d_sens["sens_paired_diff_010_030"]],
            "se_010_minus_030": [round(float(x), 2) for x in d_sens["sens_paired_se_010_030"]],
            "ode_E0_lag_001_010": round(float(d_sens["sens_ode_lag_e0"][0]), 2),
        },
        "eco_noise": {
            "D_dem": round(nf_iii["D_eff"], 6),
            "D_tots": [round(float(x), 6) for x in d_eco["eco_D_tots"]],
        },
        "nonvanishing_r0p05": {
            "eps_c": round(float(d_nv["nv_ec"][0]), 5),
            "r_sn": round(float(d_nv["nv_rsn"][0]), 5),
            "x0_at_0p05": round(float(d_nv["nv_x0_at_005"][0]), 4),
            "slow_gain_pp": round(float((d_nv["nv_slow"].max() - d_nv["nv_slow"][0]) * 100), 2),
            "fast_drop_pp": round(float((d_nv["nv_fast"][d_nv["nv_eps"] < float(d_nv["nv_ec"][0])].min() - d_nv["nv_fast"][0]) * 100), 2),
        },
        "network_multi_realization": {
            "Ns": [int(n) for n in d_net["net_Ns"]],
            "n_er_graphs_per_N": 10,
            "er_eps50_t300_mean": [round(float(x), 5) for x in er_eps50_mean],
            "er_eps50_t300_sd": [round(float(x), 5) for x in er_eps50_sd],
            "lat_eps50_t300": [round(float(x), 5) for x in d_net["net_lat_eps50"]],
            "er_slope_at_0p056_windows": {
                "N_ge_100": round(er_s_all, 3),
                "N_ge_225": round(er_s_225, 3),
                "N_ge_400": round(er_s_400, 3),
            },
            "er_slope_at_0p058": round(er_s58, 3),
            "lat_slope_at_0p046": round(lat_s46, 3),
            "lat_slope_at_0p048": round(lat_s48, 3),
            "right_censoring_N2500_pct": {
                "er_eps0p054": er_cens54_2500,
                "er_eps0p056": er_cens56_2500,
                "lat_eps0p046": lat_cens46_2500,
            },
            "active_link_ratios_N2500": {
                "er_eta_samp": round(er_eta_s_2500, 4),
                "er_eta_edge": round(er_eta_e_2500, 4),
                "bethe_k6": 0.8,
                "lat_eta_samp": round(lat_eta_s_2500, 4),
                "bethe_k4": 0.6667,
            },
        },
        "total_elapsed_seconds": round(time.time() - t_all, 1),
    }
    (out_dir / "prl_upgrades_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"ALL UNIFIED PRL UPGRADES COMPLETE in {summary['total_elapsed_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
