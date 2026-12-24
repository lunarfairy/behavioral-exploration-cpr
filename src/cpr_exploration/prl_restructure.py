"""Double-boundary timescale resonance and unified fold-survival verification suite:

  1. Double-boundary timescale resonance theorem [T_-(p), T_+(p)]:
     - Exact singular-perturbation limits T -> 0+ (A_inf -> 1 - R_-(eps)) and
       T -> inf (A_inf -> 1 - x_-(eps)) proving negative basin gain at both extremes;
     - Closed-form lower-boundary scaling T_- ~ R_-(eps) / C_0 with
       C_0 = Delta * [x_crit + (1 - x_crit) * ln(1 - x_crit)];
     - Exact lower & upper zero-crossing curves T_-(p), T_+(p) across p in [0.40, 0.585];
     - Verification across nonlinear feedback w(R) = tanh[4(R - 0.5)] and non-uniform
       (low-resource & low-cooperation Beta(1, 3)) initial distributions.

  2. Unified global-basin x local-fold survival law:
       Pr_mu(tau > t) ~ B_mu * S_fold(t / lambda_t(N), z),
     with deterministic unstable-manifold cutoff shifts Delta tau_exit(R_th1 -> R_th2)
     and sharp global-vs-local quantile transition at B_mu = 1 - q (B_mu = 1/2 for median):
     - Full canonical 1D fold survival curve S_fold(t_tilde, z=0) & exact quantile map F_q(0);
     - Independent geometric calculation of B_mu via strong-stable manifold W^ss(E_SN);
     - Direct 4000-trajectory paired-cutoff (0.03, 0.01, 0.001) verification across
       Regime III & III', multiple T, multiple N, and fixed / uniform / biased ICs,
       reporting full survival curves and 10%, 50%, 90% collapse quantiles.

  3. Complete disclosure table of Fig. 3(a) censored points (all 10 omitted points +
     exact stop times t_max and censoring counts).

Archives all arrays into data/prl/prl_restructure.npz and prl_restructure_summary.json.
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

from .figure3 import polygon_area
from .figure4 import _PERIMETER_CORNERS, _perimeter_s, _point_in_polygon
from .model import Parameters, critical_threshold_and_rsn, jacobian, rhs
from .prl_experiments import (
    airy_universal_mfpt,
    exact_general_basin_area,
    exact_general_fold,
    load_c_lib,
    saddle_node_normal_form,
)


def load_restructure_c_lib() -> ctypes.CDLL:
    lib = load_c_lib()
    c_dbl = ctypes.c_double
    c_int = ctypes.c_int
    c_u64 = ctypes.c_uint64
    p_dbl = ctypes.POINTER(ctypes.c_double)
    p_i32 = ctypes.POINTER(ctypes.c_int32)

    lib.wellmixed_mfpt_ic_paired.argtypes = [
        c_dbl, c_dbl, c_dbl, c_dbl, c_dbl,
        c_int, p_dbl, p_dbl, c_dbl,
        c_dbl, c_dbl, c_dbl,
        c_int, c_u64, c_int,
        p_dbl, p_dbl, p_dbl,
        p_i32, p_i32, p_i32,
    ]
    lib.wellmixed_mfpt_ic_paired.restype = None
    return lib


# =========================================================================
# Helper: Weighted Basin Area mu(B) via Exact Separatrix Polygon + Quadrature
# =========================================================================
def _trace_separatrix_polygon(
    T: float,
    eC: float,
    eD: float,
    eps: float,
    p_bias: float,
    w_fn,
    dw_fn,
    r_theta: float,
    fold_cache: tuple[float, float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (closed persistence-basin polygon vertices, stable equilibrium)."""
    ec, r_sn = fold_cache if fold_cache is not None else exact_general_fold(eC, eD, p_bias, w_fn, r_theta)
    delta = eD - eC
    r_max = min(r_theta, 1.0 - eC) - 1e-10

    def phi_diff(r: float) -> float:
        x_s = (r + eD - 1.0) / delta
        g = (-float(w_fn(r))) * r * x_s * (1.0 - x_s)
        h = x_s - p_bias
        return float(g / (g + h) - eps)

    r_lo = float(brentq(phi_diff, 1e-12, r_sn, xtol=1e-13, rtol=1e-13))
    r_hi = float(brentq(phi_diff, r_sn, r_max, xtol=1e-13, rtol=1e-13))
    saddle = np.array([r_lo, (r_lo + eD - 1.0) / delta], dtype=float)
    stable = np.array([r_hi, (r_hi + eD - 1.0) / delta], dtype=float)

    r0, x0 = float(saddle[0]), float(saddle[1])
    w0, dw0 = float(w_fn(r0)), float(dw_fn(r0))
    J = np.array(
        [
            [-T * r0, T * delta * r0],
            [-(1.0 - eps) * (dw0 * r0 + w0) * x0 * (1.0 - x0), -(1.0 - eps) * w0 * r0 * (1.0 - 2.0 * x0) - eps],
        ],
        dtype=float,
    )
    eigvals, eigvecs = np.linalg.eig(J)
    v_s = eigvecs[:, int(np.argmin(eigvals.real))].real
    v_s /= np.linalg.norm(v_s)

    def bw_rhs(_t: float, y: np.ndarray) -> tuple[float, float]:
        r, x = float(y[0]), float(y[1])
        dr = -T * r * (1.0 - r - (eD - delta * x))
        dx = (1.0 - eps) * float(w_fn(r)) * r * x * (1.0 - x) - eps * (p_bias - x)
        return (dr, dx)

    def hit_box(_t: float, y: np.ndarray) -> float:
        return min(float(y[0]) - 1e-10, 1.0 - float(y[0]), float(y[1]), 1.0 - float(y[1]))

    hit_box.terminal = True  # type: ignore[attr-defined]
    hit_box.direction = -1  # type: ignore[attr-defined]

    branches = []
    for sign in (+1.0, -1.0):
        y0 = np.clip(saddle + sign * 1e-7 * v_s, 1e-12, 1.0 - 1e-12)
        t_hor = 5000.0
        sol = None
        for _ in range(5):
            sol = solve_ivp(
                bw_rhs, (0.0, t_hor), y0, method="DOP853", events=hit_box,
                rtol=1e-9, atol=1e-12, max_step=max(1.5, 4.0 / max(T, 0.1)),
            )
            if len(sol.y_events[0]) > 0:
                break
            t_hor *= 4.0
        assert sol is not None and len(sol.y_events[0]) > 0
        hit = np.clip(sol.y_events[0][0], 0.0, 1.0)
        if hit[0] <= 2e-10:
            hit[0] = 0.0
        branches.append(np.vstack((sol.y.T[:-1], hit[None, :])))

    sep = np.vstack((branches[0][::-1], saddle[None, :], branches[1]))
    s0, s1 = _perimeter_s(sep[0]), _perimeter_s(sep[-1])
    sb_u = s0 if s0 >= s1 else s0 + 4.0
    arc = []
    for k in range(8):
        cs, cpt = _PERIMETER_CORNERS[k % 4]
        val = cs + 4.0 * (k // 4)
        if s1 + 1e-7 < val < sb_u - 1e-7:
            arc.append(cpt)
    poly = np.vstack([sep] + ([np.asarray(arc)] if arc else []))
    if not _point_in_polygon(stable, poly):
        # Complement polygon around the opposite perimeter arc
        sb_u2 = s1 if s1 >= s0 else s1 + 4.0
        arc2 = []
        for k in range(8):
            cs, cpt = _PERIMETER_CORNERS[k % 4]
            val = cs + 4.0 * (k // 4)
            if s0 + 1e-7 < val < sb_u2 - 1e-7:
                arc2.append(cpt)
        poly = np.vstack([sep[::-1]] + ([np.asarray(arc2)] if arc2 else []))
    return poly, stable


def weighted_polygon_measure(poly: np.ndarray, mode: str) -> float:
    """Exact Green's-theorem integral of density mu(R, x) over polygon (counterclockwise or clockwise):
      - 'unif':  mu(R, x) = 1             -> |oint 0.5*(R dx - x dR)|
      - 'lowR':  mu(R, x) = 3*(1 - R)^2   -> |oint -(1 - R)^3 dx|   (exact via Simpson/Gauss on each edge)
      - 'lowX':  mu(R, x) = 3*(1 - x)^2   -> |oint +(1 - x)^3 dR|
      - 'highX': mu(R, x) = 3*x^2         -> |oint -x^3 dR|
    """
    r0 = poly[:, 0]
    x0 = poly[:, 1]
    r1 = np.roll(r0, -1)
    x1 = np.roll(x0, -1)
    dr = r1 - r0
    dx = x1 - x0
    if mode == "unif":
        return float(abs(0.5 * np.sum(r0 * x1 - x0 * r1)))
    # 3-point Gauss-Legendre quadrature is EXACT for degree <= 5 polynomials (here degree 3)!
    gl_t = np.array([0.5 - 0.5 * np.sqrt(3.0 / 5.0), 0.5, 0.5 + 0.5 * np.sqrt(3.0 / 5.0)])
    gl_w = np.array([5.0 / 18.0, 8.0 / 18.0, 5.0 / 18.0])
    total = 0.0
    for tk, wk in zip(gl_t, gl_w):
        rk = r0 + tk * dr
        xk = x0 + tk * dx
        if mode == "lowR":
            total += wk * float(np.sum((-(1.0 - rk) ** 3) * dx))
        elif mode == "lowX":
            total += wk * float(np.sum(((1.0 - xk) ** 3) * dr))
        elif mode == "highX":
            total += wk * float(np.sum((-(xk ** 3)) * dr))
        else:
            raise ValueError(mode)
    return float(abs(total))


# =========================================================================
# 1. Double-Boundary Timescale Resonance Theorem [T_-(p), T_+(p)]
# =========================================================================
def compute_double_boundary_suite() -> dict:
    t0 = time.time()
    lin_w, lin_dw = (lambda r: 2.0 * r - 1.0), (lambda r: 2.0)
    tanh_w = lambda r: np.tanh(4.0 * (r - 0.5))
    tanh_dw = lambda r: 4.0 / (np.cosh(4.0 * (r - 0.5)) ** 2)

    # 1a. Full T-profiles at (0.5, 1.75), eps=0.025 vs eps0=1e-4 for p in {0.42, 0.50, 0.58}
    T_prof = np.geomspace(0.002, 25.0, 44)
    p_prof = np.array([0.42, 0.50, 0.58], dtype=float)
    eps_ref, eps_base = 0.025, 1e-4
    dA_prof = np.empty((len(p_prof), len(T_prof)), dtype=float)
    asym_slow = np.empty(len(p_prof), dtype=float)  # -(R_-(eps) - R_-(eps0))
    asym_fast = np.empty(len(p_prof), dtype=float)  # -(x_-(eps) - x_-(eps0))

    delta_175 = 1.25
    xc_175 = 0.75 / delta_175
    C0_175 = delta_175 * (xc_175 + (1.0 - xc_175) * np.log(1.0 - xc_175))

    def _r_saddle(eC, eD, pv, eps, w_fn, r_th):
        ec, rsn = exact_general_fold(eC, eD, pv, w_fn, r_th)
        dlt = eD - eC
        return float(brentq(
            lambda r: (-float(w_fn(r))) * r * ((r + eD - 1.0) / dlt) * (1.0 - (r + eD - 1.0) / dlt)
            / ((-float(w_fn(r))) * r * ((r + eD - 1.0) / dlt) * (1.0 - (r + eD - 1.0) / dlt) + (r + eD - 1.0) / dlt - pv) - eps,
            1e-12, rsn, xtol=1e-13,
        ))

    for ip, pv in enumerate(p_prof):
        fold_c = exact_general_fold(0.5, 1.75, float(pv), lin_w, 0.5)
        rm_e = _r_saddle(0.5, 1.75, float(pv), eps_ref, lin_w, 0.5)
        rm_0 = _r_saddle(0.5, 1.75, float(pv), eps_base, lin_w, 0.5)
        asym_slow[ip] = -(rm_e - rm_0)
        asym_fast[ip] = -((rm_e - rm_0) / delta_175)
        for iT, Tv in enumerate(T_prof):
            a1 = exact_general_basin_area(float(Tv), 0.5, 1.75, eps_ref, float(pv), lin_w, lin_dw, 0.5, fold_c)
            a0 = exact_general_basin_area(float(Tv), 0.5, 1.75, eps_base, float(pv), lin_w, lin_dw, 0.5, fold_c)
            dA_prof[ip, iT] = a1 - a0

    # 1b. Exact lower & upper zero-crossing curves T_-(p) and T_+(p) across p in [0.40, 0.585]
    p_bnd = np.array([0.40, 0.42, 0.44, 0.46, 0.48, 0.50, 0.52, 0.54, 0.56, 0.57, 0.58, 0.585], dtype=float)
    T_lo_p = np.empty_like(p_bnd)
    T_hi_p = np.empty_like(p_bnd)
    T_lo_asym = np.empty_like(p_bnd)

    for ip, pv in enumerate(p_bnd):
        fold_c = exact_general_fold(0.5, 1.75, float(pv), lin_w, 0.5)
        rm_e = _r_saddle(0.5, 1.75, float(pv), eps_ref, lin_w, 0.5)
        T_lo_asym[ip] = rm_e / C0_175

        def dA_of_logT(logT: float) -> float:
            Tv = float(np.exp(logT))
            return (
                exact_general_basin_area(Tv, 0.5, 1.75, eps_ref, float(pv), lin_w, lin_dw, 0.5, fold_c)
                - exact_general_basin_area(Tv, 0.5, 1.75, eps_base, float(pv), lin_w, lin_dw, 0.5, fold_c)
            )

        # Find bracket around peak near T_peak = 0.14..0.20 (positive for all p in [0.40, 0.585])
        t_mid = 0.14 if pv <= 0.44 else 0.18
        T_lo_p[ip] = float(np.exp(brentq(dA_of_logT, np.log(0.002), np.log(t_mid), xtol=1e-5)))
        hi_cap = np.log(6.0) if pv <= 0.58 else np.log(10.0)
        T_hi_p[ip] = float(np.exp(brentq(dA_of_logT, np.log(t_mid), hi_cap, xtol=1e-5)))
        print(
            f"[Double-Bnd p={pv:.3f}] T_-={T_lo_p[ip]:.5f} (asym R_-/C0={T_lo_asym[ip]:.5f}) | T_+={T_hi_p[ip]:.5f}",
            flush=True,
        )

    # 1c. Regime III' (0.5, 1.6) at eps=0.05 vs eps0=1e-4: linear + nonlinear tanh[4(R-0.5)] + non-uniform ICs (lowR, lowX)
    T_rob = np.geomspace(0.005, 15.0, 36)
    fold_lin_iiip = exact_general_fold(0.5, 1.6, 0.5, lin_w, 0.5)
    fold_tanh_iiip = exact_general_fold(0.5, 1.6, 0.5, tanh_w, 0.5)

    dA_iiip_unif = np.empty_like(T_rob)
    dA_iiip_lowR = np.empty_like(T_rob)
    dA_iiip_lowX = np.empty_like(T_rob)
    dA_iiip_tanh = np.empty_like(T_rob)

    for iT, Tv in enumerate(T_rob):
        p1, _ = _trace_separatrix_polygon(float(Tv), 0.5, 1.6, 0.05, 0.5, lin_w, lin_dw, 0.5, fold_lin_iiip)
        p0, _ = _trace_separatrix_polygon(float(Tv), 0.5, 1.6, 1e-4, 0.5, lin_w, lin_dw, 0.5, fold_lin_iiip)
        dA_iiip_unif[iT] = weighted_polygon_measure(p1, "unif") - weighted_polygon_measure(p0, "unif")
        dA_iiip_lowR[iT] = weighted_polygon_measure(p1, "lowR") - weighted_polygon_measure(p0, "lowR")
        dA_iiip_lowX[iT] = weighted_polygon_measure(p1, "lowX") - weighted_polygon_measure(p0, "lowX")
        dA_iiip_tanh[iT] = (
            exact_general_basin_area(float(Tv), 0.5, 1.6, 0.05, 0.5, tanh_w, tanh_dw, 0.5, fold_tanh_iiip)
            - exact_general_basin_area(float(Tv), 0.5, 1.6, 1e-4, 0.5, tanh_w, tanh_dw, 0.5, fold_tanh_iiip)
        )

    # Exact roots for Regime III' (0.5, 1.6), eps=0.05 vs 1e-4 (linear, tanh, lowR, lowX)
    def _find_two_roots(t_arr: np.ndarray, y_arr: np.ndarray) -> tuple[float, float]:
        roots = []
        for k in range(len(t_arr) - 1):
            if (y_arr[k] <= 0.0 < y_arr[k + 1]) or (y_arr[k] > 0.0 >= y_arr[k + 1]):
                frac = -y_arr[k] / (y_arr[k + 1] - y_arr[k])
                roots.append(float(np.exp(np.log(t_arr[k]) + frac * (np.log(t_arr[k + 1]) - np.log(t_arr[k])))))
        return (roots[0], roots[-1]) if len(roots) >= 2 else (float("nan"), float("nan"))

    # Refine exact linear III' roots via brentq
    def dA_iiip_lin(logT: float) -> float:
        Tv = float(np.exp(logT))
        return (
            exact_general_basin_area(Tv, 0.5, 1.6, 0.05, 0.5, lin_w, lin_dw, 0.5, fold_lin_iiip)
            - exact_general_basin_area(Tv, 0.5, 1.6, 1e-4, 0.5, lin_w, lin_dw, 0.5, fold_lin_iiip)
        )
    r_lin_lo = float(np.exp(brentq(dA_iiip_lin, np.log(0.01), np.log(0.3), xtol=1e-5)))
    r_lin_hi = float(np.exp(brentq(dA_iiip_lin, np.log(0.3), np.log(5.0), xtol=1e-5)))
    r_tanh = _find_two_roots(T_rob, dA_iiip_tanh)
    r_lowR = _find_two_roots(T_rob, dA_iiip_lowR)
    r_lowX = _find_two_roots(T_rob, dA_iiip_lowX)
    print(
        f"[III' eps=0.05 Double-Bnd] Linear: [{r_lin_lo:.5f}, {r_lin_hi:.5f}] | "
        f"tanh4: [{r_tanh[0]:.4f}, {r_tanh[1]:.4f}] | "
        f"lowR: [{r_lowR[0]:.4f}, {r_lowR[1]:.4f}] (peak={dA_iiip_lowR.max()*100:+.2f} pp) | "
        f"lowX: [{r_lowX[0]:.4f}, {r_lowX[1]:.4f}] (peak={dA_iiip_lowX.max()*100:+.2f} pp) [{time.time()-t0:.1f}s]",
        flush=True,
    )
    return {
        "db_T_prof": T_prof,
        "db_p_prof": p_prof,
        "db_dA_prof": dA_prof,
        "db_asym_slow": asym_slow,
        "db_asym_fast": asym_fast,
        "db_p_bnd": p_bnd,
        "db_T_lo": T_lo_p,
        "db_T_hi": T_hi_p,
        "db_T_lo_asym": T_lo_asym,
        "db_C0_175": np.array([C0_175]),
        "db_T_rob": T_rob,
        "db_iiip_unif": dA_iiip_unif,
        "db_iiip_lowR": dA_iiip_lowR,
        "db_iiip_lowX": dA_iiip_lowX,
        "db_iiip_tanh": dA_iiip_tanh,
        "db_iiip_roots": np.array([r_lin_lo, r_lin_hi, r_tanh[0], r_tanh[1], r_lowR[0], r_lowR[1], r_lowX[0], r_lowX[1]]),
    }


# =========================================================================
# 2. Full Canonical Fold Survival Curve S_fold(t_tilde, z=0) & Quantiles
# =========================================================================
def solve_full_fold_survival_curve(z_val: float = 0.0, u_lim: float = 10.0, dt: float = 0.005) -> tuple[np.ndarray, np.ndarray]:
    """Solve dS/dt = (-z - u^2) dS/du + 0.5 d^2S/du^2 via Crank-Nicolson and return (t_tilde, S_fold)."""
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
    a_sub[-1] = 2.0 * inv_du2
    b_diag[-1] = -2.0 * inv_du2
    c_sup[-1] = 0.0

    ab = np.zeros((3, M), dtype=float)
    ab[0, 1:] = -0.5 * dt * c_sup[:-1]
    ab[1, :] = 1.0 - 0.5 * dt * b_diag
    ab[2, :-1] = -0.5 * dt * a_sub[1:]

    tail = 2.0 / u_lim if abs(z_val) < 1e-12 else (
        2.0 * (0.5 * np.pi - np.arctan(u_lim / np.sqrt(z_val))) / np.sqrt(z_val)
        if z_val > 0 else (1.0 / np.sqrt(-z_val)) * np.log((u_lim + np.sqrt(-z_val)) / (u_lim - np.sqrt(-z_val)))
    )

    S = np.ones(M, dtype=float)
    n_steps = int(round(40.0 / dt))
    stride = max(1, int(round(0.025 / dt)))
    ts = [0.0, tail]
    ss = [1.0, 1.0]
    t = 0.0
    for step in range(1, n_steps + 1):
        rhs_vec = (1.0 + 0.5 * dt * b_diag) * S
        rhs_vec[1:] += 0.5 * dt * a_sub[1:] * S[:-1]
        rhs_vec[:-1] += 0.5 * dt * c_sup[:-1] * S[1:]
        S = solve_banded((1, 1), ab, rhs_vec, overwrite_ab=False, overwrite_b=True)
        t += dt
        if step % stride == 0:
            ts.append(t + tail)
            ss.append(float(S[-1]))
            if ss[-1] < 1e-5:
                break
    return np.asarray(ts, dtype=float), np.asarray(ss, dtype=float)


def compute_fold_B_mu_and_exit_lags(T: float, eC: float, eD: float, r_th: float = 0.01) -> dict[str, float]:
    """Independently compute:
      - Geometric bottleneck-entry measure B_mu (for unif, lowX, highX) via strong-stable manifold W^ss(E_SN)
        intersected with R_0 > r_th;
      - Exact deterministic unstable-manifold exit-lag differences dt(0.03->0.01) & dt(0.01->0.001).
    """
    nf = saddle_node_normal_form(T, eC, eD)
    ec, rsn, xsn = nf["eps_c"], nf["r_sn"], nf["x_sn"]
    delta = eD - eC
    p_sn = Parameters(T, eC, eD, ec)
    J = jacobian(np.array([rsn, xsn]), p_sn)
    evals, evecs = np.linalg.eig(J)
    idx_f = int(np.argmin(evals.real))
    vf = evecs[:, idx_f].real
    vf /= np.linalg.norm(vf)
    v0 = evecs[:, 1 - idx_f].real
    if v0[0] < 0:
        v0 = -v0
    v0 /= np.linalg.norm(v0)
    att_pt = np.array([rsn, xsn]) + 0.02 * v0

    # 1. Trace strong-stable manifold W^ss(E_SN) backward to boundary of [0, 1]^2
    def bw_rhs(_t: float, y: np.ndarray) -> tuple[float, float]:
        r, x = float(y[0]), float(y[1])
        dr = -T * r * (1.0 - r - (eD - delta * x))
        dx = -(1.0 - ec) * r * (1.0 - 2.0 * r) * x * (1.0 - x) - ec * (0.5 - x)
        return (dr, dx)

    def hit_box(_t: float, y: np.ndarray) -> float:
        return min(float(y[0]) - 1e-10, 1.0 - float(y[0]), float(y[1]), 1.0 - float(y[1]))

    hit_box.terminal = True  # type: ignore[attr-defined]
    hit_box.direction = -1  # type: ignore[attr-defined]

    branches = []
    for sign in (+1.0, -1.0):
        y0 = np.clip(np.array([rsn, xsn]) + sign * 1e-6 * vf, 1e-12, 1.0 - 1e-12)
        sol = solve_ivp(bw_rhs, (0.0, 25000.0), y0, method="DOP853", events=hit_box, rtol=1e-9, atol=1e-12, max_step=1.5)
        hit = np.clip(sol.y_events[0][0], 0.0, 1.0)
        if hit[0] <= 2e-10:
            hit[0] = 0.0
        branches.append(np.vstack((sol.y.T[:-1], hit[None, :])))

    sep = np.vstack((branches[0][::-1], [[rsn, xsn]], branches[1]))
    s0, s1 = _perimeter_s(sep[0]), _perimeter_s(sep[-1])
    sb_u = s0 if s0 >= s1 else s0 + 4.0
    arc = [cpt for k in range(8) for cs, cpt in [_PERIMETER_CORNERS[k % 4]] if s1 + 1e-7 < cs + 4.0 * (k // 4) < sb_u - 1e-7]
    poly = np.vstack([sep] + ([np.asarray(arc)] if arc else []))
    if not _point_in_polygon(att_pt, poly):
        sb_u2 = s1 if s1 >= s0 else s1 + 4.0
        arc2 = [cpt for k in range(8) for cs, cpt in [_PERIMETER_CORNERS[k % 4]] if s0 + 1e-7 < cs + 4.0 * (k // 4) < sb_u2 - 1e-7]
        poly = np.vstack([sep[::-1]] + ([np.asarray(arc2)] if arc2 else []))

    # Clip polygon cleanly to R >= r_th by evaluating dense 2D indicator? Even exact: clip edge intersections at R = r_th!
    # Since strip [0, r_th] is at most 0.01 wide and only touches high x > x_crit, clipping polygon to R >= r_th via Sutherland-Hodgman is 8 lines and EXACT!
    def _clip_left(pts: np.ndarray, r_min: float) -> np.ndarray:
        out_pts = []
        n = len(pts)
        for i in range(n):
            A, B = pts[i], pts[(i + 1) % n]
            inA, inB = A[0] >= r_min, B[0] >= r_min
            if inA and inB:
                out_pts.append(B)
            elif inA and not inB:
                t = (r_min - A[0]) / (B[0] - A[0])
                out_pts.append(A + t * (B - A))
            elif not inA and inB:
                t = (r_min - A[0]) / (B[0] - A[0])
                out_pts.append(A + t * (B - A))
                out_pts.append(B)
        return np.asarray(out_pts, dtype=float)

    poly_r = _clip_left(poly, r_th)
    B_unif = weighted_polygon_measure(poly_r, "unif")
    B_lowX = weighted_polygon_measure(poly_r, "lowX")
    B_highX = weighted_polygon_measure(poly_r, "highX")

    # 2. Exact deterministic unstable-manifold exit lags along W^u(E_SN)
    def make_ev(th: float):
        ev = lambda t, y: y[0] - th
        ev.direction = -1  # type: ignore[attr-defined]
        ev.terminal = (th == 0.001)  # type: ignore[attr-defined]
        return ev

    sol_u = solve_ivp(
        lambda t, y: rhs(t, y, p_sn), (0.0, 200000.0), np.array([rsn, xsn]) - 1e-4 * v0,
        method="DOP853", events=[make_ev(0.03), make_ev(0.01), make_ev(0.001)], rtol=1e-11, atol=1e-14,
    )
    t03, t01, t001 = [float(sol_u.t_events[i][0]) for i in range(3)]
    return {
        "B_unif": float(B_unif),
        "B_lowX": float(B_lowX),
        "B_highX": float(B_highX),
        "dt_03_01": float(t01 - t03),
        "dt_01_001": float(t001 - t01),
        "lam_t_unit": float(nf["lam_t_unit"]),
        "eps_c": float(ec),
    }


def compute_unified_survival_verification(lib: ctypes.CDLL, n_threads: int) -> dict:
    """Direct 4000-run paired-cutoff verification of Pr_mu(tau > t) ~ B_mu * S_fold(t / lam_t(N), 0)
    and 10%, 50%, 90% collapse quantiles across Regime III & III', multiple T, multiple N,
    and fixed / uniform / biased initial distributions.
    """
    t0 = time.time()
    t_fold, s_fold = solve_full_fold_survival_curve(z_val=0.0, u_lim=10.0, dt=0.005)
    # Exact canonical quantile function F_q(0): t_tilde where 1 - S_fold(t_tilde) = q (i.e. S_fold = 1 - q)
    def f_quant(q: float) -> float:
        if q <= 0.0 or q >= 1.0:
            return float("nan")
        s_target = 1.0 - q
        # s_fold decreases monotonically from 1 to 0
        return float(np.interp(s_target, s_fold[::-1], t_fold[::-1]))

    f10_0, f50_0, f90_0 = f_quant(0.10), f_quant(0.50), f_quant(0.90)
    print(f"[Canonical S_fold(z=0)] F_10={f10_0:.4f}, F_50={f50_0:.4f}, F_90={f90_0:.4f} (F_mean={airy_universal_mfpt(0.0):.4f})", flush=True)

    # Pre-specified verification scenarios spanning B_mu in [0.29, 1.00] across BOTH Regime III & III'
    # Each scenario: (key, eC, eD, T, ic_mode, Ns, n_runs)
    scenarios = [
        ("III_T0p5_fixed",  0.5, 2.0, 0.5, "fixed", [400, 1085, 2400], 4000),
        ("III_T0p5_unif",   0.5, 2.0, 0.5, "unif",  [400, 1085, 2400], 4000),
        ("IIIp_T0p2_unif",  0.5, 1.6, 0.2, "unif",  [400, 1200, 3200], 4000),
        ("IIIp_T0p5_unif",  0.5, 1.6, 0.5, "unif",  [400, 1200, 3200], 4000),
        ("IIIp_T1p2_unif",  0.5, 1.6, 1.2, "unif",  [400, 1200, 3200], 4000),
        ("IIIp_T0p5_fixed", 0.5, 1.6, 0.5, "fixed", [117, 400, 1200, 3200], 4000),
        ("IIIp_T0p5_highX", 0.5, 1.6, 0.5, "highX", [1200], 4000),
        ("IIIp_T0p5_lowX",  0.5, 1.6, 0.5, "lowX",  [1200], 4000),
    ]

    geom_cache: dict[tuple[float, float, float], dict[str, float]] = {}
    out_arrays: dict[str, np.ndarray] = {"sf_t_tilde": t_fold, "sf_S_fold": s_fold, "sf_quant_10_50_90": np.array([f10_0, f50_0, f90_0])}
    summary_rows: dict[str, dict] = {}
    t_res_grid = np.linspace(0.0, 16.0, 161)  # Common rescaled time grid t / lam_t(N) in [0, 16]
    out_arrays["sf_t_res_grid"] = t_res_grid

    for isc, (key, eC, eD, T, ic_mode, Ns, n_runs) in enumerate(scenarios):
        gkey = (T, eC, eD)
        if gkey not in geom_cache:
            geom_cache[gkey] = compute_fold_B_mu_and_exit_lags(T, eC, eD, r_th=0.01)
        g = geom_cache[gkey]
        B_mu = 1.0 if ic_mode == "fixed" else g[f"B_{ic_mode}"]
        ec = g["eps_c"]
        lam1 = g["lam_t_unit"]

        surv_curves = np.empty((len(Ns), 3, len(t_res_grid)), dtype=float)  # (N, cutoff_idx, t_res)
        emp_quants = np.empty((len(Ns), 3, 3), dtype=float)  # (N, cutoff_idx, [q10, q50, q90])
        th_quants = np.empty((len(Ns), 3), dtype=float)      # (N, [q10, q50, q90]) zero-param asymptotic prediction
        p_cens = np.empty((len(Ns), 3), dtype=float)

        for iN, N in enumerate(Ns):
            lam_t = lam1 * (N ** (1.0 / 3.0))
            t_max = max(2500.0, 18.0 * lam_t)

            rng = np.random.default_rng(770000 + isc * 1000 + iN)
            if ic_mode == "fixed":
                ir = np.full(n_runs, 0.40, dtype=np.float64)
                ix = np.full(n_runs, 0.90, dtype=np.float64)
            elif ic_mode == "unif":
                ir = rng.uniform(0.0, 1.0, size=n_runs)
                ix = rng.uniform(0.0, 1.0, size=n_runs)
            elif ic_mode == "lowX":
                ir = rng.uniform(0.0, 1.0, size=n_runs)
                ix = rng.beta(1.0, 3.0, size=n_runs)
            elif ic_mode == "highX":
                ir = rng.uniform(0.0, 1.0, size=n_runs)
                ix = rng.beta(3.0, 1.0, size=n_runs)
            else:
                raise ValueError(ic_mode)

            t0_a = np.empty(n_runs, dtype=np.float64)
            t1_a = np.empty(n_runs, dtype=np.float64)
            t2_a = np.empty(n_runs, dtype=np.float64)
            c0_a = np.empty(n_runs, dtype=np.int32)
            c1_a = np.empty(n_runs, dtype=np.int32)
            c2_a = np.empty(n_runs, dtype=np.int32)

            lib.wellmixed_mfpt_ic_paired(
                T, eC, eD, ec, 0.5,
                int(N),
                ir.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                ix.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                float(t_max), 0.030, 0.010, 0.001,
                n_runs, 780000 + isc * 1000 + iN, n_threads,
                t0_a.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                t1_a.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                t2_a.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                c0_a.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                c1_a.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                c2_a.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            )

            for icut, (ta, ca) in enumerate(((t0_a, c0_a), (t1_a, c1_a), (t2_a, c2_a))):
                p_cens[iN, icut] = float(np.mean(ca == 0))
                # Survival Pr(tau > t) on common rescaled grid t = t_res * lam_t
                # Note: uncensored trajectories with tau <= t have collapsed; censored (ca==0) survived past t_max >= 18*lam_t!
                t_phys = t_res_grid * lam_t
                # Vectorized empirical survival curve
                coll_times = np.where(ca == 1, ta, np.inf)
                sorted_ct = np.sort(coll_times)
                # Number collapsed <= t_phys: searchsorted(..., side='right')
                n_coll = np.searchsorted(sorted_ct, t_phys, side="right")
                surv_curves[iN, icut] = 1.0 - n_coll / float(n_runs)
                for iq, qv in enumerate((0.10, 0.50, 0.90)):
                    val = float(np.quantile(coll_times, qv))
                    emp_quants[iN, icut, iq] = val if np.isfinite(val) else float("nan")

            for iq, qv in enumerate((0.10, 0.50, 0.90)):
                if B_mu > 1.0 - qv + 1e-6:
                    q_eff = 1.0 - (1.0 - qv) / B_mu
                    th_quants[iN, iq] = lam_t * f_quant(q_eff)
                else:
                    th_quants[iN, iq] = float("nan")  # Pre-bottleneck O(1) crash!

        out_arrays[f"sc_{key}_Ns"] = np.asarray(Ns, dtype=int)
        out_arrays[f"sc_{key}_Bmu"] = np.array([B_mu])
        out_arrays[f"sc_{key}_surv"] = surv_curves
        out_arrays[f"sc_{key}_emp_q"] = emp_quants
        out_arrays[f"sc_{key}_th_q"] = th_quants
        out_arrays[f"sc_{key}_dt_exit"] = np.array([g["dt_03_01"], g["dt_01_001"]])

        # Log largest-N comparison for R_th = 0.01 (icut = 1)
        iL = len(Ns) - 1
        eq50 = emp_quants[iL, 1, 1]
        tq50 = th_quants[iL, 1]
        eq90 = emp_quants[iL, 1, 2]
        tq90 = th_quants[iL, 1 + 1]
        dt_emp_03_01 = emp_quants[iL, 1, 1] - emp_quants[iL, 0, 1]
        dt_emp_01_001 = emp_quants[iL, 2, 1] - emp_quants[iL, 1, 1]
        print(
            f"[Unified {key:15s} N={Ns[iL]:4d}] B_mu={B_mu*100:5.1f}% | "
            f"q50: emp={eq50:6.1f} vs th={tq50:6.1f} | q90: emp={eq90:6.1f} vs th={tq90:6.1f} | "
            f"dt_med(03->01)={dt_emp_03_01:5.1f} (ODE {g['dt_03_01']:5.1f}), "
            f"(01->001)={dt_emp_01_001:5.1f} (ODE {g['dt_01_001']:5.1f})",
            flush=True,
        )
        summary_rows[key] = {
            "eC": eC, "eD": eD, "T": T, "ic_mode": ic_mode,
            "Ns": Ns, "B_mu_pct": round(B_mu * 100, 2),
            "dt_exit_ode_03_01": round(g["dt_03_01"], 2),
            "dt_exit_ode_01_001": round(g["dt_01_001"], 2),
            "emp_q10_50_90_r010": [[round(float(x), 2) if np.isfinite(x) else None for x in row] for row in emp_quants[:, 1, :]],
            "th_q10_50_90": [[round(float(x), 2) if np.isfinite(x) else None for x in row] for row in th_quants],
            "emp_q50_r030_r010_r001_largestN": [round(float(x), 2) for x in emp_quants[iL, :, 1]],
        }

    print(f"[Unified survival verification done in {time.time()-t0:.1f}s]", flush=True)
    return {"arrays": out_arrays, "summary": summary_rows}


# =========================================================================
# 3. Complete Fig. 3(a) Censoring Disclosure Table (10 omitted + 2 partial)
# =========================================================================
def build_fig3a_censoring_table(data_dir: Path) -> list[dict]:
    d1 = dict(np.load(data_dir / "prl_airy_collapse.npz", allow_pickle=False))
    nf = saddle_node_normal_form(0.5, 0.5, 2.0)
    ec = nf["eps_c"]
    rows = []
    for iN, N in enumerate(d1["Ns_raw"]):
        N_int = int(N)
        lam_t = nf["lam_t_unit"] * (N_int ** (1.0 / 3.0))
        lam_eps = nf["lam_eps_unit"] / (N_int ** (2.0 / 3.0))
        for ie, eps in enumerate(d1["eps_raw"]):
            cf = float(d1["coll_raw_frac"][iN, ie])
            if cf < 1.0 - 1e-9:
                z = (float(eps) - ec) / lam_eps
                t_max = 8000.0 if z < -1.15 else max(2000.0, min(25000.0, 15.0 * lam_t * float(airy_universal_mfpt(z))))
                rows.append({
                    "N": N_int,
                    "eps": round(float(eps), 5),
                    "z": round(float(z), 3),
                    "t_max": round(float(t_max), 1),
                    "n_runs": 250,
                    "uncensored_pct": round(cf * 100.0, 1),
                    "truncated_mean": round(float(d1["tau_raw_mean"][iN, ie]), 1),
                    "displayed_in_fig3a": bool(cf >= 0.98),
                })
    return rows


def main() -> None:
    out_dir = Path(__file__).resolve().parents[2] / "data" / "prl"
    out_dir.mkdir(parents=True, exist_ok=True)
    n_threads = min(8, os.cpu_count() or 4)
    lib = load_restructure_c_lib()

    t_all = time.time()
    d_db = compute_double_boundary_suite()
    d_sf = compute_unified_survival_verification(lib, n_threads)
    cens_table = build_fig3a_censoring_table(out_dir)

    arrays = {**d_db, **d_sf["arrays"]}
    np.savez_compressed(out_dir / "prl_restructure.npz", **arrays)

    f_mean_0 = float(airy_universal_mfpt(0.0))
    f_med_0 = float(d_sf["arrays"]["sf_quant_10_50_90"][1])
    summary = {
        "double_boundary": {
            "C0_175": round(float(d_db["db_C0_175"][0]), 5),
            "p_bnd": [round(float(x), 3) for x in d_db["db_p_bnd"]],
            "T_lo": [round(float(x), 5) for x in d_db["db_T_lo"]],
            "T_hi": [round(float(x), 5) for x in d_db["db_T_hi"]],
            "T_lo_asym": [round(float(x), 5) for x in d_db["db_T_lo_asym"]],
            "iiip_eps0p05_roots": {
                "linear": [round(float(d_db["db_iiip_roots"][0]), 5), round(float(d_db["db_iiip_roots"][1]), 5)],
                "tanh4_0p5": [round(float(d_db["db_iiip_roots"][2]), 4), round(float(d_db["db_iiip_roots"][3]), 4)],
                "lowR_beta13": [round(float(d_db["db_iiip_roots"][4]), 4), round(float(d_db["db_iiip_roots"][5]), 4)],
                "lowX_beta13": [round(float(d_db["db_iiip_roots"][6]), 4), round(float(d_db["db_iiip_roots"][7]), 4)],
            },
            "iiip_peaks_pp": {
                "unif": round(float(d_db["db_iiip_unif"].max() * 100), 2),
                "tanh4": round(float(d_db["db_iiip_tanh"].max() * 100), 2),
                "lowR": round(float(d_db["db_iiip_lowR"].max() * 100), 2),
                "lowX": round(float(d_db["db_iiip_lowX"].max() * 100), 2),
            },
        },
        "canonical_fold_quantiles": {
            "F_10": round(float(d_sf["arrays"]["sf_quant_10_50_90"][0]), 5),
            "F_50": round(f_med_0, 5),
            "F_90": round(float(d_sf["arrays"]["sf_quant_10_50_90"][2]), 5),
            "F_mean": round(f_mean_0, 5),
            "mean_over_median": round(f_mean_0 / f_med_0, 5),
            "cubic_scale_factor": round((f_mean_0 / f_med_0) ** 3, 4),
        },
        "unified_survival_scenarios": d_sf["summary"],
        "fig3a_censored_points": cens_table,
        "total_elapsed_seconds": round(time.time() - t_all, 1),
    }
    (out_dir / "prl_restructure_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"DOUBLE-BOUNDARY & UNIFIED SURVIVAL SUITE COMPLETE in {summary['total_elapsed_seconds']}s -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
