"""High-precision C-accelerated PRL experiments and data archiving.

Computes and archives four publication datasets in source_data/prl/:
  1. prl_airy_collapse.npz        — Zero-parameter Airy noisy saddle-node collapse
                                    across N = 100..3200 (Regime III) and III',
                                    plus N = 50..6400 critical N^(1/3) scaling.
  2. prl_effective_threshold.npz  — Collapse probability P_collapse(eps, N) and
                                    effective finite-size tipping threshold eps_c^eff(N).
  3. prl_finiteN_survival.npz     — Finite-N stochastic basin survival S_N(eps, T)
                                    exposing the doubly-squeezed Goldilocks window.
  4. prl_universality.npz         — Nonlinear w(R), asymmetric exploration bias p,
                                    and structured-network (ER & 2D lattice) ABM survival
                                    and trajectory benchmarks.
"""
from __future__ import annotations

import ctypes
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from scipy.special import airy

from .cases import figure1_six_cases
from .figure3 import polygon_area
from .figure4 import _PERIMETER_CORNERS, _perimeter_s, _point_in_polygon
from .model import Parameters, critical_threshold_and_rsn, interior_equilibria, jacobian, rhs
from .numerics import ode_trajectory

THIS_DIR = Path(__file__).resolve().parent
C_SRC = THIS_DIR / "c_abm.c"
SO_PATH = THIS_DIR / "libcpr_abm.so"


def load_c_lib() -> ctypes.CDLL:
    """Compile c_abm.c if needed and return configured ctypes handle."""
    if not SO_PATH.exists() or C_SRC.stat().st_mtime > SO_PATH.stat().st_mtime:
        compiler = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang") or "cc"
        cmd = [
            compiler,
            "-O3",
            "-shared",
            "-fPIC",
            "-pthread",
            "-o",
            str(SO_PATH),
            str(C_SRC),
            "-lm",
        ]
        subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(str(SO_PATH))

    c_dbl = ctypes.c_double
    c_int = ctypes.c_int
    c_u64 = ctypes.c_uint64
    p_dbl = ctypes.POINTER(ctypes.c_double)
    p_i32 = ctypes.POINTER(ctypes.c_int32)

    lib.wellmixed_mfpt.argtypes = [
        c_dbl, c_dbl, c_dbl, c_dbl, c_dbl,
        c_int, c_dbl, c_int, c_dbl, c_dbl,
        c_int, c_u64, c_int,
        p_dbl, p_i32, p_dbl, p_dbl,
    ]
    lib.wellmixed_mfpt.restype = None

    lib.wellmixed_survival_ensemble.argtypes = [
        c_dbl, c_dbl, c_dbl, c_dbl, c_dbl,
        c_int, c_dbl, c_dbl,
        p_dbl, p_dbl, c_int,
        c_u64, c_int,
        p_i32, p_dbl, p_dbl,
    ]
    lib.wellmixed_survival_ensemble.restype = None

    lib.network_abm_ensemble.argtypes = [
        c_dbl, c_dbl, c_dbl, c_dbl, c_dbl,
        c_int, p_i32, p_i32,
        c_dbl, c_int, c_int, c_dbl,
        p_dbl, p_dbl, c_int,
        c_u64, c_int,
        p_i32, p_dbl, p_dbl, p_dbl, p_dbl,
    ]
    lib.network_abm_ensemble.restype = None
    return lib


def saddle_node_normal_form(T: float, eC: float, eD: float, p_bias: float = 0.5) -> dict[str, float]:
    """Exact center-manifold projection at E_SN onto du/dt = -alpha*(eps-ec) - a*u^2 + sqrt(D/N)*xi."""
    if abs(p_bias - 0.5) > 1e-12:
        raise NotImplementedError("Analytical normal form currently expects p_bias=0.5.")
    ec, r_sn = critical_threshold_and_rsn(eC, eD)
    x_sn = (r_sn + eD - 1.0) / (eD - eC)
    p_sn = Parameters(T=T, c=eC, d=eD, eps=ec)
    y_sn = np.array([r_sn, x_sn], dtype=float)
    J = jacobian(y_sn, p_sn)

    evals, evecs = np.linalg.eig(J)
    evals_L, evecs_L = np.linalg.eig(J.T)
    v = evecs[:, int(np.argmin(np.abs(evals)))].real
    if v[0] < 0.0:
        v = -v
    v = v / np.linalg.norm(v)
    w = evecs_L[:, int(np.argmin(np.abs(evals_L)))].real
    w = w / float(np.dot(w, v))

    # Quadratic coefficient a = |0.5 * w . D^2 F(v, v)| (exact sign: negative along +R)
    h = 1e-5
    d2F = (rhs(0.0, y_sn + h * v, p_sn) - 2.0 * rhs(0.0, y_sn, p_sn) + rhs(0.0, y_sn - h * v, p_sn)) / (h * h)
    a_signed = 0.5 * float(np.dot(w, d2F))
    deps = 1e-6
    dF_deps = (
        rhs(0.0, y_sn, Parameters(T, eC, eD, ec + deps))
        - rhs(0.0, y_sn, Parameters(T, eC, eD, ec - deps))
    ) / (2.0 * deps)
    alpha_signed = float(np.dot(w, dF_deps))
    b_sn = (1.0 - ec) * x_sn * (1.0 - x_sn) + 0.5 * ec
    D_eff = float((w[1] ** 2) * b_sn)

    a_quad = abs(a_signed)
    alpha_eps = abs(alpha_signed)
    c_ghost = float(np.pi / np.sqrt(alpha_eps * a_quad))
    ai0, _, bi0, _ = airy(0.0)
    f0 = float((2.0 ** (1.0 / 3.0)) * (np.pi ** 2) * (ai0 ** 2 + bi0 ** 2))
    lam_t_unit = float((a_quad ** (-2.0 / 3.0)) * (D_eff ** (-1.0 / 3.0)))
    lam_eps_unit = float((a_quad ** (1.0 / 3.0)) * (D_eff ** (2.0 / 3.0)) / alpha_eps)
    return {
        "T": T,
        "eC": eC,
        "eD": eD,
        "eps_c": float(ec),
        "r_sn": float(r_sn),
        "x_sn": float(x_sn),
        "a_quad": float(a_quad),
        "alpha_eps": float(alpha_eps),
        "D_eff": float(D_eff),
        "C_ghost": c_ghost,
        "F_airy_0": f0,
        "lam_t_unit": lam_t_unit,
        "lam_eps_unit": lam_eps_unit,
        "crit_prefactor": float(lam_t_unit * f0),
        "fast_eigenvalue": float(evals[int(np.argmax(np.abs(evals)))].real),
    }


def airy_universal_mfpt(z: np.ndarray | float) -> np.ndarray | float:
    """Exact zero-parameter universal noisy saddle-node MFPT F(z)."""
    ai, _, bi, _ = airy(-(2.0 ** (2.0 / 3.0)) * np.asarray(z, dtype=float))
    res = (2.0 ** (1.0 / 3.0)) * (np.pi ** 2) * (ai ** 2 + bi ** 2)
    return float(res) if np.ndim(z) == 0 else res


def _run_wm_mfpt(
    lib: ctypes.CDLL,
    T: float,
    eC: float,
    eD: float,
    eps: float,
    N: int,
    R0: float,
    x0: float,
    t_max: float,
    r_thresh: float,
    n_runs: int,
    seed: int,
    n_threads: int,
    p_bias: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    taus = np.empty(n_runs, dtype=np.float64)
    collapsed = np.empty(n_runs, dtype=np.int32)
    r_end = np.empty(n_runs, dtype=np.float64)
    x_end = np.empty(n_runs, dtype=np.float64)
    Nc0 = int(np.clip(round(x0 * N), 0, N))
    lib.wellmixed_mfpt(
        T, eC, eD, eps, p_bias,
        int(N), R0, Nc0, t_max, r_thresh,
        int(n_runs), int(seed), int(n_threads),
        taus.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        collapsed.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        r_end.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        x_end.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    return taus, collapsed


def _run_wm_survival(
    lib: ctypes.CDLL,
    T: float,
    eC: float,
    eD: float,
    eps: float,
    N: int,
    t_hor: float,
    r_persist: float,
    init_R: np.ndarray,
    init_x: np.ndarray,
    seed: int,
    n_threads: int,
    p_bias: float = 0.5,
) -> np.ndarray:
    n_ic = len(init_R)
    r_arr = np.ascontiguousarray(init_R, dtype=np.float64)
    x_arr = np.ascontiguousarray(init_x, dtype=np.float64)
    surv = np.empty(n_ic, dtype=np.int32)
    r_end = np.empty(n_ic, dtype=np.float64)
    x_end = np.empty(n_ic, dtype=np.float64)
    lib.wellmixed_survival_ensemble(
        T, eC, eD, eps, p_bias,
        int(N), t_hor, r_persist,
        r_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        x_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        int(n_ic), int(seed), int(n_threads),
        surv.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        r_end.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        x_end.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    return surv


def build_2d_lattice_csr(L: int) -> tuple[np.ndarray, np.ndarray]:
    """Periodic L x L square lattice (N = L^2, degree 4) in CSR format."""
    N = L * L
    row_ptr = np.arange(0, 4 * N + 1, 4, dtype=np.int32)
    col_idx = np.empty(4 * N, dtype=np.int32)
    for r in range(L):
        for c in range(L):
            u = r * L + c
            base = 4 * u
            col_idx[base + 0] = ((r - 1) % L) * L + c
            col_idx[base + 1] = ((r + 1) % L) * L + c
            col_idx[base + 2] = r * L + ((c - 1) % L)
            col_idx[base + 3] = r * L + ((c + 1) % L)
    return row_ptr, col_idx


def build_er_graph_csr(N: int, mean_deg: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Strictly connected Erdős-Rényi G(N, p) undirected graph in CSR format.

    Attaches any isolated vertices and bridges any remaining disconnected
    components to the largest component via minimal random edges so every
    returned graph is guaranteed to form a single connected component.
    """
    rng = np.random.default_rng(seed)
    p = mean_deg / (N - 1.0)
    adj: list[list[int]] = [[] for _ in range(N)]
    for i in range(N):
        mask = rng.random(N - i - 1) < p
        nbrs = np.flatnonzero(mask) + i + 1
        for j in nbrs:
            adj[i].append(int(j))
            adj[int(j)].append(i)
    # Attach any degree-0 node to a random partner
    for i in range(N):
        if len(adj[i]) == 0:
            j = int(rng.integers(0, N - 1))
            if j >= i:
                j += 1
            adj[i].append(j)
            adj[j].append(i)
    # Verify global connectivity via BFS and bridge any secondary components to the giant component
    visited = [False] * N
    comps: list[list[int]] = []
    for start in range(N):
        if not visited[start]:
            comp: list[int] = []
            stack = [start]
            visited[start] = True
            while stack:
                u = stack.pop()
                comp.append(u)
                for nb in adj[u]:
                    if not visited[nb]:
                        visited[nb] = True
                        stack.append(nb)
            comps.append(comp)
    if len(comps) > 1:
        comps.sort(key=len, reverse=True)
        giant = comps[0]
        for extra in comps[1:]:
            u = extra[int(rng.integers(0, len(extra)))]
            v = giant[int(rng.integers(0, len(giant)))]
            adj[u].append(v)
            adj[v].append(u)
            giant.extend(extra)
    row_ptr = np.zeros(N + 1, dtype=np.int32)
    flat: list[int] = []
    for i in range(N):
        flat.extend(adj[i])
        row_ptr[i + 1] = len(flat)
    return row_ptr, np.asarray(flat, dtype=np.int32)


def _run_network_abm(
    lib: ctypes.CDLL,
    T: float,
    eC: float,
    eD: float,
    eps: float,
    row_ptr: np.ndarray,
    col_idx: np.ndarray,
    t_end: float,
    init_R: np.ndarray,
    init_x: np.ndarray,
    seed: int,
    n_threads: int,
    sample_dt: float | None = None,
    r_persist: float = 0.03,
    p_bias: float = 0.5,
) -> dict[str, np.ndarray]:
    N = len(row_ptr) - 1
    n_runs = len(init_R)
    rp = np.ascontiguousarray(row_ptr, dtype=np.int32)
    ci = np.ascontiguousarray(col_idx, dtype=np.int32)
    ir = np.ascontiguousarray(init_R, dtype=np.float64)
    ix = np.ascontiguousarray(init_x, dtype=np.float64)
    surv = np.empty(n_runs, dtype=np.int32)
    r_end = np.empty(n_runs, dtype=np.float64)
    x_end = np.empty(n_runs, dtype=np.float64)

    if sample_dt is not None:
        stride = max(1, int(round(sample_dt * N)))
        max_steps = int(round(t_end * N))
        n_samples = max_steps // stride + 1
        traj_R = np.empty((n_runs, n_samples), dtype=np.float64)
        traj_x = np.empty((n_runs, n_samples), dtype=np.float64)
        ptr_R = traj_R.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        ptr_x = traj_x.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    else:
        stride = 0
        n_samples = 0
        traj_R = np.empty((0, 0), dtype=np.float64)
        traj_x = np.empty((0, 0), dtype=np.float64)
        ptr_R = ctypes.POINTER(ctypes.c_double)()
        ptr_x = ctypes.POINTER(ctypes.c_double)()

    lib.network_abm_ensemble(
        T, eC, eD, eps, p_bias,
        int(N),
        rp.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        ci.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        t_end, int(stride), int(n_samples), r_persist,
        ir.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ix.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        int(n_runs), int(seed), int(n_threads),
        surv.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        ptr_R, ptr_x,
        r_end.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        x_end.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    out = {"survived": surv, "r_end": r_end, "x_end": x_end}
    if sample_dt is not None:
        out["time"] = np.arange(n_samples, dtype=np.float64) * (stride / N)
        out["traj_R"] = traj_R
        out["traj_x"] = traj_x
    return out


def compute_dataset_1_airy(lib: ctypes.CDLL, out_dir: Path, n_threads: int) -> dict:
    """Dataset 1: Zero-parameter Airy noisy saddle-node collapse & N^(1/3) critical scaling."""
    t0 = time.time()
    nf_iii = saddle_node_normal_form(0.5, 0.5, 2.0)
    nf_iiip = saddle_node_normal_form(0.5, 0.5, 1.6)

    # 1a. Full collapse grid for Regime III (0.5, 2.0, T=0.5)
    Ns_collapse = np.array([100, 200, 400, 800, 1600, 3200], dtype=int)
    z_grid = np.array([-0.8, -0.6, -0.4, -0.2, 0.0, 0.25, 0.5, 0.8, 1.2, 1.8, 2.5, 3.5, 5.0], dtype=float)
    n_runs_collapse = 350

    eps_iii = np.empty((len(Ns_collapse), len(z_grid)), dtype=float)
    tau_mean_iii = np.empty_like(eps_iii)
    tau_se_iii = np.empty_like(eps_iii)
    coll_frac_iii = np.empty_like(eps_iii)

    for iN, N in enumerate(Ns_collapse):
        lam_t = nf_iii["lam_t_unit"] * (N ** (1.0 / 3.0))
        lam_eps = nf_iii["lam_eps_unit"] / (N ** (2.0 / 3.0))
        for iz, z in enumerate(z_grid):
            eps = nf_iii["eps_c"] + z * lam_eps
            eps_iii[iN, iz] = eps
            # Generous t_max >= 20 * expected theoretical MFPT to eliminate right-censoring bias
            expected = lam_t * airy_universal_mfpt(z)
            t_max = max(2500.0, min(40000.0, 18.0 * expected))
            taus, coll = _run_wm_mfpt(
                lib, 0.5, 0.5, 2.0, eps, int(N),
                R0=0.40, x0=0.90, t_max=t_max, r_thresh=0.01,
                n_runs=n_runs_collapse, seed=100000 + iN * 100 + iz,
                n_threads=n_threads,
            )
            tau_mean_iii[iN, iz] = float(np.mean(taus))
            tau_se_iii[iN, iz] = float(np.std(taus, ddof=1) / np.sqrt(len(taus)))
            coll_frac_iii[iN, iz] = float(np.mean(coll))
        print(
            f"[Airy III] N={N:4d}: z=0 tau/lam_t={tau_mean_iii[iN, 4]/(nf_iii['lam_t_unit']*N**(1/3)):.3f} "
            f"(theory {nf_iii['F_airy_0']:.3f}), min_coll={coll_frac_iii[iN].min()*100:.1f}%",
            flush=True,
        )

    # 1b. Cross-regime universality points on Regime III' (0.5, 1.6, T=0.5)
    Ns_iiip = np.array([400, 1600], dtype=int)
    z_iiip = np.array([-0.6, -0.3, 0.0, 0.4, 1.0, 2.0, 4.0], dtype=float)
    eps_iiip = np.empty((len(Ns_iiip), len(z_iiip)), dtype=float)
    tau_mean_iiip = np.empty_like(eps_iiip)
    tau_se_iiip = np.empty_like(eps_iiip)
    coll_frac_iiip = np.empty_like(eps_iiip)

    for iN, N in enumerate(Ns_iiip):
        lam_t = nf_iiip["lam_t_unit"] * (N ** (1.0 / 3.0))
        lam_eps = nf_iiip["lam_eps_unit"] / (N ** (2.0 / 3.0))
        for iz, z in enumerate(z_iiip):
            eps = nf_iiip["eps_c"] + z * lam_eps
            eps_iiip[iN, iz] = eps
            expected = lam_t * airy_universal_mfpt(z)
            t_max = max(4000.0, min(60000.0, 18.0 * expected))
            taus, coll = _run_wm_mfpt(
                lib, 0.5, 0.5, 1.6, eps, int(N),
                R0=0.40, x0=0.90, t_max=t_max, r_thresh=0.01,
                n_runs=300, seed=200000 + iN * 100 + iz,
                n_threads=n_threads,
            )
            tau_mean_iiip[iN, iz] = float(np.mean(taus))
            tau_se_iiip[iN, iz] = float(np.std(taus, ddof=1) / np.sqrt(len(taus)))
            coll_frac_iiip[iN, iz] = float(np.mean(coll))
        print(
            f"[Airy III'] N={N:4d}: z=0 tau/lam_t={tau_mean_iiip[iN, 2]/(nf_iiip['lam_t_unit']*N**(1/3)):.3f} "
            f"(theory {nf_iiip['F_airy_0']:.3f}), min_coll={coll_frac_iiip[iN].min()*100:.1f}%",
            flush=True,
        )

    # 1c. High-statistics critical N^(1/3) scaling at eps = eps_c across 8 system sizes
    Ns_crit = np.array([50, 100, 200, 400, 800, 1600, 3200, 6400], dtype=int)
    tau_crit_mean = np.empty(len(Ns_crit), dtype=float)
    tau_crit_se = np.empty(len(Ns_crit), dtype=float)
    for iN, N in enumerate(Ns_crit):
        n_r = 600 if N <= 1600 else 350
        taus, coll = _run_wm_mfpt(
            lib, 0.5, 0.5, 2.0, nf_iii["eps_c"], int(N),
            R0=0.40, x0=0.90, t_max=20000.0, r_thresh=0.01,
            n_runs=n_r, seed=300000 + iN,
            n_threads=n_threads,
        )
        tau_crit_mean[iN] = float(np.mean(taus))
        tau_crit_se[iN] = float(np.std(taus, ddof=1) / np.sqrt(len(taus)))
    slope_crit = float(np.polyfit(np.log(Ns_crit[2:]), np.log(tau_crit_mean[2:]), 1)[0])
    print(
        f"[Critical N^(1/3)] N=6400 tau/N^(1/3)={tau_crit_mean[-1]/(6400**(1/3)):.3f} "
        f"(theory {nf_iii['crit_prefactor']:.3f}), slope(N>=200)={slope_crit:.4f} [{time.time()-t0:.1f}s]",
        flush=True,
    )

    # 1d. Raw eps curves for panel 3(a) across fixed physical eps range [0.056, 0.082]
    eps_raw = np.linspace(0.056, 0.082, 20)
    Ns_raw = np.array([100, 200, 400, 800, 1600, 3200], dtype=int)
    tau_raw_mean = np.empty((len(Ns_raw), len(eps_raw)), dtype=float)
    tau_raw_se = np.empty_like(tau_raw_mean)
    coll_raw_frac = np.empty_like(tau_raw_mean)
    for iN, N in enumerate(Ns_raw):
        lam_t = nf_iii["lam_t_unit"] * (N ** (1.0 / 3.0))
        lam_eps = nf_iii["lam_eps_unit"] / (N ** (2.0 / 3.0))
        for ie, eps in enumerate(eps_raw):
            z = (eps - nf_iii["eps_c"]) / lam_eps
            if z < -1.15:
                # Deep Kramers regime: cap at t_max=8000 for collapse probability & lower bound
                t_max = 8000.0
            else:
                t_max = max(2000.0, min(25000.0, 15.0 * lam_t * airy_universal_mfpt(z)))
            taus, coll = _run_wm_mfpt(
                lib, 0.5, 0.5, 2.0, float(eps), int(N),
                R0=0.40, x0=0.90, t_max=t_max, r_thresh=0.01,
                n_runs=250, seed=400000 + iN * 100 + ie,
                n_threads=n_threads,
            )
            tau_raw_mean[iN, ie] = float(np.mean(taus))
            tau_raw_se[iN, ie] = float(np.std(taus, ddof=1) / np.sqrt(len(taus)))
            coll_raw_frac[iN, ie] = float(np.mean(coll))

    np.savez_compressed(
        out_dir / "prl_airy_collapse.npz",
        Ns_collapse=Ns_collapse,
        z_grid=z_grid,
        eps_iii=eps_iii,
        tau_mean_iii=tau_mean_iii,
        tau_se_iii=tau_se_iii,
        coll_frac_iii=coll_frac_iii,
        Ns_iiip=Ns_iiip,
        z_iiip=z_iiip,
        eps_iiip=eps_iiip,
        tau_mean_iiip=tau_mean_iiip,
        tau_se_iiip=tau_se_iiip,
        coll_frac_iiip=coll_frac_iiip,
        Ns_crit=Ns_crit,
        tau_crit_mean=tau_crit_mean,
        tau_crit_se=tau_crit_se,
        eps_raw=eps_raw,
        Ns_raw=Ns_raw,
        tau_raw_mean=tau_raw_mean,
        tau_raw_se=tau_raw_se,
        coll_raw_frac=coll_raw_frac,
    )
    return {
        "normal_form_III": nf_iii,
        "normal_form_IIIp": nf_iiip,
        "critical_slope_Nge200": round(slope_crit, 4),
        "critical_tau_over_N13_N6400": round(float(tau_crit_mean[-1] / (6400 ** (1.0 / 3.0))), 3),
    }


def compute_dataset_2_effective_threshold(lib: ctypes.CDLL, out_dir: Path, n_threads: int) -> dict:
    """Dataset 2: Collapse probability P_collapse(eps, N) over t_hor=300 and eps_c^eff(N)."""
    t0 = time.time()
    ec, _ = critical_threshold_and_rsn(0.5, 2.0)
    Ns = np.array([100, 150, 200, 300, 400, 600, 800, 1200, 1600, 3200], dtype=int)
    eps_grid = np.linspace(0.032, 0.078, 36)
    t_hor = 300.0
    n_runs = 400

    p_coll = np.empty((len(Ns), len(eps_grid)), dtype=float)
    eps_eff = np.empty(len(Ns), dtype=float)
    for iN, N in enumerate(Ns):
        for ie, eps in enumerate(eps_grid):
            _, coll = _run_wm_mfpt(
                lib, 0.5, 0.5, 2.0, float(eps), int(N),
                R0=0.40, x0=0.90, t_max=t_hor, r_thresh=0.01,
                n_runs=n_runs, seed=500000 + iN * 100 + ie,
                n_threads=n_threads,
            )
            p_coll[iN, ie] = float(np.mean(coll))
        # Explicit local 50% crossing interpolation (never silently returns an unbracketed endpoint)
        crossed = False
        for k in range(len(eps_grid) - 1):
            if p_coll[iN, k] <= 0.5 <= p_coll[iN, k + 1] and p_coll[iN, k + 1] > p_coll[iN, k]:
                y0, y1 = p_coll[iN, k], p_coll[iN, k + 1]
                x0, x1 = eps_grid[k], eps_grid[k + 1]
                eps_eff[iN] = x0 + (0.5 - y0) * (x1 - x0) / (y1 - y0)
                crossed = True
                break
        if not crossed:
            eps_eff[iN] = float("nan")
        print(
            f"[Eff threshold] N={N:4d}: eps_c^eff={eps_eff[iN]:.5f}, shift={ec - eps_eff[iN]:+.5f}",
            flush=True,
        )

    shift = ec - eps_eff
    pos = shift > 1e-4
    slope_eff = float(np.polyfit(np.log(Ns[pos]), np.log(shift[pos]), 1)[0])
    print(f"[Eff threshold] Fitted shift ~ N^({slope_eff:.3f}) (theory ~ -0.667) [{time.time()-t0:.1f}s]", flush=True)

    np.savez_compressed(
        out_dir / "prl_effective_threshold.npz",
        Ns=Ns,
        eps_grid=eps_grid,
        p_coll=p_coll,
        eps_eff=eps_eff,
        eps_c=np.array([ec]),
        t_hor=np.array([t_hor]),
    )
    return {
        "eps_c": round(float(ec), 6),
        "t_hor": t_hor,
        "eps_eff_by_N": {str(int(N)): round(float(e), 5) for N, e in zip(Ns, eps_eff)},
        "shift_power_law_slope": round(slope_eff, 4),
    }


def compute_dataset_3_finiteN_survival(lib: ctypes.CDLL, out_dir: Path, n_threads: int) -> dict:
    """Dataset 3: Finite-N stochastic basin survival S_N(eps, T) over uniform ICs in Regime III'."""
    t0 = time.time()
    eC, eD = 0.5, 1.6
    ec, _ = critical_threshold_and_rsn(eC, eD)
    eps_vals = np.concatenate(([0.0, 0.002, 0.005], np.linspace(0.01, 0.135, 24)))
    Ns = np.array([100, 300, 1000], dtype=int)
    Ts = np.array([0.2, 0.5, 1.0], dtype=float)
    n_ic = 1000
    t_hor = 200.0

    rng = np.random.default_rng(261299)
    init_R = rng.uniform(0.0, 1.0, size=n_ic)
    init_x = rng.uniform(0.0, 1.0, size=n_ic)

    surv = np.empty((len(Ts), len(Ns), len(eps_vals)), dtype=float)
    for iT, T in enumerate(Ts):
        for iN, N in enumerate(Ns):
            for ie, eps in enumerate(eps_vals):
                s = _run_wm_survival(
                    lib, float(T), eC, eD, float(eps), int(N),
                    t_hor=t_hor, r_persist=0.03,
                    init_R=init_R, init_x=init_x,
                    seed=600000 + iT * 10000 + iN * 100 + ie,
                    n_threads=n_threads,
                )
                surv[iT, iN, ie] = float(np.mean(s))
            peak_idx = int(np.argmax(surv[iT, iN]))
            print(
                f"[Finite-N S_N] T={T:.1f}, N={N:4d}: S(0)={surv[iT,iN,0]*100:.1f}% -> "
                f"peak={surv[iT,iN,peak_idx]*100:.1f}% at eps={eps_vals[peak_idx]:.3f} "
                f"(gain={(surv[iT,iN,peak_idx]-surv[iT,iN,0])*100:+.1f} pp)",
                flush=True,
            )

    np.savez_compressed(
        out_dir / "prl_finiteN_survival.npz",
        eps_vals=eps_vals,
        Ns=Ns,
        Ts=Ts,
        surv=surv,
        eps_c=np.array([ec]),
        n_ic=np.array([n_ic]),
        t_hor=np.array([t_hor]),
    )
    print(f"[Finite-N S_N done in {time.time()-t0:.1f}s]", flush=True)
    return {
        "n_ic": n_ic,
        "t_hor": t_hor,
        "summary_T0p2": {
            f"N={int(N)}": {
                "S_at_0": round(float(surv[0, iN, 0] * 100), 2),
                "S_peak": round(float(surv[0, iN].max() * 100), 2),
                "eps_opt": round(float(eps_vals[int(np.argmax(surv[0, iN]))]), 4),
            }
            for iN, N in enumerate(Ns)
        },
        "summary_T0p5": {
            f"N={int(N)}": {
                "S_at_0": round(float(surv[1, iN, 0] * 100), 2),
                "S_peak": round(float(surv[1, iN].max() * 100), 2),
                "eps_opt": round(float(eps_vals[int(np.argmax(surv[1, iN]))]), 4),
            }
            for iN, N in enumerate(Ns)
        },
    }


def exact_general_fold(
    eC: float,
    eD: float,
    p_bias: float,
    w_fn,
    r_theta: float,
) -> tuple[float, float]:
    """Exact saddle-node threshold (eps_c, R_SN) for general smooth monotone w(R) and bias p."""
    delta = eD - eC
    if p_bias * eC + (1.0 - p_bias) * eD <= 1.0 + 1e-12:
        return 1.0, 0.0
    r_max = min(r_theta, 1.0 - eC) - 1e-10

    def phi(r: float) -> float:
        x_s = (r + eD - 1.0) / delta
        g = (-float(w_fn(r))) * r * x_s * (1.0 - x_s)
        h = x_s - p_bias
        if g <= 0.0 or h <= 0.0:
            return 0.0
        return float(g / (g + h))

    # Coarse scan + golden-section refinement for unique unimodal maximum on (0, r_max)
    r_grid = np.linspace(1e-6, r_max, 2000)
    vals = np.array([phi(float(r)) for r in r_grid])
    idx = int(np.argmax(vals))
    lo = float(r_grid[max(0, idx - 2)])
    hi = float(r_grid[min(len(r_grid) - 1, idx + 2)])
    gr = 0.5 * (np.sqrt(5.0) - 1.0)
    c_pt = hi - gr * (hi - lo)
    d_pt = lo + gr * (hi - lo)
    fc, fd = phi(c_pt), phi(d_pt)
    for _ in range(70):
        if fc < fd:
            lo = c_pt
            c_pt = d_pt
            fc = fd
            d_pt = lo + gr * (hi - lo)
            fd = phi(d_pt)
        else:
            hi = d_pt
            d_pt = c_pt
            fd = fc
            c_pt = hi - gr * (hi - lo)
            fc = phi(c_pt)
    r_sn = 0.5 * (lo + hi)
    return float(phi(r_sn)), float(r_sn)


def exact_general_basin_area(
    T: float,
    eC: float,
    eD: float,
    eps: float,
    p_bias: float,
    w_fn,
    dw_fn,
    r_theta: float,
    fold_cache: tuple[float, float] | None = None,
) -> float:
    """Exact infinite-time basin area of the asymptotically stable positive equilibrium E_+^*.

    Uses adaptive backward tracing of W^s(E_-^*) augmented with the exact line-integral
    state dA/ds = x * (dR/ds) so area accuracy matches the ODE tolerance directly (no
    polygon chord error). Strictly 0 for eps > eps_c (and excludes the half-stable fold
    at eps = eps_c, where E_+^* and E_-^* coalesce).
    """
    if p_bias * eC + (1.0 - p_bias) * eD <= 1.0 + 1e-12:
        return 1.0
    ec, r_sn = fold_cache if fold_cache is not None else exact_general_fold(eC, eD, p_bias, w_fn, r_theta)
    if eps >= ec - 1e-12:
        return 0.0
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

    # Exact Jacobian at saddle E_-^*
    r0, x0 = float(saddle[0]), float(saddle[1])
    w0 = float(w_fn(r0))
    dw0 = float(dw_fn(r0))
    J = np.array(
        [
            [-T * r0, T * delta * r0],
            [-(1.0 - eps) * (dw0 * r0 + w0) * x0 * (1.0 - x0), -(1.0 - eps) * w0 * r0 * (1.0 - 2.0 * x0) - eps],
        ],
        dtype=float,
    )
    eigvals, eigvecs = np.linalg.eig(J)
    idx_s = int(np.argmin(eigvals.real))
    v_s = eigvecs[:, idx_s].real
    v_s = v_s / np.linalg.norm(v_s)

    def bw_rhs_aug(_t: float, y: np.ndarray) -> tuple[float, float, float]:
        r, x = float(y[0]), float(y[1])
        dr = -T * r * (1.0 - r - (eD - delta * x))
        dx = (1.0 - eps) * float(w_fn(r)) * r * x * (1.0 - x) - eps * (p_bias - x)
        # Augmented Green's theorem integral: integral of 0.5 * (R dx - x dR) along the separatrix
        da = 0.5 * (r * dx - x * dr)
        return (dr, dx, da)

    def hit_box(_t: float, y: np.ndarray) -> float:
        return min(float(y[0]) - 1e-10, 1.0 - float(y[0]), float(y[1]), 1.0 - float(y[1]))

    hit_box.terminal = True  # type: ignore[attr-defined]
    hit_box.direction = -1  # type: ignore[attr-defined]

    end_pts = []
    branch_areas = []
    branches_xy = []
    for sign in (+1.0, -1.0):
        y_start = np.clip(saddle + sign * 1e-7 * v_s, 1e-12, 1.0 - 1e-12)
        # Initial tiny segment from saddle to y_start
        da0 = 0.5 * (saddle[0] * (y_start[1] - saddle[1]) - saddle[1] * (y_start[0] - saddle[0]))
        y0 = np.array([y_start[0], y_start[1], da0], dtype=float)
        t_horizon = 5000.0
        sol = None
        for _ in range(5):
            sol = solve_ivp(
                bw_rhs_aug,
                (0.0, t_horizon),
                y0,
                method="DOP853",
                events=hit_box,
                rtol=1e-9,
                atol=1e-12,
                max_step=max(2.0, 5.0 / max(T, 0.1)),
            )
            if len(sol.y_events[0]) > 0:
                break
            t_horizon *= 4.0
        assert sol is not None and len(sol.y_events[0]) > 0, (
            f"Backward separatrix did not hit [0,1]^2 boundary by t={t_horizon} "
            f"for T={T}, eC={eC}, eD={eD}, eps={eps}, p={p_bias}"
        )
        hit3 = sol.y_events[0][0]
        hit_xy = np.clip(hit3[:2], 0.0, 1.0)
        if hit_xy[0] <= 2e-10:
            hit_xy[0] = 0.0
        end_pts.append(hit_xy)
        branch_areas.append(float(hit3[2]))
        branches_xy.append(np.vstack((sol.y[:2, :-1].T, hit_xy[None, :])))

    # Oriented separatrix from end_pts[0] -> saddle -> end_pts[1]
    # Along reversed branch 0, integral is -branch_areas[0]; along branch 1, +branch_areas[1]
    sep_integral = -branch_areas[0] + branch_areas[1]
    sep_xy = np.vstack((branches_xy[0][::-1], saddle[None, :], branches_xy[1]))
    s0 = _perimeter_s(end_pts[0])
    s1 = _perimeter_s(end_pts[1])
    sb_u = s0 if s0 >= s1 else s0 + 4.0
    arc = [end_pts[1]]
    for k in range(8):
        cs, cpt = _PERIMETER_CORNERS[k % 4]
        val = cs + 4.0 * (k // 4)
        if s1 + 1e-7 < val < sb_u - 1e-7:
            arc.append(cpt)
    arc.append(end_pts[0])
    # Exact signed Green's theorem integral along straight perimeter boundary segments from end_pts[1] -> end_pts[0]
    bdy_integral = 0.0
    for k in range(len(arc) - 1):
        pA, pB = arc[k], arc[k + 1]
        bdy_integral += 0.5 * (pA[0] * pB[1] - pA[1] * pB[0])
    area = abs(sep_integral + bdy_integral)
    poly = np.vstack([sep_xy] + ([np.asarray(arc[1:-1])] if len(arc) > 2 else []))
    return float(area if _point_in_polygon(stable, poly) else 1.0 - area)


def _exact_general_basin_curve(
    T: float,
    eC: float,
    eD: float,
    eps_vals: np.ndarray,
    p_bias: float,
    w_fn,
    dw_fn,
    r_theta: float,
) -> tuple[np.ndarray, float]:
    """Exact infinite-time basin curve A_inf(eps) with strict zero above eps_c."""
    ec, r_sn = exact_general_fold(eC, eD, p_bias, w_fn, r_theta)
    out = np.empty(len(eps_vals), dtype=float)
    for ie, eps in enumerate(eps_vals):
        out[ie] = exact_general_basin_area(
            T, eC, eD, float(eps), p_bias, w_fn, dw_fn, r_theta, fold_cache=(ec, r_sn)
        )
    return out, ec


def compute_dataset_4_universality(lib: ctypes.CDLL, out_dir: Path, n_threads: int) -> dict:
    """Dataset 4: Exact infinite-time nonlinear w(R), asymmetric bias p (incl. T*(p)),
    and structured-network (ER & 2D lattice) survival (T=0.2, 1.0, 1.5) & trajectory benchmarks.
    """
    t0 = time.time()
    eps_u = np.concatenate(([1e-4, 0.005], np.linspace(0.01, 0.16, 31)))

    # 4a. Nonlinear feedback w(R) in Regime III' (0.5, 1.6) via EXACT backward stable manifolds
    w_specs = {
        "linear": (lambda r: 2.0 * r - 1.0, lambda r: 2.0, 0.5),
        "tanh4_0p5": (lambda r: np.tanh(4.0 * (r - 0.5)), lambda r: 4.0 / (np.cosh(4.0 * (r - 0.5)) ** 2), 0.5),
        "tanh8_0p5": (lambda r: np.tanh(8.0 * (r - 0.5)), lambda r: 8.0 / (np.cosh(8.0 * (r - 0.5)) ** 2), 0.5),
        "tanh4_0p4": (lambda r: np.tanh(4.0 * (r - 0.4)), lambda r: 4.0 / (np.cosh(4.0 * (r - 0.4)) ** 2), 0.4),
    }
    w_curves: dict[str, np.ndarray] = {}
    w_ecs: dict[str, float] = {}
    for name, (wfn, dwfn, rth) in w_specs.items():
        c_slow, ec_w = _exact_general_basin_curve(0.2, 0.5, 1.6, eps_u, 0.5, wfn, dwfn, rth)
        c_fast, _ = _exact_general_basin_curve(1.5, 0.5, 1.6, eps_u, 0.5, wfn, dwfn, rth)
        fold_c = exact_general_fold(0.5, 1.6, 0.5, wfn, rth)
        a_fold_s = exact_general_basin_area(0.2, 0.5, 1.6, ec_w - 2e-4, 0.5, wfn, dwfn, rth, fold_cache=fold_c)
        a_fold_f = exact_general_basin_area(1.5, 0.5, 1.6, ec_w - 2e-4, 0.5, wfn, dwfn, rth, fold_cache=fold_c)
        w_curves[f"w_{name}_slow"] = c_slow
        w_curves[f"w_{name}_fast"] = c_fast
        w_curves[f"w_{name}_ec"] = np.array([ec_w])
        w_curves[f"w_{name}_fold_vals"] = np.array([ec_w - 2e-4, a_fold_s, a_fold_f])
        w_ecs[name] = ec_w
        d_slow = (c_slow.max() - c_slow[0]) * 100
        d_fast_sub = (c_fast[eps_u < ec_w].min() - c_fast[0]) * 100
        print(
            f"[Univ w(R) EXACT] {name:10s}: eps_c={ec_w:.6f} | slow peak={d_slow:+.2f} pp, "
            f"fast min(sub)={d_fast_sub:+.2f} pp | max above eps_c={c_slow[eps_u > ec_w].max() if np.any(eps_u > ec_w) else 0.0:.1f}",
            flush=True,
        )

    # 4b. Asymmetric exploration bias p in {0.42, 0.50, 0.58} at (0.5, 1.75) across THREE timescales
    # T = 0.15 (slow), T = 1.20 (moderate-fast: p=0.58 still positive!), T = 3.50 (ultra-fast: ALL negative!)
    lin_w, lin_dw, lin_rth = w_specs["linear"]
    p_vals = [0.42, 0.50, 0.58]
    p_curves: dict[str, np.ndarray] = {}
    p_summary: dict[str, dict[str, float]] = {}
    for pv in p_vals:
        tag = f"p{int(round(pv * 100))}"
        c_s, ec_p = _exact_general_basin_curve(0.15, 0.5, 1.75, eps_u, pv, lin_w, lin_dw, lin_rth)
        c_f, _ = _exact_general_basin_curve(1.20, 0.5, 1.75, eps_u, pv, lin_w, lin_dw, lin_rth)
        c_uf, _ = _exact_general_basin_curve(3.50, 0.5, 1.75, eps_u, pv, lin_w, lin_dw, lin_rth)
        fold_p = exact_general_fold(0.5, 1.75, pv, lin_w, lin_rth)
        af_s = exact_general_basin_area(0.15, 0.5, 1.75, ec_p - 2e-4, pv, lin_w, lin_dw, lin_rth, fold_cache=fold_p)
        af_f = exact_general_basin_area(1.20, 0.5, 1.75, ec_p - 2e-4, pv, lin_w, lin_dw, lin_rth, fold_cache=fold_p)
        af_uf = exact_general_basin_area(3.50, 0.5, 1.75, ec_p - 2e-4, pv, lin_w, lin_dw, lin_rth, fold_cache=fold_p)
        p_curves[f"asym_{tag}_slow"] = c_s
        p_curves[f"asym_{tag}_fast"] = c_f
        p_curves[f"asym_{tag}_ufast"] = c_uf
        p_curves[f"asym_{tag}_ec"] = np.array([ec_p])
        p_curves[f"asym_{tag}_fold_vals"] = np.array([ec_p - 2e-4, af_s, af_f, af_uf])

        # Exact gain at matched eps_ref = 0.025 (and peak subcritical gain)
        a_ref_s = exact_general_basin_area(0.15, 0.5, 1.75, 0.025, pv, lin_w, lin_dw, lin_rth) - c_s[0]
        a_ref_f = exact_general_basin_area(1.20, 0.5, 1.75, 0.025, pv, lin_w, lin_dw, lin_rth) - c_f[0]
        a_ref_uf = exact_general_basin_area(3.50, 0.5, 1.75, 0.025, pv, lin_w, lin_dw, lin_rth) - c_uf[0]
        p_summary[tag] = {
            "p": pv,
            "E_p": round(pv * 0.5 + (1.0 - pv) * 1.75, 4),
            "eps_c": round(ec_p, 6),
            "dA_0p025_T0p15_pp": round(a_ref_s * 100, 2),
            "dA_0p025_T1p20_pp": round(a_ref_f * 100, 2),
            "dA_0p025_T3p50_pp": round(a_ref_uf * 100, 2),
            "slow_peak_pp": round((c_s.max() - c_s[0]) * 100, 2),
        }
        print(
            f"[Univ asym EXACT] p={pv:.2f} (E(p)={pv*0.5+(1-pv)*1.75:.3f}, eps_c={ec_p:.5f}): "
            f"dA(0.025) T=0.15:{a_ref_s*100:+.2f} pp | T=1.20:{a_ref_f*100:+.2f} pp | T=3.50:{a_ref_uf*100:+.2f} pp",
            flush=True,
        )

    # 4b-ii. Exact sign-reversal timescale boundary T*(p) solving Delta A(eps_ref=0.025, T*; p) = 0
    p_boundary = np.array([0.40, 0.42, 0.44, 0.46, 0.48, 0.50, 0.52, 0.54, 0.56, 0.57, 0.58, 0.585], dtype=float)
    T_star_p = np.empty_like(p_boundary)
    eps_ref_tstar = 0.025
    eps_base_tstar = 1e-4
    for ip, pv in enumerate(p_boundary):
        fold_c = exact_general_fold(0.5, 1.75, float(pv), lin_w, lin_rth)
        def diff_T(logT: float) -> float:
            Tv = float(np.exp(logT))
            a1 = exact_general_basin_area(Tv, 0.5, 1.75, eps_ref_tstar, float(pv), lin_w, lin_dw, lin_rth, fold_cache=fold_c)
            a0 = exact_general_basin_area(Tv, 0.5, 1.75, eps_base_tstar, float(pv), lin_w, lin_dw, lin_rth, fold_cache=fold_c)
            return a1 - a0
        hi_logT = np.log(5.0) if pv <= 0.58 else np.log(8.0)
        if diff_T(hi_logT) > 0.0:
            hi_logT = np.log(15.0)
        T_star_p[ip] = float(np.exp(brentq(diff_T, np.log(0.15), hi_logT, xtol=2e-3)))
        print(f"  [T*(p)] p={pv:.3f} -> T*={T_star_p[ip]:.3f}", flush=True)
    print(
        f"[Sign-reversal T*(p) at eps=0.025] T*(0.42)={np.interp(0.42, p_boundary, T_star_p):.3f}, "
        f"T*(0.50)={np.interp(0.50, p_boundary, T_star_p):.3f}, "
        f"T*(0.58)={np.interp(0.58, p_boundary, T_star_p):.3f}",
        flush=True,
    )
    p_curves["tstar_p_grid"] = p_boundary
    p_curves["tstar_T_vals"] = T_star_p
    p_curves["tstar_eps_ref"] = np.array([eps_ref_tstar])

    # 4c. Structured-network stochastic survival curves (N = 400: WM vs ER <k>=6 vs 2D lattice)
    # Computed at slow (T=0.2), moderate (T=1.0), AND fast (T=1.5) directly inside prl_universality.npz!
    N_net = 400
    lat_rp, lat_ci = build_2d_lattice_csr(20)
    er_rp, er_ci = build_er_graph_csr(N_net, 6.0, seed=261277)

    eps_net = np.concatenate(([0.0, 0.005], np.linspace(0.015, 0.135, 15)))
    n_ic_net = 400
    rng = np.random.default_rng(261288)
    init_R_net = rng.uniform(0.0, 1.0, size=n_ic_net)
    init_x_net = rng.uniform(0.0, 1.0, size=n_ic_net)

    net_surv: dict[str, np.ndarray] = {}
    for T_tag, T_val, seed_off in (("slow", 0.2, 0), ("fast", 1.0, 1000), ("fast15", 1.5, 2000)):
        wm_s = np.empty(len(eps_net), dtype=float)
        er_s = np.empty(len(eps_net), dtype=float)
        lt_s = np.empty(len(eps_net), dtype=float)
        for ie, eps in enumerate(eps_net):
            s_wm = _run_wm_survival(
                lib, T_val, 0.5, 1.6, float(eps), N_net, 200.0, 0.03,
                init_R_net, init_x_net, seed=700000 + seed_off + ie, n_threads=n_threads,
            )
            s_er = _run_network_abm(
                lib, T_val, 0.5, 1.6, float(eps), er_rp, er_ci, 200.0,
                init_R_net, init_x_net, seed=710000 + seed_off + ie, n_threads=n_threads,
            )["survived"]
            s_lt = _run_network_abm(
                lib, T_val, 0.5, 1.6, float(eps), lat_rp, lat_ci, 200.0,
                init_R_net, init_x_net, seed=720000 + seed_off + ie, n_threads=n_threads,
            )["survived"]
            wm_s[ie] = float(np.mean(s_wm))
            er_s[ie] = float(np.mean(s_er))
            lt_s[ie] = float(np.mean(s_lt))
        net_surv[f"net_wm_{T_tag}"] = wm_s
        net_surv[f"net_er_{T_tag}"] = er_s
        net_surv[f"net_lat_{T_tag}"] = lt_s
        print(
            f"[Univ net {T_tag:6s} T={T_val:.1f}] WM:{wm_s[0]*100:.1f}%->{wm_s.max()*100:.1f}% (min_sub={wm_s[eps_net<0.115].min()*100:.1f}%) | "
            f"ER:{er_s[0]*100:.1f}%->{er_s.max()*100:.1f}% | "
            f"2D-Lat:{lt_s[0]*100:.1f}%->{lt_s.max()*100:.1f}%",
            flush=True,
        )

    # 4d. Network time-series trajectories across all 6 Figure-1 benchmark cases (for SM Fig. S3)
    cases = figure1_six_cases()
    traj_arrays: dict[str, np.ndarray] = {}
    n_traj = 50
    init_R_50 = np.full(n_traj, 0.5, dtype=float)
    init_x_50 = np.full(n_traj, 0.5, dtype=float)
    for idx, case in enumerate(cases):
        p = case.parameters
        er_res = _run_network_abm(
            lib, p.T, p.c, p.d, p.eps, er_rp, er_ci, 150.0,
            init_R_50, init_x_50, seed=800000 + idx * 100, n_threads=n_threads, sample_dt=0.5,
        )
        lt_res = _run_network_abm(
            lib, p.T, p.c, p.d, p.eps, lat_rp, lat_ci, 150.0,
            init_R_50, init_x_50, seed=810000 + idx * 100, n_threads=n_threads, sample_dt=0.5,
        )
        t_arr = er_res["time"]
        ode_arr = ode_trajectory(p, t_arr, np.array([0.5, 0.5]))
        traj_arrays[f"traj_{case.label}_time"] = t_arr
        traj_arrays[f"traj_{case.label}_ode"] = ode_arr
        traj_arrays[f"traj_{case.label}_er_mean"] = np.column_stack(
            (er_res["traj_R"].mean(axis=0), er_res["traj_x"].mean(axis=0))
        )
        traj_arrays[f"traj_{case.label}_lat_mean"] = np.column_stack(
            (lt_res["traj_R"].mean(axis=0), lt_res["traj_x"].mean(axis=0))
        )
        traj_arrays[f"traj_{case.label}_er_R"] = er_res["traj_R"]
        traj_arrays[f"traj_{case.label}_lat_R"] = lt_res["traj_R"]
        traj_arrays[f"traj_{case.label}_er_x"] = er_res["traj_x"]
        traj_arrays[f"traj_{case.label}_lat_x"] = lt_res["traj_x"]

    print(f"[Universality + Network ABM done in {time.time()-t0:.1f}s]", flush=True)
    np.savez_compressed(
        out_dir / "prl_universality.npz",
        eps_u=eps_u,
        eps_net=eps_net,
        **w_curves,
        **p_curves,
        **net_surv,
        **traj_arrays,
    )
    i109 = int(np.argmin(np.abs(eps_net - 0.1092857)))
    return {
        "N_network": N_net,
        "er_mean_degree": round(float(len(er_ci) / N_net), 3),
        "lattice_shape": "20x20 periodic (k=4)",
        "network_slow_gains_pp": {
            "well_mixed": round(float((net_surv["net_wm_slow"].max() - net_surv["net_wm_slow"][0]) * 100), 2),
            "erdos_renyi": round(float((net_surv["net_er_slow"].max() - net_surv["net_er_slow"][0]) * 100), 2),
            "square_lattice": round(float((net_surv["net_lat_slow"].max() - net_surv["net_lat_slow"][0]) * 100), 2),
        },
        "network_fast15_drops_at_0p109_pp": {
            "eps": round(float(eps_net[i109]), 6),
            "well_mixed": round(float((net_surv["net_wm_fast15"][i109] - net_surv["net_wm_fast15"][0]) * 100), 2),
            "erdos_renyi": round(float((net_surv["net_er_fast15"][i109] - net_surv["net_er_fast15"][0]) * 100), 2),
            "square_lattice": round(float((net_surv["net_lat_fast15"][i109] - net_surv["net_lat_fast15"][0]) * 100), 2),
        },
        "nonlinear_exact_eps_c": {k: round(v, 6) for k, v in w_ecs.items()},
        "nonlinear_slow_gains_pp": {
            name: round(float((w_curves[f"w_{name}_slow"].max() - w_curves[f"w_{name}_slow"][0]) * 100), 2)
            for name in w_specs
        },
        "asymmetric_bias_exact": p_summary,
        "tstar_sign_reversal": {
            "eps_ref": eps_ref_tstar,
            "T_star_at_p0p42": round(float(np.interp(0.42, p_boundary, T_star_p)), 3),
            "T_star_at_p0p50": round(float(np.interp(0.50, p_boundary, T_star_p)), 3),
            "T_star_at_p0p58": round(float(np.interp(0.58, p_boundary, T_star_p)), 3),
        },
    }


def main() -> None:
    out_dir = Path(__file__).resolve().parents[2] / "data" / "prl"
    out_dir.mkdir(parents=True, exist_ok=True)
    n_threads = min(8, os.cpu_count() or 4)
    print(f"Compiling/loading C ABM kernel (using {n_threads} threads)...", flush=True)
    lib = load_c_lib()

    t_all = time.time()
    summary_path = out_dir / "prl_summary.json"
    if "--dataset4-only" in sys.argv and summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        summary["dataset4_universality"] = compute_dataset_4_universality(lib, out_dir, n_threads)
        summary["n_threads"] = n_threads
    else:
        summary = {
            "n_threads": n_threads,
            "dataset1_airy": compute_dataset_1_airy(lib, out_dir, n_threads),
            "dataset2_effective_threshold": compute_dataset_2_effective_threshold(lib, out_dir, n_threads),
            "dataset3_finiteN_survival": compute_dataset_3_finiteN_survival(lib, out_dir, n_threads),
            "dataset4_universality": compute_dataset_4_universality(lib, out_dir, n_threads),
        }
    summary["total_elapsed_seconds"] = round(time.time() - t_all, 1)
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"PRL DATASETS COMPLETE in {summary['total_elapsed_seconds']}s -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
