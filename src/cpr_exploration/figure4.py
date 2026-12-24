"""Figure 4: Global parameter-space phase structure, bifurcations, ghost scaling,
beneficial-exploration resilience gain window, and resilience-yield Pareto trajectories.

Strictly separates calculation from plotting:
  - compute_figure4_data(): computes and caches all verified numerical arrays in source_data/figure4/
  - build_figure4() / plot_figure4(): loads cached NPZ/JSON only and exports 4 publication formats
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
from scipy.integrate import solve_ivp

from .figure3 import polygon_area
from .model import (
    Parameters,
    critical_threshold_and_rsn,
    interior_equilibria,
    jacobian,
    rhs,
)
from .style import (
    CLOSED_SPINE_COLOR,
    CLOSED_SPINE_WIDTH,
    COOPERATION_COLOR,
    GRID_ALPHA,
    GRID_COLOR,
    GRID_LINE_WIDTH,
    MM_TO_INCH,
    PERSIST_COLOR,
    RESOURCE_COLOR,
    WARNING_COLOR,
    apply_publication_style,
    export_figure,
)


# Refined perceptual scientific colormaps (freed from single-hue restriction)
RISK_CMAP = LinearSegmentedColormap.from_list(
    "cpr_fragility_risk",
    ["#9B3A33", "#D47A4A", "#EBD6AE", "#74B0AE", "#1E5B70", "#143754"],
    N=1025,
)
GAIN_CMAP = LinearSegmentedColormap.from_list(
    "cpr_resilience_gain",
    ["#A43E37", "#DE8F6E", "#F8F7F4", "#6FB3B0", "#175C6B"],
    N=1025,
)
REGIME_I_TINT = "#E6F1EF"
COLLAPSE_HATCH_BG = "#F3F1ED"

_PERIMETER_CORNERS = (
    (0.0, np.array([0.0, 0.0])),
    (1.0, np.array([1.0, 0.0])),
    (2.0, np.array([1.0, 1.0])),
    (3.0, np.array([0.0, 1.0])),
)

FIGURE4_CAPTION = (
    "Fig. 4. Global parameter-space regime structure, bifurcations, beneficial exploration window, "
    "and resilience-stock trade-off. "
    "(a) Two-parameter regime landscape in extraction space (ê_C, ê_D): the diagonal e_mid = (ê_C + ê_D)/2 = 1 "
    "(Regime II) separates collapse-proof Regime I (eps_c = 1) from saddle-node collapse Regime III, "
    "where warm-to-cool shading and contours display the exact critical threshold eps_c(ê_C, ê_D); markers "
    "locate benchmark cases I (0.1, 1.5), II (0.5, 1.5), III (0.5, 2.0), and moderate Regime III' (0.5, 1.6). "
    "(b) Unified bifurcation diagram of equilibrium resource R*(eps) across all four benchmark pairs "
    "(solid: stable; dashed: saddle; markers: transcritical bifurcation at eps_c = 0.20 and saddle-node folds). "
    "(c) Signed resilience gain Delta A(eps, T) = A(eps, T) - A(0+, T) versus exploration rate eps and "
    "resource growth rate T in Regime III' (ê_C = 0.5, ê_D = 1.6): teal shading highlights the beneficial "
    "exploration window (Delta A > 0, up to +11.6%) bounded by Delta A = 0 (solid black) and bisected by "
    "the optimal-resilience ridge eps_opt(T) (gold), beyond which exploration erodes resilience (coral) "
    "and triggers abrupt collapse past eps_c ~= 0.120 (hatched). "
    "(d) Direct left-to-right comparison of persistence basin area A(eps) (upper solid curves for "
    "T = 0.2, 0.5, 1.0; stars mark resilience maxima) and equilibrium resource stock R*(eps) (lower dashed "
    "curve) across the same exploration range in Regime III': increasing eps always lowers steady-state stock, "
    "yet moderate exploration expands global resilience under slow-to-moderate resource growth before both "
    "collapse abruptly to zero beyond eps_c."
)


def _perimeter_s(pt: np.ndarray) -> float:
    r, x = float(pt[0]), float(pt[1])
    tol = 1e-5
    if x <= tol:
        return r
    if r >= 1.0 - tol:
        return 1.0 + x
    if x >= 1.0 - tol:
        return 2.0 + (1.0 - r)
    return 3.0 + (1.0 - x)


def _point_in_polygon(pt: np.ndarray, poly: np.ndarray) -> bool:
    px, py = float(pt[0]), float(pt[1])
    inside = False
    n = len(poly)
    for i in range(n):
        x1, y1 = float(poly[i, 0]), float(poly[i, 1])
        x2, y2 = float(poly[(i + 1) % n, 0]), float(poly[(i + 1) % n, 1])
        if ((y1 > py) != (y2 > py)) and (px < (x2 - x1) * (py - y1) / (y2 - y1 + 1e-30) + x1):
            inside = not inside
    return inside


def exact_persistence_basin_area(p: Parameters) -> float:
    """Compute exact persistence basin area in [0, 1]^2 via adaptive backward separatrix tracing."""
    eqs = interior_equilibria(p)
    if len(eqs) < 2:
        return 0.0 if p.e_mid > 1.0 else 1.0

    saddle, stable = eqs[0], eqs[1]
    eigvals, eigvecs = np.linalg.eig(jacobian(saddle, p))
    idx_s = int(np.argmin(eigvals.real))
    v_s = eigvecs[:, idx_s].real
    v_s = v_s / np.linalg.norm(v_s)

    T, c, d, eps = p.T, p.c, p.d, p.eps
    delta = d - c

    def bw_rhs(_t: float, y: np.ndarray) -> tuple[float, float]:
        r, x = y[0], y[1]
        dr = T * r * (1.0 - r - (d - delta * x))
        dx = (1.0 - eps) * r * (1.0 - 2.0 * r) * x * (1.0 - x) + eps * (0.5 - x)
        return (-dr, -dx)

    def hit_box(_t: float, y: np.ndarray) -> float:
        return min(y[0], 1.0 - y[0], y[1], 1.0 - y[1])

    hit_box.terminal = True  # type: ignore[attr-defined]
    hit_box.direction = -1  # type: ignore[attr-defined]

    branches = []
    for sign in (+1.0, -1.0):
        y0 = saddle + sign * 1e-6 * v_s
        y0 = np.clip(y0, 1e-12, 1.0 - 1e-12)
        t_horizon = 5000.0
        sol = None
        for _ in range(5):
            sol = solve_ivp(
                bw_rhs,
                (0.0, t_horizon),
                y0,
                method="DOP853",
                events=hit_box,
                rtol=1e-9,
                atol=1e-12,
                max_step=min(2.0, max(0.4, 0.1 / max(T, 1e-3))),
            )
            if len(sol.y_events[0]) > 0:
                break
            t_horizon *= 4.0
        assert sol is not None and len(sol.y_events[0]) > 0, (
            f"Backward separatrix did not hit [0,1]^2 boundary by t={t_horizon} "
            f"for T={T}, c={c}, d={d}, eps={eps}"
        )
        pts = sol.y.T
        hit = np.clip(sol.y_events[0][0], 0.0, 1.0)
        pts = np.vstack((pts[:-1], hit[None, :]))
        branches.append(pts)

    sep = np.vstack((branches[0][::-1], saddle[None, :], branches[1]))
    s0 = _perimeter_s(sep[0])
    s1 = _perimeter_s(sep[-1])
    sb_u = s0 if s0 >= s1 else s0 + 4.0
    arc = []
    for k in range(8):
        cs, cpt = _PERIMETER_CORNERS[k % 4]
        val = cs + 4.0 * (k // 4)
        if s1 + 1e-7 < val < sb_u - 1e-7:
            arc.append(cpt)
    poly = np.vstack([sep] + ([np.asarray(arc)] if arc else []))
    area = polygon_area(poly)
    return float(area if _point_in_polygon(stable, poly) else 1.0 - area)


def _compute_panel_a(n_grid: int) -> dict[str, np.ndarray]:
    c_vals = np.linspace(0.02, 0.98, n_grid)
    d_vals = np.linspace(1.02, 2.50, n_grid)
    eps_c_grid = np.full((n_grid, n_grid), np.nan, dtype=float)
    r_sn_grid = np.full((n_grid, n_grid), np.nan, dtype=float)
    for id_idx, d in enumerate(d_vals):
        for ic_idx, c in enumerate(c_vals):
            if 0.5 * (c + d) > 1.0 + 1e-9:
                ec, rsn = critical_threshold_and_rsn(float(c), float(d))
                eps_c_grid[id_idx, ic_idx] = ec
                r_sn_grid[id_idx, ic_idx] = rsn
            else:
                eps_c_grid[id_idx, ic_idx] = 1.0
                r_sn_grid[id_idx, ic_idx] = 1.0 - 0.5 * (c + d)
    return {"c_vals": c_vals, "d_vals": d_vals, "eps_c": eps_c_grid, "r_sn": r_sn_grid}


def _compute_panel_b(n_eps: int = 240) -> dict[str, np.ndarray]:
    eps_max = 0.30
    eps_i = np.linspace(1e-4, eps_max, n_eps)
    r_i = np.array([interior_equilibria(Parameters(0.5, 0.1, 1.5, float(e)))[0][0] for e in eps_i])

    ec_ii, _ = critical_threshold_and_rsn(0.5, 1.5)
    eps_ii = np.linspace(1e-4, ec_ii - 1e-6, n_eps)
    r_ii = np.array([interior_equilibria(Parameters(0.5, 0.5, 1.5, float(e)))[0][0] for e in eps_ii])
    eps_ii = np.append(eps_ii, ec_ii)
    r_ii = np.append(r_ii, 0.0)

    def _fold_branches(c: float, d: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
        ec, rsn = critical_threshold_and_rsn(c, d)
        theta = np.linspace(0.0, 0.5 * np.pi, n_eps)
        e_arr = 1e-4 + (ec - 1e-4 - 1e-7) * np.sin(theta)
        r_lo = np.empty_like(e_arr)
        r_hi = np.empty_like(e_arr)
        for idx, e in enumerate(e_arr):
            p = Parameters(0.5, c, d, float(e))
            eqs = interior_equilibria(p)
            r_lo[idx], r_hi[idx] = eqs[0][0], eqs[1][0]
            for eq in eqs:
                if float(np.linalg.norm(rhs(0.0, eq, p))) > 1e-11:
                    raise RuntimeError(f"Bifurcation residual exceeded 1e-11 at c={c}, d={d}, eps={e}")
        e_arr = np.append(e_arr, ec)
        r_lo = np.append(r_lo, rsn)
        r_hi = np.append(r_hi, rsn)
        return e_arr, r_lo, r_hi, ec, rsn

    e_iii, r_iii_lo, r_iii_hi, ec_iii, rsn_iii = _fold_branches(0.5, 2.0)
    e_iiip, r_iiip_lo, r_iiip_hi, ec_iiip, rsn_iiip = _fold_branches(0.5, 1.6)
    return {
        "eps_i": eps_i,
        "r_i": r_i,
        "eps_ii": eps_ii,
        "r_ii": r_ii,
        "ec_ii": np.array([ec_ii]),
        "eps_iii": e_iii,
        "r_iii_lo": r_iii_lo,
        "r_iii_hi": r_iii_hi,
        "fold_iii": np.array([ec_iii, rsn_iii]),
        "eps_iiip": e_iiip,
        "r_iiip_lo": r_iiip_lo,
        "r_iiip_hi": r_iiip_hi,
        "fold_iiip": np.array([ec_iiip, rsn_iiip]),
    }


def _compute_panel_c(n_pts: int = 24) -> dict[str, np.ndarray]:
    delta_eps = np.logspace(-6, -2, n_pts)
    out: dict[str, np.ndarray] = {"delta_eps": delta_eps}
    for key, c, d in (("iii", 0.5, 2.0), ("iiip", 0.5, 1.6)):
        ec, _ = critical_threshold_and_rsn(c, d)
        taus = np.empty_like(delta_eps)
        for idx, de in enumerate(delta_eps):
            p = Parameters(0.5, c, d, float(ec + de))

            def hit_r(_t: float, y: np.ndarray) -> float:
                return float(y[0] - 0.01)

            hit_r.terminal = True  # type: ignore[attr-defined]
            hit_r.direction = -1  # type: ignore[attr-defined]
            sol = solve_ivp(
                lambda t, y: rhs(t, y, p),
                (0.0, 2.5e5),
                [0.4, 0.9],
                method="RK45",
                events=hit_r,
                rtol=1e-10,
                atol=1e-12,
            )
            taus[idx] = float(sol.t_events[0][0])
        out[f"tau_{key}"] = taus
        out[f"c_ghost_{key}"] = np.array([float(taus[0] * np.sqrt(delta_eps[0]))])
        slope = float(np.polyfit(np.log10(delta_eps[:14]), np.log10(taus[:14]), 1)[0])
        out[f"slope_{key}"] = np.array([slope])
    return out


def _compute_basin_map(
    c: float,
    d: float,
    n_t: int,
    n_eps_sub: int,
    n_eps_sup: int = 6,
) -> dict[str, np.ndarray]:
    ec, rsn = critical_threshold_and_rsn(c, d)
    t_vals = np.geomspace(0.05, 2.0, n_t)
    eps_sub = np.linspace(0.0006, ec * 0.992, n_eps_sub)
    eps_sup = np.linspace(ec * 1.008, ec * 1.18, n_eps_sup)
    eps_vals = np.concatenate((eps_sub, eps_sup))

    basin = np.zeros((n_t, len(eps_vals)), dtype=float)
    opt_eps = np.zeros(n_t, dtype=float)
    opt_area = np.zeros(n_t, dtype=float)
    for it, t_val in enumerate(t_vals):
        for ie, eps in enumerate(eps_sub):
            p = Parameters(T=float(t_val), c=c, d=d, eps=float(eps))
            basin[it, ie] = exact_persistence_basin_area(p)
        best_idx = int(np.argmax(basin[it, :n_eps_sub]))
        opt_eps[it] = eps_sub[best_idx]
        opt_area[it] = basin[it, best_idx]

    return {
        "t_vals": t_vals,
        "eps_vals": eps_vals,
        "basin": basin,
        "eps_c": np.array([ec]),
        "r_sn": np.array([rsn]),
        "opt_eps": opt_eps,
        "opt_area": opt_area,
    }


def _compute_panel_pareto(n_pts: int = 45) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    frac = np.linspace(0.005, 0.994, n_pts)
    out["frac"] = frac

    # Moderate Regime III' (0.5, 1.6): T = 0.2, 0.5, 1.0
    ec_p, rsn_p = critical_threshold_and_rsn(0.5, 1.6)
    eps_p = frac * ec_p
    r_p = np.array([interior_equilibria(Parameters(0.5, 0.5, 1.6, float(e)))[1][0] for e in eps_p])
    out["iiip_eps"] = eps_p
    out["iiip_eps_c"] = np.array([ec_p])
    out["iiip_r_star"] = r_p
    out["iiip_yield"] = 4.0 * r_p * (1.0 - r_p)
    for t_val in (0.2, 0.5, 1.0):
        key = f"iiip_basin_T{str(t_val).replace('.', 'p')}"
        out[key] = np.array(
            [exact_persistence_basin_area(Parameters(t_val, 0.5, 1.6, float(e))) for e in eps_p],
            dtype=float,
        )

    # Benchmark Regime III (0.5, 2.0): T = 0.1 (slow rescue) and T = 0.5 (lose-lose)
    ec_3, rsn_3 = critical_threshold_and_rsn(0.5, 2.0)
    eps_3 = frac * ec_3
    r_3 = np.array([interior_equilibria(Parameters(0.5, 0.5, 2.0, float(e)))[1][0] for e in eps_3])
    out["iii_eps"] = eps_3
    out["iii_eps_c"] = np.array([ec_3])
    out["iii_r_star"] = r_3
    out["iii_yield"] = 4.0 * r_3 * (1.0 - r_3)
    for t_val in (0.1, 0.5):
        key = f"iii_basin_T{str(t_val).replace('.', 'p')}"
        out[key] = np.array(
            [exact_persistence_basin_area(Parameters(t_val, 0.5, 2.0, float(e))) for e in eps_3],
            dtype=float,
        )

    return out


def compute_figure4_data(
    out_dir: Path,
    map_grid: int = 100,
    basin_nt: int = 28,
    basin_neps: int = 34,
    force: bool = False,
) -> dict:
    """Compute and archive all Figure 4 source arrays and verification summaries."""
    out_dir.mkdir(parents=True, exist_ok=True)
    files = {
        "a": out_dir / "figure4_panel_a_regime_map.npz",
        "b": out_dir / "figure4_panel_b_bifurcations.npz",
        "c": out_dir / "figure4_panel_c_scaling.npz",
        "d": out_dir / "figure4_panel_d_basin_III.npz",
        "e": out_dir / "figure4_panel_e_basin_IIIp.npz",
        "pareto": out_dir / "figure4_panel_pareto.npz",
    }

    if force or not files["a"].exists():
        np.savez_compressed(files["a"], **_compute_panel_a(map_grid))
        print(f"Figure 4(a): computed {map_grid}x{map_grid} (c, d) eps_c map", flush=True)
    if force or not files["b"].exists():
        np.savez_compressed(files["b"], **_compute_panel_b(240 if map_grid >= 80 else 60))
        print("Figure 4(b): computed verified 1D bifurcation branches", flush=True)
    if force or not files["c"].exists():
        pc = _compute_panel_c(24 if map_grid >= 80 else 10)
        np.savez_compressed(files["c"], **pc)
        print(f"Figure 4(c): ghost slopes III={pc['slope_iii'][0]:.4f}, III'={pc['slope_iiip'][0]:.4f}", flush=True)
    if force or not files["d"].exists():
        pd = _compute_basin_map(0.5, 2.0, n_t=basin_nt, n_eps_sub=basin_neps)
        np.savez_compressed(files["d"], **pd)
        print(f"Figure 4(d): computed {basin_nt}x{basin_neps} basin map for III (0.5, 2.0)", flush=True)
    if force or not files["e"].exists():
        pe = _compute_basin_map(0.5, 1.6, n_t=basin_nt, n_eps_sub=basin_neps)
        np.savez_compressed(files["e"], **pe)
        print(f"Figure 4(e): computed {basin_nt}x{basin_neps} basin map for III' (0.5, 1.6)", flush=True)
    if force or not files["pareto"].exists():
        pp = _compute_panel_pareto(45 if map_grid >= 80 else 16)
        np.savez_compressed(files["pareto"], **pp)
        print("Figure 4(pareto): computed resilience-yield Pareto trajectories", flush=True)

    loaded = {k: {key: arr for key, arr in np.load(path, allow_pickle=False).items()} for k, path in files.items()}
    pe_b = loaded["e"]["basin"]
    pe_sub = loaded["e"]["eps_vals"] < float(loaded["e"]["eps_c"][0])
    dA_e = pe_b[:, pe_sub] - pe_b[:, :1]
    summary = {
        "map_grid": map_grid,
        "basin_nt": basin_nt,
        "basin_neps": basin_neps,
        "benchmarks": {
            "I": {"c": 0.1, "d": 1.5, "eps_c": 1.0},
            "II": {"c": 0.5, "d": 1.5, "eps_c": round(float(loaded["b"]["ec_ii"][0]), 6)},
            "III": {
                "c": 0.5,
                "d": 2.0,
                "eps_c": round(float(loaded["b"]["fold_iii"][0]), 6),
                "r_sn": round(float(loaded["b"]["fold_iii"][1]), 6),
            },
            "III_prime": {
                "c": 0.5,
                "d": 1.6,
                "eps_c": round(float(loaded["b"]["fold_iiip"][0]), 6),
                "r_sn": round(float(loaded["b"]["fold_iiip"][1]), 6),
            },
        },
        "ghost_scaling": {
            "III_slope": round(float(loaded["c"]["slope_iii"][0]), 5),
            "III_C_ghost": round(float(loaded["c"]["c_ghost_iii"][0]), 4),
            "IIIp_slope": round(float(loaded["c"]["slope_iiip"][0]), 5),
            "IIIp_C_ghost": round(float(loaded["c"]["c_ghost_iiip"][0]), 4),
        },
        "resilience_gain_IIIp": {
            "max_gain_pct": round(float(dA_e.max() * 100), 2),
            "min_loss_pct": round(float(dA_e.min() * 100), 2),
            "positive_window_frac_pct": round(float((dA_e > 0.002).mean() * 100), 1),
        },
    }
    (out_dir / "config.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def load_figure4_data(source_dir: Path) -> dict[str, dict[str, np.ndarray]]:
    mapping = {
        "a": "figure4_panel_a_regime_map.npz",
        "b": "figure4_panel_b_bifurcations.npz",
        "c": "figure4_panel_c_scaling.npz",
        "d": "figure4_panel_d_basin_III.npz",
        "e": "figure4_panel_e_basin_IIIp.npz",
        "pareto": "figure4_panel_pareto.npz",
    }
    data: dict[str, dict[str, np.ndarray]] = {}
    for k, fname in mapping.items():
        with np.load(source_dir / fname, allow_pickle=False) as loaded:
            data[k] = {arr_key: loaded[arr_key] for arr_key in loaded.files}
    return data


def _style_closed_axes(ax) -> None:
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color(CLOSED_SPINE_COLOR)
        spine.set_linewidth(CLOSED_SPINE_WIDTH)


def _add_panel_label(ax, letter: str, x_off: float = -0.17, y_off: float = 1.055) -> None:
    ax.text(
        x_off,
        y_off,
        f"({letter})",
        transform=ax.transAxes,
        fontsize=8.2,
        fontweight="bold",
        ha="left",
        va="bottom",
        color="#111111",
    )


def _smooth_optimal_ridge(
    eps_sub: np.ndarray, t_vals: np.ndarray, basin_sub: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    step = float(eps_sub[1] - eps_sub[0])
    ridge_e, ridge_t = [], []
    for it in range(len(t_vals)):
        row = basin_sub[it]
        idx = int(np.argmax(row))
        gain = float(row[idx] - row[0])
        if gain > 0.004 and idx > 0:
            e_pk = float(eps_sub[idx])
            if 0 < idx < len(eps_sub) - 1:
                y0, y1, y2 = float(row[idx - 1]), float(row[idx]), float(row[idx + 1])
                denom = y0 - 2.0 * y1 + y2
                if denom < -1e-12:
                    delta = np.clip(0.5 * (y0 - y2) / denom, -0.5, 0.5)
                    e_pk = float(eps_sub[idx] + delta * step)
            ridge_e.append(e_pk)
            ridge_t.append(float(t_vals[it]))
    return np.asarray(ridge_e, dtype=float), np.asarray(ridge_t, dtype=float)


def _add_direction_arrow(ax, x_arr: np.ndarray, y_arr: np.ndarray, idx: int, color: str) -> None:
    """Place a crisp directional arrowhead along a parametric curve at index idx."""
    i0 = max(0, idx - 1)
    i1 = min(len(x_arr) - 1, idx + 1)
    ax.annotate(
        "",
        xy=(x_arr[i1], y_arr[i1]),
        xytext=(x_arr[i0], y_arr[i0]),
        arrowprops=dict(arrowstyle="-|>", color=color, lw=1.0, mutation_scale=8.5, shrinkA=0, shrinkB=0),
        zorder=7,
    )


def build_figure4(data: dict[str, dict[str, np.ndarray]]) -> plt.Figure:
    """Build clean, directly readable 2x2 Figure 4 (180 mm x 148 mm).

    (a) Global tipping threshold map eps_c(c, d)
    (b) Unified 1D bifurcation diagram R*(eps)
    (c) Signed resilience-gain window Delta A(eps, T) vs. resource growth rate T
    (d) Direct left-to-right trade-off: persistence basin A(eps) vs. steady-state stock R*(eps)
    """
    apply_publication_style(font_size=7.0)
    fig = plt.figure(figsize=(180.0 * MM_TO_INCH, 148.0 * MM_TO_INCH))

    # Symmetrical 2x2 coordinates with exact vertical column & colorbar alignment
    ax_a = fig.add_axes([0.080, 0.560, 0.355, 0.365])
    cax_a = fig.add_axes([0.445, 0.560, 0.013, 0.365])
    ax_b = fig.add_axes([0.575, 0.560, 0.400, 0.365])

    ax_c = fig.add_axes([0.080, 0.085, 0.355, 0.365])
    cax_c = fig.add_axes([0.445, 0.085, 0.013, 0.365])
    ax_d = fig.add_axes([0.575, 0.085, 0.400, 0.365])

    # ------------------------------------------------------------------
    # (a) Global Tipping-Threshold Risk Map eps_c(c, d)
    # ------------------------------------------------------------------
    pa = data["a"]
    c_vals, d_vals, eps_c = pa["c_vals"], pa["d_vals"], pa["eps_c"]
    cc, dd = np.meshgrid(c_vals, d_vals)
    reg3_mask = 0.5 * (cc + dd) > 1.0 + 1e-9
    eps_c_masked = np.where(reg3_mask, eps_c, np.nan)

    ax_a.set_facecolor(REGIME_I_TINT)
    norm_a = Normalize(vmin=0.0, vmax=0.33)
    im_a = ax_a.pcolormesh(
        c_vals,
        d_vals,
        eps_c_masked,
        cmap=RISK_CMAP,
        norm=norm_a,
        shading="auto",
        rasterized=True,
        zorder=1,
    )
    levels_a = [0.02, 0.05, 0.10, 0.15, 0.20]
    cs_a = ax_a.contour(
        c_vals,
        d_vals,
        eps_c_masked,
        levels=levels_a,
        colors=["#FCEEEA", "#FCEEEA", "#2D363F", "#FFFFFF", "#FFFFFF"],
        linewidths=0.65,
        zorder=3,
    )
    ax_a.clabel(
        cs_a,
        fmt="%.2f",
        inline=True,
        inline_spacing=2.2,
        fontsize=6.0,
        manual=[(0.79, 1.85), (0.64, 1.92), (0.45, 1.85), (0.29, 1.86), (0.14, 1.98)],
    )
    c_line = np.linspace(0.02, 0.98, 200)
    ax_a.plot(c_line, 2.0 - c_line, color="#141414", lw=1.45, zorder=5)
    ax_a.text(
        0.26,
        1.19,
        "Regime I\n" + r"(collapse-proof, $\varepsilon_c=1$)",
        fontsize=6.2,
        color="#1E5B70",
        ha="center",
        va="center",
        zorder=6,
    )
    ax_a.text(
        0.84,
        2.32,
        "Regime III\n" + r"($\bar{e}_{\mathrm{mid}}>1$)",
        fontsize=6.2,
        color="#FFFFFF",
        fontweight="bold",
        ha="center",
        va="center",
        zorder=6,
    )
    pts = [
        (0.1, 1.5, "I", (0.0, 0.10), PERSIST_COLOR, "o"),
        (0.5, 1.5, "II", (-0.06, -0.10), WARNING_COLOR, "o"),
        (0.5, 2.0, "III", (-0.075, 0.08), RESOURCE_COLOR, "o"),
        (0.5, 1.6, "III'", (0.075, 0.05), COOPERATION_COLOR, "D"),
    ]
    for cx, dy, lbl, (ox, oy), col, mk in pts:
        ax_a.plot(cx, dy, marker=mk, ms=4.8, mfc=col, mec="white", mew=0.7, zorder=8)
        ax_a.text(cx + ox, dy + oy, lbl, fontsize=6.5, fontweight="bold", color="#141414", ha="center", va="center", zorder=9)

    ax_a.set_xlim(0.02, 0.98)
    ax_a.set_ylim(1.02, 2.50)
    ax_a.set_xticks([0.0, 0.25, 0.50, 0.75, 1.0])
    ax_a.set_yticks([1.0, 1.5, 2.0, 2.5])
    ax_a.set_xlabel(r"Cooperator extraction $\hat{e}_C$")
    ax_a.set_ylabel(r"Defector extraction $\hat{e}_D$")
    ax_a.set_title(r"Critical exploration threshold $\varepsilon_c(\hat{e}_C, \hat{e}_D)$", fontsize=7.5, fontweight="bold", pad=5.5)
    _style_closed_axes(ax_a)
    _add_panel_label(ax_a, "a", x_off=-0.145)

    cb_a = fig.colorbar(im_a, cax=cax_a)
    cb_a.set_ticks([0.0, 0.1, 0.2, 0.3])
    cb_a.ax.tick_params(labelsize=6.0, length=2.2, pad=2.0)
    cb_a.ax.set_title(r"$\varepsilon_c$", fontsize=6.8, pad=4.5, color="#111111")
    cb_a.outline.set_linewidth(0.55)
    cb_a.outline.set_edgecolor(CLOSED_SPINE_COLOR)

    # ------------------------------------------------------------------
    # (b) Unified 1D Bifurcation Diagram R*(eps)
    # ------------------------------------------------------------------
    pb = data["b"]
    ax_b.set_axisbelow(True)
    ax_b.grid(True, color=GRID_COLOR, lw=GRID_LINE_WIDTH, alpha=GRID_ALPHA)

    ax_b.plot(pb["eps_i"], pb["r_i"], color=PERSIST_COLOR, lw=1.50, label=r"Regime I ($\hat{e}_C=0.1, \hat{e}_D=1.5$)")
    ax_b.plot(pb["eps_ii"], pb["r_ii"], color=WARNING_COLOR, lw=1.50, label=r"Regime II ($\hat{e}_C=0.5, \hat{e}_D=1.5$)")
    ax_b.plot(pb["eps_iiip"], pb["r_iiip_hi"], color=COOPERATION_COLOR, lw=1.50, label=r"Regime III' ($\hat{e}_C=0.5, \hat{e}_D=1.6$)")
    ax_b.plot(pb["eps_iiip"], pb["r_iiip_lo"], color=COOPERATION_COLOR, lw=1.00, ls="--", alpha=0.85)
    ax_b.plot(pb["eps_iii"], pb["r_iii_hi"], color=RESOURCE_COLOR, lw=1.55, label=r"Regime III ($\hat{e}_C=0.5, \hat{e}_D=2.0$)")
    ax_b.plot(pb["eps_iii"], pb["r_iii_lo"], color=RESOURCE_COLOR, lw=1.00, ls="--", alpha=0.85)

    ec_ii = float(pb["ec_ii"][0])
    f3 = pb["fold_iii"]
    f3p = pb["fold_iiip"]
    ax_b.plot(ec_ii, 0.0, "o", ms=4.8, mfc=WARNING_COLOR, mec="white", mew=0.65, zorder=8, clip_on=False)
    ax_b.plot(f3[0], f3[1], "o", ms=4.8, mfc=RESOURCE_COLOR, mec="white", mew=0.65, zorder=8)
    ax_b.plot(f3p[0], f3p[1], "D", ms=4.4, mfc=COOPERATION_COLOR, mec="white", mew=0.65, zorder=8)
    ax_b.annotate(
        "",
        xy=(f3[0], 0.015),
        xytext=(f3[0], f3[1] - 0.018),
        arrowprops=dict(arrowstyle="-|>", color=RESOURCE_COLOR, lw=0.85, ls=":", mutation_scale=7.5),
        zorder=6,
    )
    ax_b.annotate(
        "",
        xy=(f3p[0], 0.015),
        xytext=(f3p[0], f3p[1] - 0.018),
        arrowprops=dict(arrowstyle="-|>", color=COOPERATION_COLOR, lw=0.85, ls=":", mutation_scale=7.5),
        zorder=6,
    )

    ax_b.set_xlim(0.0, 0.28)
    ax_b.set_ylim(0.0, 0.54)
    ax_b.set_xticks([0.0, 0.07, 0.14, 0.21, 0.28])
    ax_b.set_yticks([0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
    ax_b.set_xlabel(r"Exploration rate $\varepsilon$")
    ax_b.set_ylabel(r"Equilibrium resource $R^*$")
    ax_b.set_title(r"Equilibrium bifurcations $R^*(\varepsilon)$", fontsize=7.5, fontweight="bold", pad=5.5)
    ax_b.legend(loc="upper right", fontsize=6.1, handlelength=1.8, labelspacing=0.30, borderaxespad=0.45)
    _style_closed_axes(ax_b)
    _add_panel_label(ax_b, "b", x_off=-0.13)

    # ------------------------------------------------------------------
    # (c) Signed Resilience-Gain Window Delta A(eps, T) vs Resource growth rate T
    # ------------------------------------------------------------------
    pe = data["e"]
    t_vals = pe["t_vals"]
    eps_vals = pe["eps_vals"]
    basin = pe["basin"]
    ec = float(pe["eps_c"][0])
    eps_max_row2 = float(eps_vals[-1])

    sub_mask = eps_vals < ec
    eps_sub = eps_vals[sub_mask]
    basin_sub = basin[:, sub_mask]
    dA_sub = basin_sub - basin_sub[:, :1]

    eps_ext = np.concatenate(([0.0], eps_sub, [ec]))
    dA_ext = np.hstack((np.zeros((len(t_vals), 1)), dA_sub, dA_sub[:, -1:]))

    ax_c.set_facecolor(COLLAPSE_HATCH_BG)
    ax_c.axvspan(
        ec,
        eps_max_row2,
        facecolor=COLLAPSE_HATCH_BG,
        edgecolor="#B9B5AD",
        hatch="////",
        lw=0.0,
        zorder=1,
    )

    norm_c = TwoSlopeNorm(vmin=-0.16, vcenter=0.0, vmax=0.12)
    im_c = ax_c.pcolormesh(
        eps_ext,
        t_vals,
        dA_ext,
        cmap=GAIN_CMAP,
        norm=norm_c,
        shading="gouraud",
        rasterized=True,
        zorder=2,
    )

    cs_pos = ax_c.contour(
        eps_ext,
        t_vals,
        dA_ext,
        levels=[0.04, 0.08],
        colors=["#FFFFFF", "#FFFFFF"],
        linewidths=0.62,
        zorder=4,
    )
    ax_c.clabel(cs_pos, fmt="+%.2f", inline=True, inline_spacing=2.0, fontsize=5.9,
                manual=[(0.024, 0.50), (0.040, 0.34)])

    cs_neg = ax_c.contour(
        eps_ext,
        t_vals,
        dA_ext,
        levels=[-0.12, -0.06],
        colors=["#FFFFFF", "#5E2B26"],
        linewidths=0.62,
        zorder=4,
    )
    ax_c.clabel(cs_neg, fmt="%.2f", inline=True, inline_spacing=2.0, fontsize=5.9,
                manual=[(0.110, 1.38), (0.095, 0.90)])

    ax_c.contour(
        eps_ext,
        t_vals,
        dA_ext,
        levels=[0.0015],
        colors=["#1D232A"],
        linewidths=1.10,
        zorder=5,
    )

    ridge_e, ridge_t = _smooth_optimal_ridge(eps_sub, t_vals, basin_sub)
    ax_c.plot(ridge_e, ridge_t, color="#F3C969", lw=1.75, ls="-", zorder=6)
    ax_c.axvline(ec, color="#141414", lw=1.25, ls="--", zorder=7)

    ax_c.text(
        0.072,
        0.310,
        "Beneficial\nwindow\n" + r"($\Delta\mathcal{A}>0$)",
        fontsize=6.1,
        fontweight="bold",
        color="#FFFFFF",
        ha="center",
        va="center",
        zorder=8,
    )
    ax_c.text(
        0.043,
        0.84,
        r"$\varepsilon_{\mathrm{opt}}(T)$",
        fontsize=6.2,
        fontweight="bold",
        color="#6E4E0A",
        ha="left",
        va="center",
        bbox=dict(facecolor="#F4F7F6", edgecolor="none", alpha=0.78, pad=0.5),
        zorder=8,
    )
    ax_c.text(
        0.065,
        1.52,
        r"Erosion ($\Delta\mathcal{A}<0$)",
        fontsize=6.1,
        fontweight="bold",
        color="#6D2822",
        ha="center",
        va="center",
        zorder=8,
    )
    ax_c.text(
        0.5 * (ec + eps_max_row2),
        0.34,
        "Collapse\n" + r"($\varepsilon>\varepsilon_c$)",
        fontsize=6.0,
        fontweight="bold",
        color="#4A4742",
        ha="center",
        va="center",
        rotation=90,
        bbox=dict(facecolor=COLLAPSE_HATCH_BG, edgecolor="none", alpha=0.88, pad=0.8),
        zorder=8,
    )
    ax_c.text(
        0.091,
        0.59,
        r"$\Delta\mathcal{A}=0$",
        fontsize=5.8,
        color="#1D232A",
        ha="center",
        va="center",
        bbox=dict(facecolor="#F8F7F4", edgecolor="none", alpha=0.85, pad=0.5),
        zorder=8,
    )

    ax_c.set_yscale("log")
    ax_c.set_xlim(0.0, eps_max_row2)
    ax_c.set_ylim(0.05, 2.0)
    ax_c.set_xticks([0.00, 0.03, 0.06, 0.09, 0.12])
    ax_c.set_yticks([0.05, 0.1, 0.2, 0.5, 1.0, 2.0])
    ax_c.set_yticklabels(["0.05", "0.1", "0.2", "0.5", "1.0", "2.0"])
    ax_c.minorticks_off()
    ax_c.set_xlabel(r"Exploration rate $\varepsilon$")
    ax_c.set_ylabel(r"Resource growth rate $T$")
    ax_c.set_title(
        r"Resilience gain $\Delta\mathcal{A}(\varepsilon, T)$: III' ($0.5, 1.6$)",
        fontsize=7.5,
        fontweight="bold",
        pad=5.5,
    )
    _style_closed_axes(ax_c)
    _add_panel_label(ax_c, "c", x_off=-0.145)

    cb_c = fig.colorbar(im_c, cax=cax_c)
    cb_c.set_ticks([-0.15, -0.10, -0.05, 0.00, 0.05, 0.10])
    cb_c.set_ticklabels(["-0.15", "-0.10", "-0.05", "0.00", "+0.05", "+0.10"])
    cb_c.ax.tick_params(labelsize=5.8, length=2.2, pad=2.0)
    cb_c.ax.set_title(r"$\Delta\mathcal{A}$", fontsize=6.8, pad=4.5, color="#111111")
    cb_c.outline.set_linewidth(0.55)
    cb_c.outline.set_edgecolor(CLOSED_SPINE_COLOR)

    # ------------------------------------------------------------------
    # (d) Direct Left-to-Right Trade-Off: Basin Area A(eps) vs Resource Stock R*(eps)
    # ------------------------------------------------------------------
    pp = data["pareto"]
    eps_p = pp["iiip_eps"]
    r_star = pp["iiip_r_star"]
    ax_d.set_axisbelow(True)
    ax_d.grid(True, color=GRID_COLOR, lw=GRID_LINE_WIDTH, alpha=GRID_ALPHA)

    # Matching hatched supercritical collapse zone (eps > eps_c)
    ax_d.axvspan(
        ec,
        eps_max_row2,
        facecolor=COLLAPSE_HATCH_BG,
        edgecolor="#B9B5AD",
        hatch="////",
        lw=0.0,
        zorder=1,
    )
    ax_d.axvline(ec, color="#141414", lw=1.20, ls="--", zorder=5)

    # Upper group: persistence basin area A(eps) for T = 0.2, 0.5, 1.0
    basin_specs = [
        ("iiip_basin_T0p2", "#144A5B", 1.65, r"Basin $\mathcal{A}$ ($T=0.2$, slow)", True),
        ("iiip_basin_T0p5", "#3C888D", 1.50, r"Basin $\mathcal{A}$ ($T=0.5$, medium)", True),
        ("iiip_basin_T1p0", "#89A9BA", 1.35, r"Basin $\mathcal{A}$ ($T=1.0$, fast)", False),
    ]
    for key, col, lw, lbl, mark_peak in basin_specs:
        arr = pp[key]
        ax_d.plot(eps_p, arr, color=col, lw=lw, label=lbl, zorder=4)
        # Vertical collapse drop at eps_c down to 0
        ax_d.plot([ec, ec], [0.0, float(arr[-1])], color=col, lw=0.85, ls=":", alpha=0.80, zorder=3)
        if mark_peak:
            ipk = int(np.argmax(arr))
            ax_d.plot(eps_p[ipk], arr[ipk], "*", ms=7.2, mfc="#F3C969", mec="#1A1A1A", mew=0.55, zorder=7)

    # Lower curve: equilibrium resource stock R*(eps) (independent of T)
    ax_d.plot(eps_p, r_star, color=COOPERATION_COLOR, lw=1.55, ls="--", label=r"Equilibrium stock $R^*$", zorder=4)
    ax_d.plot([ec, ec], [0.0, float(r_star[-1])], color=COOPERATION_COLOR, lw=0.90, ls=":", alpha=0.85, zorder=3)
    # Zero branch for eps > eps_c
    ax_d.plot([ec, eps_max_row2], [0.0, 0.0], color="#141414", lw=1.35, zorder=6, clip_on=False)

    # Clean collapse label matching panel (c)
    ax_d.text(
        0.5 * (ec + eps_max_row2),
        0.52,
        "Collapse\n" + r"($\varepsilon>\varepsilon_c$)",
        fontsize=6.0,
        fontweight="bold",
        color="#4A4742",
        ha="center",
        va="center",
        rotation=90,
        bbox=dict(facecolor=COLLAPSE_HATCH_BG, edgecolor="none", alpha=0.88, pad=0.8),
        zorder=8,
    )

    ax_d.set_xlim(0.0, eps_max_row2)
    ax_d.set_ylim(0.0, 1.04)
    ax_d.set_xticks([0.00, 0.03, 0.06, 0.09, 0.12])
    ax_d.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_d.set_xlabel(r"Exploration rate $\varepsilon$")
    ax_d.set_ylabel(r"Persistence basin $\mathcal{A}$  /  Resource $R^*$")
    ax_d.set_title(
        r"Resilience–stock trade-off: III' ($0.5, 1.6$)",
        fontsize=7.5,
        fontweight="bold",
        pad=5.5,
    )
    ax_d.legend(
        loc="lower left",
        fontsize=5.9,
        handlelength=1.8,
        labelspacing=0.28,
        borderaxespad=0.40,
        frameon=True,
        facecolor="white",
        framealpha=0.88,
        edgecolor="none",
    )
    _style_closed_axes(ax_d)
    _add_panel_label(ax_d, "d", x_off=-0.13)

    return fig


def plot_figure4(source_dir: Path, figures_dir: Path) -> list[Path]:
    data = load_figure4_data(source_dir)
    fig = build_figure4(data)
    outputs = export_figure(fig, figures_dir / "Figure4")
    (figures_dir / "Figure4_caption.txt").write_text(FIGURE4_CAPTION + "\n", encoding="utf-8")
    plt.close(fig)
    return outputs
