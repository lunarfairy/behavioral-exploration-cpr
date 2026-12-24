"""Figure 3: Phase-plane geometry, nullclines, separatrices, and basins of attraction.

Strictly separates calculation from plotting following cpr-updown conventions:
  - compute_figure3_data(): computes vector fields, closed-form nullclines, verified
    equilibria (||F|| < 1e-12) with Jacobian eigenvalues, exact backward-integrated
    separatrix W^s(E_-^*), and independent grid basin verification
  - build_figure3() / plot_figure3(): loads cached NPZ/JSON only and exports 4 formats
"""
from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

from .cases import FigureCase, figure1_six_cases
from .model import Parameters, critical_threshold_and_rsn, interior_equilibria, jacobian, rhs
from .numerics import integrate_log_resource_rk4
from .style import (
    CLOSED_SPINE_COLOR,
    CLOSED_SPINE_WIDTH,
    COOPERATION_COLOR,
    GRID_ALPHA,
    GRID_COLOR,
    GRID_LINE_WIDTH,
    MM_TO_INCH,
    RESOURCE_COLOR,
    apply_publication_style,
    export_figure,
)


PERSIST_BASIN_FILL = "#EAF3F6"     # Soft Morandi ice-blue (persistence basin)
COLLAPSE_BASIN_FILL = "#F1EFEA"    # Soft Morandi warm stone-grey (collapse basin)
STREAM_COLOR = "#8C98A4"           # Soft muted slate for vector streamlines
SEPARATRIX_COLOR = "#1E242B"       # Crisp charcoal for saddle stable manifold

FIGURE3_CASE_LABELS = ("I_low", "II_sub", "III_sub", "III_sup")

FIGURE3_PANEL_TITLES = {
    "I_low": (
        r"Regime I ($\bar{e}_{\mathrm{mid}} < 1$): global persistence",
        r"$\hat{e}_C=0.1,\; \hat{e}_D=1.5,\; \varepsilon=0.01$",
    ),
    "II_sub": (
        r"Regime II ($\bar{e}_{\mathrm{mid}} = 1$): critical persistence",
        r"$\hat{e}_C=0.5,\; \hat{e}_D=1.5,\; \varepsilon=0.05 < \varepsilon_c$",
    ),
    "III_sub": (
        r"Regime III ($\bar{e}_{\mathrm{mid}} > 1$): bistability",
        r"$\hat{e}_C=0.5,\; \hat{e}_D=2.0,\; \varepsilon=0.05 < \varepsilon_c$",
    ),
    "III_sup": (
        r"Regime III ($\bar{e}_{\mathrm{mid}} > 1$): saddle-node collapse",
        r"$\hat{e}_C=0.5,\; \hat{e}_D=2.0,\; \varepsilon=0.075 > \varepsilon_c$",
    ),
}

FIGURE3_CAPTION = (
    "Fig. 3. Phase-plane geometry of nullclines, equilibria, and basins of attraction across "
    "extraction regimes (T = 0.5, matching Figs. 1 and 2). "
    "Dashed blue and red curves denote the nontrivial resource nullcline (dR/dt = 0) and "
    "cooperation nullcline (dx/dt = 0), respectively; grey streamlines show the phase flow; "
    "filled and open circles mark stable and unstable/saddle equilibria; pale blue and warm grey "
    "shading distinguish persistence and extinction basins. "
    "(a) Regime I (ê_C = 0.1, ê_D = 1.5, eps = 0.01): the two nullclines intersect uniquely at the "
    "globally attracting focus E* = (0.490, 0.707), while E_0 = (0, 0.5) is a saddle. "
    "(b) Subcritical Regime II (ê_C = 0.5, ê_D = 1.5, eps = 0.05 < eps_c = 0.20): the dR/dt = 0 line "
    "passes directly through the non-hyperbolic boundary point E_0 = (0, 0.5), leaving E* = (0.321, 0.821) "
    "globally attracting on R > 0 with slow algebraic drift near R = 0. "
    "(c) Subcritical Regime III (ê_C = 0.5, ê_D = 2.0, eps = 0.05 < eps_c ~= 0.066): two interior "
    "intersections form a stable coexistence node E_+* = (0.248, 0.832) and a saddle E_-* = (0.059, 0.706); "
    "the exact stable manifold W^s(E_-^*) (solid charcoal) partitions [0, 1]^2 into a 47.8% persistence "
    "basin and a 52.2% extinction basin. "
    "(d) Supercritical Regime III (eps = 0.075 > eps_c): the cooperation nullcline drops below dR/dt = 0, "
    "annihilating E_+* and E_-^* and leaving a narrow ghost corridor before global collapse to E_0 = (0, 0.5)."
)


def figure3_four_cases() -> list[FigureCase]:
    by_label = {case.label: case for case in figure1_six_cases()}
    return [by_label[label] for label in FIGURE3_CASE_LABELS]


def cooperation_nullcline(r: np.ndarray, eps: float) -> np.ndarray:
    """Exact cancellation-free dx/dt = 0 nullcline x(R) on [0, 1] for eps > 0."""
    q = ((1.0 - eps) / eps) * r * (1.0 - 2.0 * r)
    delta = q / (2.0 * (1.0 + np.sqrt(1.0 + q * q)))
    return 0.5 + delta


def resource_nullcline(p: Parameters, n_points: int = 400) -> tuple[np.ndarray, np.ndarray]:
    """Nontrivial dR/dt = 0 nullcline clipped cleanly to [0, 1]^2."""
    r_lo = max(0.0, 1.0 - p.d)
    r_hi = min(1.0, 1.0 - p.c)
    r = np.linspace(r_lo, r_hi, n_points)
    x = (p.d - 1.0 + r) / p.delta
    return r, x


def _clip_exit_segment(p_in: np.ndarray, p_out: np.ndarray) -> np.ndarray:
    """Linearly intersect the final step crossing [0, 1]^2 with the unit-square boundary."""
    d = p_out - p_in
    t_candidates = []
    for coord in (0, 1):
        if d[coord] < 0.0 and p_out[coord] < 0.0:
            t_candidates.append((0.0 - p_in[coord]) / d[coord])
        elif d[coord] > 0.0 and p_out[coord] > 1.0:
            t_candidates.append((1.0 - p_in[coord]) / d[coord])
    t_hit = min(t_candidates) if t_candidates else 1.0
    t_hit = float(np.clip(t_hit, 0.0, 1.0))
    return np.clip(p_in + t_hit * d, 0.0, 1.0)


def _resample_arclength(points: np.ndarray, n_samples: int = 600) -> np.ndarray:
    """Resample a 2D polyline uniformly by cumulative arc length."""
    diffs = np.diff(points, axis=0)
    seg_len = np.hypot(diffs[:, 0], diffs[:, 1])
    s = np.concatenate(([0.0], np.cumsum(seg_len)))
    total = float(s[-1])
    if total <= 0.0:
        return points
    s_new = np.linspace(0.0, total, n_samples)
    r_new = np.interp(s_new, s, points[:, 0])
    x_new = np.interp(s_new, s, points[:, 1])
    return np.column_stack((r_new, x_new))


def trace_separatrix(
    p: Parameters,
    saddle: np.ndarray,
    dt: float = 0.005,
    max_steps: int = 80000,
    n_samples: int = 600,
) -> np.ndarray:
    """Trace both branches of the saddle stable manifold W^s(saddle) by backward RK4."""
    eigvals, eigvecs = np.linalg.eig(jacobian(saddle, p))
    idx_s = int(np.argmin(eigvals.real))
    if eigvals[idx_s].real >= 0.0:
        raise ValueError(f"Point {saddle} is not a saddle; eigenvalues={eigvals}")
    v_s = eigvecs[:, idx_s].real
    v_s = v_s / np.linalg.norm(v_s)

    def _trace_branch(sign: float) -> np.ndarray:
        y = saddle + sign * 1e-5 * v_s
        pts = [y.copy()]
        for _ in range(max_steps):
            k1 = -rhs(0.0, y, p)
            k2 = -rhs(0.0, y + 0.5 * dt * k1, p)
            k3 = -rhs(0.0, y + 0.5 * dt * k2, p)
            k4 = -rhs(0.0, y + dt * k3, p)
            y_next = y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            if y_next[0] < 0.0 or y_next[0] > 1.0 or y_next[1] < 0.0 or y_next[1] > 1.0:
                pts.append(_clip_exit_segment(y, y_next))
                break
            pts.append(y_next.copy())
            y = y_next
        return np.asarray(pts, dtype=float)

    b_pos = _trace_branch(+1.0)
    b_neg = _trace_branch(-1.0)
    full = np.vstack((b_pos[::-1], saddle[None, :], b_neg))
    # Orient consistently from smaller-R (top-left) end to larger-R (right) end
    if full[0, 0] > full[-1, 0]:
        full = full[::-1]
    return _resample_arclength(full, n_samples=n_samples)


def polygon_area(vertices: np.ndarray) -> float:
    """Signed polygon area magnitude via the shoelace formula."""
    x = vertices[:, 0]
    y = vertices[:, 1]
    return 0.5 * float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _classify_equilibrium(eigs: np.ndarray, is_e0: bool, p: Parameters) -> str:
    re = eigs.real
    if is_e0 and abs(p.e_mid - 1.0) <= 1e-12:
        eps_c, _ = critical_threshold_and_rsn(p.c, p.d)
        return "unstable" if p.eps < eps_c else "stable"
    if np.all(re < -1e-10):
        return "stable"
    return "unstable"


def compute_figure3_data(
    out_dir: Path,
    field_grid: int = 121,
    basin_grid: int = 81,
    force: bool = False,
) -> dict:
    """Compute and archive Figure 3 phase-plane data, verified equilibria, and separatrix."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cases = figure3_four_cases()
    records = []

    for case in cases:
        p = case.parameters
        npz_path = out_dir / f"figure3_{case.label}.npz"
        p_r_grid = np.linspace(0.0, 1.0, field_grid)
        p_x_grid = np.linspace(0.0, 1.0, field_grid)

        if npz_path.exists() and not force:
            with np.load(npz_path, allow_pickle=False) as loaded:
                separatrix = loaded["separatrix"]
                persist_area_exact = float(loaded["persist_area_exact"][0])
                persist_area_grid = float(loaded["persist_area_grid"][0])
        else:
            rr, xx = np.meshgrid(p_r_grid, p_x_grid)
            vf = rhs(0.0, np.stack((rr, xx), axis=-1), p)
            dr_field = vf[:, :, 0]
            dx_field = vf[:, :, 1]

            r_null_r, r_null_x = resource_nullcline(p, n_points=400)
            x_null_r = np.linspace(0.0, 1.0, 600)
            x_null_x = cooperation_nullcline(x_null_r, p.eps)

            eq_interior = interior_equilibria(p)
            for eq in eq_interior:
                resid = float(np.linalg.norm(rhs(0.0, eq, p)))
                if resid > 1e-11:
                    raise RuntimeError(f"Equilibrium residual too large ({resid}) for {case.label}")

            if case.label == "III_sub":
                if len(eq_interior) != 2:
                    raise RuntimeError(f"Expected 2 interior equilibria in III_sub, got {len(eq_interior)}")
                saddle = eq_interior[0]
                separatrix = trace_separatrix(p, saddle, dt=0.005, max_steps=80000, n_samples=600)
                poly_persist = np.vstack((separatrix, [[1.0, 1.0]]))
                persist_area_exact = polygon_area(poly_persist)

                # Independent grid verification of persistence basin fraction
                g_pts = np.linspace(0.5 / basin_grid, 1.0 - 0.5 / basin_grid, basin_grid)
                gr, gx = np.meshgrid(g_pts, g_pts)
                grid_ic = np.column_stack((gr.ravel(), gx.ravel()))
                _, tr_grid = integrate_log_resource_rk4(
                    p, grid_ic, t_end=300.0, dt=0.05, sample_dt=150.0
                )
                persist_area_grid = float(np.mean(tr_grid[-1, :, 0] > 0.05))
                if abs(persist_area_exact - persist_area_grid) > 0.015:
                    raise RuntimeError(
                        f"Separatrix area ({persist_area_exact:.4f}) disagrees with grid ({persist_area_grid:.4f})"
                    )
                np.savetxt(
                    out_dir / "figure3_III_sub_separatrix.csv",
                    separatrix,
                    delimiter=",",
                    header="R,x",
                    comments="",
                    fmt="%.10g",
                )
            elif case.label in ("I_low", "II_sub"):
                separatrix = np.empty((0, 2), dtype=float)
                persist_area_exact = 1.0
                persist_area_grid = 1.0
            else:
                separatrix = np.empty((0, 2), dtype=float)
                persist_area_exact = 0.0
                persist_area_grid = 0.0

            eq_arr = (
                np.vstack(eq_interior) if eq_interior else np.empty((0, 2), dtype=float)
            )
            np.savez_compressed(
                npz_path,
                r_grid=p_r_grid,
                x_grid=p_x_grid,
                dr=dr_field,
                dx=dx_field,
                r_null_r=r_null_r,
                r_null_x=r_null_x,
                x_null_r=x_null_r,
                x_null_x=x_null_x,
                interior_equilibria=eq_arr,
                separatrix=separatrix,
                persist_area_exact=np.array([persist_area_exact]),
                persist_area_grid=np.array([persist_area_grid]),
            )

        # Build verified equilibrium metadata
        e0 = np.array([0.0, 0.5], dtype=float)
        e0_eigs = np.linalg.eigvals(jacobian(e0, p))
        eq_meta = [
            {
                "name": "E_0",
                "R": 0.0,
                "x": 0.5,
                "stability": _classify_equilibrium(e0_eigs, True, p),
                "eigenvalues": [f"{z.real:.6f}{z.imag:+.6f}j" for z in e0_eigs],
                "residual": float(np.linalg.norm(rhs(0.0, e0, p))),
            }
        ]
        eq_interior = interior_equilibria(p)
        names = ["E_-*", "E_+*"] if len(eq_interior) == 2 else ["E*"]
        for name, eq in zip(names, eq_interior):
            eigs = np.linalg.eigvals(jacobian(eq, p))
            eq_meta.append(
                {
                    "name": name,
                    "R": round(float(eq[0]), 6),
                    "x": round(float(eq[1]), 6),
                    "stability": _classify_equilibrium(eigs, False, p),
                    "eigenvalues": [f"{z.real:.6f}{z.imag:+.6f}j" for z in eigs],
                    "residual": float(np.linalg.norm(rhs(0.0, eq, p))),
                }
            )

        eps_c, r_sn = critical_threshold_and_rsn(p.c, p.d)
        records.append(
            {
                "label": case.label,
                "regime": case.regime,
                "parameters": asdict(p),
                "eps_c": round(eps_c, 6),
                "r_sn": round(r_sn, 6),
                "persist_basin_exact": round(persist_area_exact, 6),
                "persist_basin_grid": round(persist_area_grid, 6),
                "equilibria": eq_meta,
            }
        )
        print(
            f"Figure 3 {case.label}: {len(eq_interior)} interior eq(s), "
            f"persist_basin={persist_area_exact * 100:.2f}% (grid={persist_area_grid * 100:.2f}%)",
            flush=True,
        )

    config = {
        "field_grid": field_grid,
        "basin_grid": basin_grid,
        "cases": records,
    }
    (out_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    return config


def load_figure3_data(source_dir: Path) -> tuple[dict[str, dict[str, np.ndarray]], dict]:
    config = json.loads((source_dir / "config.json").read_text(encoding="utf-8"))
    data: dict[str, dict[str, np.ndarray]] = {}
    for case in figure3_four_cases():
        path = source_dir / f"figure3_{case.label}.npz"
        with np.load(path, allow_pickle=False) as loaded:
            data[case.label] = {key: loaded[key] for key in loaded.files}
    return data, config


def _plot_equilibrium_marker(ax, r: float, x: float, stable: bool) -> None:
    if stable:
        ax.plot(
            r,
            x,
            marker="o",
            markersize=5.4,
            markerfacecolor="#111111",
            markeredgecolor="white",
            markeredgewidth=0.65,
            zorder=9,
            clip_on=False,
        )
    else:
        ax.plot(
            r,
            x,
            marker="o",
            markersize=5.4,
            markerfacecolor="white",
            markeredgecolor="#111111",
            markeredgewidth=1.15,
            zorder=9,
            clip_on=False,
        )


def _annotate_equilibria(ax, label: str, eq_interior: np.ndarray) -> None:
    # Subtle, collision-free equilibrium labels with seamless basin-matched halos
    bg_p = dict(facecolor=PERSIST_BASIN_FILL, edgecolor="none", alpha=0.86, pad=0.7)
    bg_c = dict(facecolor=COLLAPSE_BASIN_FILL, edgecolor="none", alpha=0.86, pad=0.7)

    if label == "I_low":
        ax.text(0.048, 0.518, r"$E_0$", fontsize=7.0, color="#111111", ha="left", va="center", bbox=bg_p, zorder=10)
        if len(eq_interior) == 1:
            r_e, x_e = eq_interior[0]
            ax.text(r_e + 0.048, x_e - 0.045, r"$E^*$", fontsize=7.2, color="#111111", ha="left", va="top", bbox=bg_p, zorder=10)
    elif label == "II_sub":
        ax.text(0.046, 0.445, r"$E_0$", fontsize=7.0, color="#111111", ha="left", va="top", bbox=bg_p, zorder=10)
        if len(eq_interior) == 1:
            r_e, x_e = eq_interior[0]
            ax.text(r_e - 0.035, x_e + 0.048, r"$E^*$", fontsize=7.2, color="#111111", ha="right", va="bottom", bbox=bg_p, zorder=10)
    elif label == "III_sub":
        ax.text(0.046, 0.445, r"$E_0$", fontsize=7.0, color="#111111", ha="left", va="top", bbox=bg_c, zorder=10)
        if len(eq_interior) == 2:
            r_m, x_m = eq_interior[0]
            r_p, x_p = eq_interior[1]
            ax.text(r_m + 0.068, x_m - 0.015, r"$E_-^*$", fontsize=7.1, color="#111111", ha="left", va="center", bbox=bg_p, zorder=10)
            ax.text(r_p, x_p + 0.052, r"$E_+^*$", fontsize=7.1, color="#111111", ha="center", va="bottom", bbox=bg_p, zorder=10)
            ax.text(0.71, 0.425, r"$W^s(E_-^*)$", fontsize=6.9, color=SEPARATRIX_COLOR, ha="center", va="top", bbox=bg_c, zorder=10)
    elif label == "III_sup":
        ax.text(0.046, 0.445, r"$E_0$", fontsize=7.0, color="#111111", ha="left", va="top", bbox=bg_c, zorder=10)
        ax.annotate(
            "ghost corridor",
            xy=(0.155, 0.760),
            xytext=(0.38, 0.825),
            fontsize=6.5,
            style="italic",
            color="#3D3D3D",
            ha="left",
            va="center",
            bbox=bg_c,
            arrowprops=dict(arrowstyle="->", color="#555555", lw=0.65, shrinkA=1.5, shrinkB=2.0),
            zorder=10,
        )


def build_figure3(data: dict[str, dict[str, np.ndarray]], config: dict) -> plt.Figure:
    """Build Figure 3 in minimalist 180 mm x 162 mm 2x2 publication style."""
    apply_publication_style(font_size=7.0)
    fig = plt.figure(figsize=(180.0 * MM_TO_INCH, 162.0 * MM_TO_INCH))
    grid = fig.add_gridspec(
        2,
        2,
        left=0.095,
        right=0.975,
        top=0.920,
        bottom=0.140,
        wspace=0.16,
        hspace=0.25,
    )

    cases = figure3_four_cases()
    case_meta = {rec["label"]: rec for rec in config["cases"]}
    ticks = (0.0, 0.25, 0.50, 0.75, 1.0)

    for index, case in enumerate(cases):
        row, col = divmod(index, 2)
        ax = fig.add_subplot(grid[row, col])
        item = data[case.label]
        meta = case_meta[case.label]

        # 1. Exact vector basin shading
        if case.label in ("I_low", "II_sub"):
            ax.set_facecolor(PERSIST_BASIN_FILL)
        elif case.label == "III_sup":
            ax.set_facecolor(COLLAPSE_BASIN_FILL)
        else:
            sep = item["separatrix"]
            ax.set_facecolor(COLLAPSE_BASIN_FILL)
            poly_persist = np.vstack((sep, [[1.0, 1.0]]))
            ax.fill(
                poly_persist[:, 0],
                poly_persist[:, 1],
                facecolor=PERSIST_BASIN_FILL,
                edgecolor="none",
                zorder=0,
            )

        # 2. Clean subtle gridlines
        ax.set_axisbelow(True)
        ax.grid(
            True,
            which="major",
            axis="both",
            color=GRID_COLOR,
            linewidth=GRID_LINE_WIDTH,
            alpha=GRID_ALPHA,
        )

        # 3. Phase-flow streamlines
        ax.streamplot(
            item["r_grid"],
            item["x_grid"],
            item["dr"],
            item["dx"],
            color=STREAM_COLOR,
            linewidth=0.52,
            density=1.00,
            arrowsize=0.60,
            arrowstyle="-|>",
            minlength=0.18,
            zorder=2,
        )

        # 4. Nullclines (dashed blue for dR/dt=0, dashed brick-red for dx/dt=0)
        ax.plot(
            item["r_null_r"],
            item["r_null_x"],
            color=RESOURCE_COLOR,
            lw=1.35,
            ls=(0, (4.5, 2.2)),
            zorder=4,
        )
        ax.plot(
            item["x_null_r"],
            item["x_null_x"],
            color=COOPERATION_COLOR,
            lw=1.35,
            ls=(0, (4.5, 2.2)),
            zorder=5,
        )

        # 5. Exact separatrix W^s(E_-^*) in bistable Regime III
        if case.label == "III_sub":
            sep = item["separatrix"]
            ax.plot(sep[:, 0], sep[:, 1], color=SEPARATRIX_COLOR, lw=1.60, ls="-", zorder=6)

        # 6. Verified equilibria
        for eq_info in meta["equilibria"]:
            _plot_equilibrium_marker(
                ax,
                float(eq_info["R"]),
                float(eq_info["x"]),
                stable=(eq_info["stability"] == "stable"),
            )
        _annotate_equilibria(ax, case.label, item["interior_equilibria"])

        # 7. Titles, panel labels, axes & closed spines
        t_top, t_sub = FIGURE3_PANEL_TITLES[case.label]
        ax.text(
            0.5,
            1.11,
            t_top,
            transform=ax.transAxes,
            ha="center",
            va="bottom",
            fontsize=7.3,
            fontweight="bold",
            color="#111111",
        )
        ax.text(
            0.5,
            1.028,
            t_sub,
            transform=ax.transAxes,
            ha="center",
            va="bottom",
            fontsize=6.9,
            color="#333333",
        )
        ax.text(
            -0.135,
            1.10,
            f"({chr(ord('a') + index)})",
            transform=ax.transAxes,
            fontsize=8.2,
            fontweight="bold",
            ha="left",
            va="bottom",
            color="#111111",
        )

        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color(CLOSED_SPINE_COLOR)
            spine.set_linewidth(CLOSED_SPINE_WIDTH)

        if col == 0:
            ax.set_ylabel(r"Cooperation $x$")
        else:
            ax.tick_params(labelleft=False)
        if row == 1:
            ax.set_xlabel(r"Resource $R$")
        else:
            ax.tick_params(labelbottom=False)

    # Symmetrical 2x4 bottom frameless legend (matplotlib fills column-by-column)
    handles = [
        Line2D([0], [0], color=RESOURCE_COLOR, lw=1.35, ls=(0, (4.5, 2.2)), label=r"$\dot{R}=0$ nullcline"),
        Patch(facecolor=PERSIST_BASIN_FILL, edgecolor=CLOSED_SPINE_COLOR, lw=0.45, label="Persistence basin"),
        Line2D([0], [0], color=COOPERATION_COLOR, lw=1.35, ls=(0, (4.5, 2.2)), label=r"$\dot{x}=0$ nullcline"),
        Patch(facecolor=COLLAPSE_BASIN_FILL, edgecolor=CLOSED_SPINE_COLOR, lw=0.45, label="Extinction basin"),
        Line2D([0], [0], color=SEPARATRIX_COLOR, lw=1.60, ls="-", label=r"Separatrix $W^s(E_-^*)$"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#111111", markeredgecolor="white",
               markeredgewidth=0.65, markersize=5.4, label="Stable equilibrium"),
        Line2D([0], [0], color=STREAM_COLOR, lw=0.85, ls="-", label="Phase flow"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="white", markeredgecolor="#111111",
               markeredgewidth=1.15, markersize=5.4, label="Unstable / saddle"),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.535, 0.012),
        ncol=4,
        handlelength=2.1,
        columnspacing=1.5,
        labelspacing=0.45,
        fontsize=6.8,
    )
    return fig


def plot_figure3(source_dir: Path, figures_dir: Path) -> list[Path]:
    data, config = load_figure3_data(source_dir)
    fig = build_figure3(data, config)
    outputs = export_figure(fig, figures_dir / "Figure3")
    (figures_dir / "Figure3_caption.txt").write_text(FIGURE3_CAPTION + "\n", encoding="utf-8")
    plt.close(fig)
    return outputs
