"""Figure 1: Macroscopic ODE vs. finite-population ABM across Regimes I–III.

Calculation and plotting are strictly decoupled following cpr-updown conventions:
  - compute_figure1_data(): runs ODE + ABM ensemble and writes NPZ, CSV, config.json
  - build_figure1() / plot_figure1(): loads cached Source Data only and exports 4 formats
"""
from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from .abm import ABM_METHOD, simulate_abm_ensemble
from .cases import FigureCase, figure1_six_cases
from .model import critical_threshold_and_rsn
from .numerics import ode_trajectory
from .style import (
    CLOSED_SPINE_COLOR,
    CLOSED_SPINE_WIDTH,
    COOPERATION_COLOR,
    COOPERATION_MEAN,
    GRID_ALPHA,
    GRID_COLOR,
    GRID_LINE_WIDTH,
    MM_TO_INCH,
    NEUTRAL,
    RESOURCE_COLOR,
    RESOURCE_MEAN,
    apply_publication_style,
    export_figure,
)


INITIAL_STATE = (0.5, 0.5)
DISPLAY_Y_LIMITS = (-0.04, 1.04)
DISPLAY_Y_TICKS = (0.0, 0.25, 0.50, 0.75, 1.0)
ROOT_SEED_DEFAULT = 261201

FIGURE1_CAPTION = (
    "Fig. 1. Macroscopic ODE trajectories versus finite-population agent-based "
    "simulations across all three extraction regimes from the shared initial state "
    "R(0) = x(0) = 0.5 (T = 0.5, N = 300, 50 independent realizations, 0 <= t <= 150). "
    "Columns follow a clean single-parameter progression across regimes: "
    "Regime I (ê_C = 0.1, ê_D = 1.5; e_mid = 0.80 < 1), "
    "Regime II (ê_C = 0.5, ê_D = 1.5; e_mid = 1, eps_c = 0.20), and "
    "Regime III (ê_C = 0.5, ê_D = 2.0; e_mid = 1.25 > 1, eps_c ~= 0.066). "
    "(a) Low exploration in Regime I yields damped eco-evolutionary oscillations converging to high stock. "
    "(b) Subcritical exploration in Regime II (eps = 0.05) converges smoothly to the exact closed-form coexistence state. "
    "(c) At the same exploration rate (eps = 0.05 < eps_c) in Regime III, the deterministic ODE rebounds "
    "to E_+*, whereas demographic noise splits finite-population realizations into surviving and collapsing branches. "
    "(d) High exploration in Regime I (eps = 0.70) quenches oscillations without collapsing the resource. "
    "(e) Supercritical exploration in Regime II (eps = 0.25) causes slow continuous algebraic erosion. "
    "(f) Supercritical exploration in Regime III (eps = 0.075 > eps_c) triggers complete saddle-node collapse to E_0 = (0, 0.5)."
)


def compute_figure1_data(
    out_dir: Path,
    n: int = 500,
    repeats: int = 50,
    t_end: float = 100.0,
    sample_dt: float = 0.1,
    root_seed: int = ROOT_SEED_DEFAULT,
    initial_state: tuple[float, float] = INITIAL_STATE,
    force: bool = False,
) -> dict:
    """Compute and archive Figure 1 ODE and ABM ensemble source data."""
    out_dir.mkdir(parents=True, exist_ok=True)
    y0 = np.asarray(initial_state, dtype=float)
    cases = figure1_six_cases()
    case_records = []

    for index, case in enumerate(cases):
        seed = root_seed + 1009 * index
        npz_path = out_dir / f"figure1_{case.label}.npz"
        csv_path = out_dir / f"figure1_{case.label}.csv"

        if npz_path.exists() and csv_path.exists() and not force:
            with np.load(npz_path, allow_pickle=False) as loaded:
                run_seeds = loaded["run_seeds"].tolist()
                time = loaded["time"]
                ode = loaded["ode"]
                abm_mean = loaded["abm_mean"]
        else:
            result = simulate_abm_ensemble(
                case.parameters,
                y0,
                n=n,
                repeats=repeats,
                t_end=t_end,
                sample_dt=sample_dt,
                seed=seed,
            )
            time = result["time"]
            ode = ode_trajectory(case.parameters, time, y0)
            abm_mean = result["mean"]
            run_seeds = result["run_seeds"].tolist()

            np.savez_compressed(
                npz_path,
                time=time,
                ode=ode,
                abm_runs=result["runs"],
                abm_mean=abm_mean,
                q_low=result["q_low"],
                q_high=result["q_high"],
                run_seeds=result["run_seeds"],
            )
            np.savetxt(
                csv_path,
                np.column_stack((time, ode, abm_mean)),
                delimiter=",",
                header="time,ode_R,ode_x,abm_mean_R,abm_mean_x",
                comments="",
            )
            print(
                f"Figure 1 {case.label}: {repeats} runs, N={n}, t={t_end}, "
                f"ODE_end=({ode[-1, 0]:.4f}, {ode[-1, 1]:.4f}), "
                f"ABM_mean_end=({abm_mean[-1, 0]:.4f}, {abm_mean[-1, 1]:.4f})",
                flush=True,
            )

        eps_c, r_sn = critical_threshold_and_rsn(case.parameters.c, case.parameters.d)
        case_records.append(
            {
                "label": case.label,
                "regime": case.regime,
                "short_title": case.short_title,
                "parameters": asdict(case.parameters),
                "e_mid": case.parameters.e_mid,
                "eps_c": round(eps_c, 6),
                "r_sn": round(r_sn, 6),
                "seed": seed,
                "run_seeds": run_seeds,
                "ode_final": [round(float(ode[-1, 0]), 6), round(float(ode[-1, 1]), 6)],
                "abm_mean_final": [round(float(abm_mean[-1, 0]), 6), round(float(abm_mean[-1, 1]), 6)],
                "rmse_R": round(float(np.sqrt(np.mean((abm_mean[:, 0] - ode[:, 0]) ** 2))), 6),
                "rmse_x": round(float(np.sqrt(np.mean((abm_mean[:, 1] - ode[:, 1]) ** 2))), 6),
            }
        )

    config = {
        "method": ABM_METHOD,
        "population": n,
        "repeats": repeats,
        "time_end": t_end,
        "sample_dt": sample_dt,
        "resource_step": 1.0 / n,
        "root_seed": root_seed,
        "initial_state": list(initial_state),
        "cases": case_records,
    }
    (out_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    return config


def load_figure1_data(source_dir: Path) -> dict[str, dict[str, np.ndarray]]:
    data: dict[str, dict[str, np.ndarray]] = {}
    for case in figure1_six_cases():
        path = source_dir / f"figure1_{case.label}.npz"
        with np.load(path, allow_pickle=False) as loaded:
            data[case.label] = {key: loaded[key] for key in loaded.files}
    return data


def _panel_subtitle(case: FigureCase) -> str:
    p = case.parameters
    eps_c, _ = critical_threshold_and_rsn(p.c, p.d)
    eps_str = f"{p.eps:.3f}" if abs(p.eps * 100 - round(p.eps * 100)) > 1e-6 else f"{p.eps:.2f}"
    if case.regime == "I":
        return rf"$\varepsilon = {eps_str}$"
    rel = "<" if p.eps < eps_c else ">"
    return rf"$\varepsilon = {eps_str}\,{rel}\,\varepsilon_c$"


def _draw_subpanel(ax, time: np.ndarray, ode_col: np.ndarray, runs_col: np.ndarray, mean_col: np.ndarray,
                   col_solid: str, col_mean: str) -> None:
    for run in runs_col:
        ax.plot(time, run, color=col_mean, lw=0.40, alpha=0.13, zorder=1)
    ax.plot(time, ode_col, color=col_solid, lw=1.45, ls="-", zorder=4)
    ax.plot(time, mean_col, color=col_mean, lw=1.10, ls=(0, (3.8, 2.0)), zorder=5)


def build_figure1(data: dict[str, dict[str, np.ndarray]]) -> plt.Figure:
    """Build Figure 1 in exact cpr-updown 180 mm x 134 mm minimalist 2x3 double-box style."""
    apply_publication_style(font_size=7.0)
    fig = plt.figure(figsize=(180.0 * MM_TO_INCH, 134.0 * MM_TO_INCH))
    outer = fig.add_gridspec(
        2,
        3,
        left=0.075,
        right=0.985,
        top=0.865,
        bottom=0.145,
        wspace=0.22,
        hspace=0.31,
    )

    cases = figure1_six_cases()
    for index, case in enumerate(cases):
        row, col = divmod(index, 3)
        inner = outer[row, col].subgridspec(2, 1, hspace=0.09)
        ax_r = fig.add_subplot(inner[0, 0])
        ax_x = fig.add_subplot(inner[1, 0], sharex=ax_r)

        item = data[case.label]
        time = item["time"]
        time_end = float(time[-1])

        _draw_subpanel(
            ax_r, time, item["ode"][:, 0], item["abm_runs"][:, :, 0], item["abm_mean"][:, 0],
            RESOURCE_COLOR, RESOURCE_MEAN,
        )
        _draw_subpanel(
            ax_x, time, item["ode"][:, 1], item["abm_runs"][:, :, 1], item["abm_mean"][:, 1],
            COOPERATION_COLOR, COOPERATION_MEAN,
        )

        # Clean single-line parameter title & bold (a)-(f) panel label
        ax_r.set_title(_panel_subtitle(case), fontsize=7.2, pad=3.5)
        ax_r.text(
            -0.16,
            1.06,
            f"({chr(ord('a') + index)})",
            transform=ax_r.transAxes,
            fontsize=8.0,
            fontweight="bold",
            ha="left",
            va="bottom",
            color="#111111",
        )

        for axis in (ax_r, ax_x):
            axis.set_xlim(0.0, time_end)
            axis.set_ylim(*DISPLAY_Y_LIMITS)
            axis.set_xticks(np.linspace(0.0, time_end, 4))
            axis.set_yticks(DISPLAY_Y_TICKS)
            axis.margins(x=0)
            axis.set_axisbelow(True)
            axis.grid(
                True,
                which="major",
                axis="both",
                color=GRID_COLOR,
                linewidth=GRID_LINE_WIDTH,
                alpha=GRID_ALPHA,
            )
            for spine in axis.spines.values():
                spine.set_visible(True)
                spine.set_color(CLOSED_SPINE_COLOR)
                spine.set_linewidth(CLOSED_SPINE_WIDTH)
            if col > 0:
                axis.tick_params(labelleft=False)

        ax_r.tick_params(labelbottom=False)
        ax_x.set_xlabel(r"Time $t$")
        if col == 0:
            ax_r.set_ylabel(r"Resource $R(t)$")
            ax_x.set_ylabel(r"Cooperation $x(t)$")

    # Deduplicated column regime headers aligned cleanly above the 3 columns
    col_centers = [
        0.5 * (outer[0, c_idx].get_position(fig).x0 + outer[0, c_idx].get_position(fig).x1)
        for c_idx in range(3)
    ]
    headers = [
        (r"Regime I ($\bar{e}_{\mathrm{mid}} < 1$)", r"$\hat{e}_C=0.1,\; \hat{e}_D=1.5$"),
        (r"Regime II ($\bar{e}_{\mathrm{mid}} = 1$)", r"$\hat{e}_C=0.5,\; \hat{e}_D=1.5;\; \varepsilon_c=0.20$"),
        (r"Regime III ($\bar{e}_{\mathrm{mid}} > 1$)", r"$\hat{e}_C=0.5,\; \hat{e}_D=2.0;\; \varepsilon_c\approx 0.066$"),
    ]
    for cx, (h1, h2) in zip(col_centers, headers):
        fig.text(cx, 0.962, h1, ha="center", va="center", fontsize=7.6, fontweight="bold", color="#111111")
        fig.text(cx, 0.930, h2, ha="center", va="center", fontsize=7.0, color="#333333")

    # Symmetric 2x3 bottom legend matching cpr-updown Figure1.png
    handles = [
        Line2D([0], [0], color=RESOURCE_COLOR, lw=1.45, ls="-", label="Resource ODE"),
        Line2D([0], [0], color=COOPERATION_COLOR, lw=1.45, ls="-", label="Cooperation ODE"),
        Line2D([0], [0], color=RESOURCE_MEAN, lw=1.10, ls=(0, (3.8, 2.0)), label="Resource ABM mean"),
        Line2D([0], [0], color=COOPERATION_MEAN, lw=1.10, ls=(0, (3.8, 2.0)), label="Cooperation ABM mean"),
        Line2D([0], [0], color=RESOURCE_MEAN, lw=0.45, alpha=0.35, label="Resource ABM runs"),
        Line2D([0], [0], color=COOPERATION_MEAN, lw=0.45, alpha=0.35, label="Cooperation ABM runs"),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.53, 0.012),
        ncol=3,
        handlelength=2.1,
        columnspacing=1.8,
        labelspacing=0.38,
        fontsize=6.8,
    )
    return fig


def plot_figure1(source_dir: Path, figures_dir: Path) -> list[Path]:
    data = load_figure1_data(source_dir)
    fig = build_figure1(data)
    outputs = export_figure(fig, figures_dir / "Figure1")
    (figures_dir / "Figure1_caption.txt").write_text(FIGURE1_CAPTION + "\n", encoding="utf-8")
    plt.close(fig)
    return outputs
