"""Figure 2: Initial-condition dependence of ODE trajectories across the 6 Figure 1 cases.

Strictly separates calculation from plotting following cpr-updown conventions:
  - compute_figure2_data(): integrates 50 shared Uniform(0,1) initial states with
    underflow-safe log-resource RK4 and saves CSV/NPZ/JSON source data
  - build_figure2() / plot_figure2(): reads cached NPZ only and exports 4 formats
"""
from __future__ import annotations

import csv
from dataclasses import asdict
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from .cases import FigureCase, figure1_six_cases
from .initial_conditions import generate_shared_initial_conditions
from .model import critical_threshold_and_rsn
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


DISPLAY_Y_LIMITS = (-0.04, 1.04)
DISPLAY_Y_TICKS = (0.0, 0.25, 0.50, 0.75, 1.0)
ROOT_SEED_DEFAULT = 261242

FIGURE2_CAPTION = (
    "Fig. 2. Initial conditions separate global convergence from bistable collapse "
    "under identical parameters. Each panel displays 50 deterministic ODE trajectories "
    "for the corresponding parameter setting in Fig. 1 (T = 0.5, 0 <= t <= 150). "
    "All 50 initial states (R(0), x(0)) were sampled independently and uniformly from (0, 1)^2 "
    "and shared identically across all six panels. "
    "Upper and lower plots show resource stock R(t) (blue) and cooperator fraction x(t) (red). "
    "In Regime I (a, d) and subcritical Regime II (b), all 50 trajectories converge cleanly to "
    "the unique sustainable equilibrium E*. In subcritical Regime III (c), trajectories split "
    "sharply between the sustainable equilibrium E_+* (24/50) and extinction E_0 = (0, 0.5) (26/50), "
    "matching the theoretical basin area (~48%). "
    "Above the critical threshold in Regimes II (e) and III (f), all trajectories decay toward "
    "E_0 = (0, 0.5), slowly in (e) and rapidly after saddle-node collapse in (f)."
)


def compute_figure2_data(
    out_dir: Path,
    n_initial: int = 50,
    t_end: float = 150.0,
    dt: float = 0.02,
    sample_dt: float = 0.2,
    root_seed: int = ROOT_SEED_DEFAULT,
    near_zero_threshold: float = 1e-4,
    persist_threshold: float = 0.05,
    force: bool = False,
) -> dict:
    """Compute and archive Figure 2 shared-IC ODE trajectories and endpoint tables."""
    out_dir.mkdir(parents=True, exist_ok=True)
    initial = generate_shared_initial_conditions(n_initial=n_initial, seed=root_seed, lower=0.0, upper=1.0)
    np.savetxt(
        out_dir / "initial_conditions.csv",
        initial,
        delimiter=",",
        header="R0,x0",
        comments="",
        fmt="%.17g",
    )

    cases = figure1_six_cases()
    summary_rows = []
    for case in cases:
        npz_path = out_dir / f"figure2_{case.label}.npz"
        ep_path = out_dir / f"figure2_{case.label}_endpoints.csv"
        if npz_path.exists() and ep_path.exists() and not force:
            with np.load(npz_path, allow_pickle=False) as loaded:
                trajectories = loaded["trajectories"]
        else:
            time, trajectories = integrate_log_resource_rk4(
                case.parameters,
                initial,
                t_end=t_end,
                dt=dt,
                sample_dt=sample_dt,
            )
            np.savez_compressed(
                npz_path,
                time=time,
                initial=initial,
                trajectories=trajectories,
            )
            endpoints = trajectories[-1]
            np.savetxt(
                ep_path,
                np.column_stack((np.arange(n_initial), initial, endpoints)),
                delimiter=",",
                header="initial_id,R0,x0,R_final,x_final",
                comments="",
            )

        endpoints = trajectories[-1]
        r_final = endpoints[:, 0]
        n_near_zero = int(np.sum(r_final < near_zero_threshold))
        n_persist = int(np.sum(r_final > persist_threshold))
        n_transient = n_initial - n_near_zero - n_persist
        summary_rows.append(
            {
                "case": case.label,
                "regime": case.regime,
                "c": case.parameters.c,
                "d": case.parameters.d,
                "eps": case.parameters.eps,
                "n_initial": n_initial,
                "n_persist_gt_0p05": n_persist,
                "n_near_zero_lt_1e-4": n_near_zero,
                "n_intermediate": n_transient,
            }
        )
        print(
            f"Figure 2 {case.label}: {n_initial} shared ICs, t={t_end}, "
            f"persist(>0.05)={n_persist}, near_zero(<1e-4)={n_near_zero}, mid={n_transient}",
            flush=True,
        )

    with (out_dir / "finite_time_summary.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)

    config = {
        "n_initial": n_initial,
        "time_end": t_end,
        "integration_dt": dt,
        "sample_dt": sample_dt,
        "integrator": "log_resource_rk4",
        "root_seed": root_seed,
        "distribution": "independent Uniform(0, 1)",
        "near_zero_threshold": near_zero_threshold,
        "persist_threshold": persist_threshold,
        "cases": [
            {"label": c.label, "regime": c.regime, "parameters": asdict(c.parameters)}
            for c in cases
        ],
        "counts": summary_rows,
    }
    (out_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    return config


def load_figure2_data(source_dir: Path) -> dict[str, dict[str, np.ndarray]]:
    data: dict[str, dict[str, np.ndarray]] = {}
    for case in figure1_six_cases():
        path = source_dir / f"figure2_{case.label}.npz"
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


def build_figure2(data: dict[str, dict[str, np.ndarray]]) -> plt.Figure:
    """Build Figure 2 in exact minimalist 180 mm x 130 mm style matching Figure 1."""
    apply_publication_style(font_size=7.0)
    fig = plt.figure(figsize=(180.0 * MM_TO_INCH, 130.0 * MM_TO_INCH))
    outer = fig.add_gridspec(
        2,
        3,
        left=0.075,
        right=0.985,
        top=0.865,
        bottom=0.125,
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
        traj = item["trajectories"]  # shape: (n_time, n_initial, 2)
        time_end = float(time[-1])

        for ic_idx in range(traj.shape[1]):
            ax_r.plot(time, traj[:, ic_idx, 0], color=RESOURCE_COLOR, lw=0.45, alpha=0.28, zorder=2)
            ax_x.plot(time, traj[:, ic_idx, 1], color=COOPERATION_COLOR, lw=0.45, alpha=0.28, zorder=2)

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

    handles = [
        Line2D([0], [0], color=RESOURCE_COLOR, lw=1.35, label="Resource ODE trajectories"),
        Line2D([0], [0], color=COOPERATION_COLOR, lw=1.35, label="Cooperation ODE trajectories"),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.53, 0.015),
        ncol=2,
        handlelength=2.1,
        columnspacing=2.2,
        fontsize=6.9,
    )
    return fig


def plot_figure2(source_dir: Path, figures_dir: Path) -> list[Path]:
    data = load_figure2_data(source_dir)
    fig = build_figure2(data)
    outputs = export_figure(fig, figures_dir / "Figure2")
    (figures_dir / "Figure2_caption.txt").write_text(FIGURE2_CAPTION + "\n", encoding="utf-8")
    plt.close(fig)
    return outputs
