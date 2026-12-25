"""Publication figure suite (Main Figs. 1--3 and Supplemental Material Figs. S1--S7).

Loads cached datasets from ./data/ and exports vector PDF and 350-DPI PNG figures into ./figures/.
"""
from __future__ import annotations

import json
from pathlib import Path
import shutil

import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, TwoSlopeNorm
from matplotlib.lines import Line2D
import numpy as np

from .cases import figure1_six_cases
from .figure1 import build_figure1, load_figure1_data
from .figure2 import build_figure2, load_figure2_data
from .figure3 import COLLAPSE_BASIN_FILL, PERSIST_BASIN_FILL, SEPARATRIX_COLOR, STREAM_COLOR
from .figure4 import COLLAPSE_HATCH_BG, GAIN_CMAP, REGIME_I_TINT, RISK_CMAP, _smooth_optimal_ridge
from .prl_experiments import airy_universal_mfpt, saddle_node_normal_form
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
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"
OUT_FIG_DIR = REPO_ROOT / "figures"
SM_DIR = REPO_ROOT / "figures"


def _style_box(ax) -> None:
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_color(CLOSED_SPINE_COLOR)
        sp.set_linewidth(CLOSED_SPINE_WIDTH)


def _panel_tag(ax, letter: str, x_off: float = -0.17, y_off: float = 1.045) -> None:
    ax.text(
        x_off,
        y_off,
        f"({letter})",
        transform=ax.transAxes,
        fontsize=8.0,
        fontweight="bold",
        ha="left",
        va="bottom",
        color="#111111",
    )


def _save_prl(fig: plt.Figure, stem: Path) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.02)
    fig.savefig(stem.with_suffix(".png"), dpi=350, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def _bootstrap_eps_eff_ci(eps_g: np.ndarray, p_coll: np.ndarray, n_runs: int = 400, n_boot: int = 2000) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(2026)
    lo = np.empty(p_coll.shape[0], dtype=float)
    hi = np.empty(p_coll.shape[0], dtype=float)
    for iN in range(p_coll.shape[0]):
        boots = []
        for _ in range(n_boot):
            pb = rng.binomial(n_runs, p_coll[iN]) / float(n_runs)
            for k in range(len(pb) - 1):
                if pb[k] <= 0.5 <= pb[k + 1] and pb[k + 1] > pb[k]:
                    boots.append(eps_g[k] + (0.5 - pb[k]) * (eps_g[k + 1] - eps_g[k]) / (pb[k + 1] - pb[k]))
                    break
        lo[iN] = float(np.percentile(boots, 2.5))
        hi[iN] = float(np.percentile(boots, 97.5))
    return lo, hi


# =========================================================================
# PRL FIGURE 1 (178 mm x 62 mm): Phase map + Bifurcations + Phase portrait
# =========================================================================
def build_prl_fig1() -> None:
    apply_publication_style(font_size=6.8)
    pa = dict(np.load(DATA_DIR / "figure4/figure4_panel_a_regime_map.npz", allow_pickle=False))
    pb = dict(np.load(DATA_DIR / "figure4/figure4_panel_b_bifurcations.npz", allow_pickle=False))
    p3 = dict(np.load(DATA_DIR / "figure3/figure3_III_sub.npz", allow_pickle=False))
    p3_cfg = json.loads((DATA_DIR / "figure3/config.json").read_text(encoding="utf-8"))
    meta_iii = [c for c in p3_cfg["cases"] if c["label"] == "III_sub"][0]

    fig = plt.figure(figsize=(178.0 * MM_TO_INCH, 62.0 * MM_TO_INCH))
    ax_a = fig.add_axes([0.055, 0.165, 0.245, 0.720])
    cax_a = fig.add_axes([0.308, 0.165, 0.011, 0.720])
    ax_b = fig.add_axes([0.395, 0.165, 0.265, 0.720])
    ax_c = fig.add_axes([0.735, 0.165, 0.250, 0.720])

    # (a) Global critical threshold map eps_c(e_C, e_D)
    c_vals, d_vals, eps_c = pa["c_vals"], pa["d_vals"], pa["eps_c"]
    cc, dd = np.meshgrid(c_vals, d_vals)
    eps_c_masked = np.where(0.5 * (cc + dd) > 1.0 + 1e-9, eps_c, np.nan)
    ax_a.set_facecolor(REGIME_I_TINT)
    im_a = ax_a.pcolormesh(
        c_vals, d_vals, eps_c_masked, cmap=RISK_CMAP, norm=Normalize(0.0, 0.33),
        shading="auto", rasterized=True, zorder=1,
    )
    cs_a = ax_a.contour(
        c_vals, d_vals, eps_c_masked, levels=[0.02, 0.05, 0.10, 0.15, 0.20],
        colors=["#FCEEEA", "#FCEEEA", "#2D363F", "#FFFFFF", "#FFFFFF"], linewidths=0.60, zorder=3,
    )
    ax_a.clabel(
        cs_a, fmt="%.2f", inline=True, inline_spacing=1.8, fontsize=5.6,
        manual=[(0.79, 1.85), (0.64, 1.92), (0.45, 1.85), (0.29, 1.86), (0.14, 1.98)],
    )
    c_line = np.linspace(0.02, 0.98, 200)
    ax_a.plot(c_line, 2.0 - c_line, color="#141414", lw=1.35, zorder=5)
    ax_a.text(0.28, 1.18, "Regime I\n" + r"($\varepsilon_c=1$)", fontsize=5.8, color="#1E5B70", ha="center", va="center", zorder=6)
    ax_a.text(0.81, 2.30, "Regime III\n" + r"($\bar{e}_{\mathrm{mid}}>1$)", fontsize=5.8, color="#FFFFFF", fontweight="bold", ha="center", va="center", zorder=6)
    pts = [
        (0.1, 1.5, "I", (0.0, 0.11), PERSIST_COLOR, "o"),
        (0.5, 1.5, "II", (-0.07, -0.11), WARNING_COLOR, "o"),
        (0.5, 2.0, "III", (-0.08, 0.09), RESOURCE_COLOR, "o"),
        (0.5, 1.6, "III'", (0.085, 0.05), COOPERATION_COLOR, "D"),
    ]
    for cx, dy, lbl, (ox, oy), col, mk in pts:
        ax_a.plot(cx, dy, marker=mk, ms=4.2, mfc=col, mec="white", mew=0.6, zorder=8)
        ax_a.text(cx + ox, dy + oy, lbl, fontsize=6.0, fontweight="bold", color="#141414", ha="center", va="center", zorder=9)
    ax_a.set_xlim(0.02, 0.98)
    ax_a.set_ylim(1.02, 2.50)
    ax_a.set_xticks([0.0, 0.25, 0.50, 0.75, 1.0])
    ax_a.set_yticks([1.0, 1.5, 2.0, 2.5])
    ax_a.set_xlabel(r"Cooperator extraction $\hat{e}_C$")
    ax_a.set_ylabel(r"Defector extraction $\hat{e}_D$")
    ax_a.set_title(r"Tipping threshold $\varepsilon_c(\hat{e}_C,\hat{e}_D)$", fontsize=7.0, fontweight="bold", pad=4.5)
    _style_box(ax_a)
    _panel_tag(ax_a, "a", x_off=-0.19)

    cb_a = fig.colorbar(im_a, cax=cax_a)
    cb_a.set_ticks([0.0, 0.1, 0.2, 0.3])
    cb_a.ax.tick_params(labelsize=5.6, length=2.0, pad=1.8)
    cb_a.ax.set_title(r"$\varepsilon_c$", fontsize=6.4, pad=4.0)
    cb_a.outline.set_linewidth(0.55)
    cb_a.outline.set_edgecolor(CLOSED_SPINE_COLOR)

    # (b) Unified 1D bifurcations R*(eps)
    ax_b.set_axisbelow(True)
    ax_b.grid(True, color=GRID_COLOR, lw=GRID_LINE_WIDTH, alpha=GRID_ALPHA)

    ax_b.plot(pb["eps_i"], pb["r_i"], color=PERSIST_COLOR, lw=1.45, label=r"I ($0.1, 1.5$)")
    ax_b.plot(pb["eps_ii"], pb["r_ii"], color=WARNING_COLOR, lw=1.45, label=r"II ($0.5, 1.5$)")
    ax_b.plot(pb["eps_iiip"], pb["r_iiip_hi"], color=COOPERATION_COLOR, lw=1.45, label=r"III' ($0.5, 1.6$)")
    ax_b.plot(pb["eps_iiip"], pb["r_iiip_lo"], color=COOPERATION_COLOR, lw=0.95, ls="--", alpha=0.85)
    ax_b.plot(pb["eps_iii"], pb["r_iii_hi"], color=RESOURCE_COLOR, lw=1.50, label=r"III ($0.5, 2.0$)")
    ax_b.plot(pb["eps_iii"], pb["r_iii_lo"], color=RESOURCE_COLOR, lw=0.95, ls="--", alpha=0.85)

    ec_ii = float(pb["ec_ii"][0])
    f3, f3p = pb["fold_iii"], pb["fold_iiip"]
    ax_b.plot(ec_ii, 0.0, "o", ms=4.3, mfc=WARNING_COLOR, mec="white", mew=0.55, zorder=8, clip_on=False)
    ax_b.plot(f3[0], f3[1], "o", ms=4.3, mfc=RESOURCE_COLOR, mec="white", mew=0.55, zorder=8)
    ax_b.plot(f3p[0], f3p[1], "D", ms=4.0, mfc=COOPERATION_COLOR, mec="white", mew=0.55, zorder=8)
    for pt, col in ((f3, RESOURCE_COLOR), (f3p, COOPERATION_COLOR)):
        ax_b.annotate("", xy=(pt[0], 0.012), xytext=(pt[0], pt[1] - 0.018),
                      arrowprops=dict(arrowstyle="-|>", color=col, lw=0.80, ls=":", mutation_scale=7.0), zorder=6)
    ax_b.set_xlim(0.0, 0.28)
    ax_b.set_ylim(0.0, 0.54)
    ax_b.set_xticks([0.0, 0.07, 0.14, 0.21, 0.28])
    ax_b.set_yticks([0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
    ax_b.set_xlabel(r"Exploration rate $\varepsilon$")
    ax_b.set_ylabel(r"Equilibrium resource $R^*$")
    ax_b.set_title(r"Equilibrium bifurcations $R^*(\varepsilon)$", fontsize=7.0, fontweight="bold", pad=4.5)
    ax_b.legend(loc="upper right", bbox_to_anchor=(0.985, 0.98), fontsize=5.4, handlelength=1.45, labelspacing=0.25, frameon=True, facecolor="white", framealpha=0.88, edgecolor="none")
    _style_box(ax_b)
    _panel_tag(ax_b, "b", x_off=-0.17)

    # (c) Bistable phase portrait (Regime III, eps = 0.05 < eps_c)
    sep = p3["separatrix"]
    ax_c.set_facecolor(COLLAPSE_BASIN_FILL)
    poly_p = np.vstack((sep, [[1.0, 1.0]]))
    ax_c.fill(poly_p[:, 0], poly_p[:, 1], facecolor=PERSIST_BASIN_FILL, edgecolor="none", zorder=0)
    ax_c.set_axisbelow(True)
    ax_c.grid(True, color=GRID_COLOR, lw=GRID_LINE_WIDTH, alpha=GRID_ALPHA)
    ax_c.streamplot(
        p3["r_grid"], p3["x_grid"], p3["dr"], p3["dx"],
        color=STREAM_COLOR, linewidth=0.45, density=0.85, arrowsize=0.52, arrowstyle="-|>", minlength=0.18, zorder=2,
    )
    ax_c.plot(p3["r_null_r"], p3["r_null_x"], color=RESOURCE_COLOR, lw=1.25, ls=(0, (4.0, 2.0)), zorder=4)
    ax_c.plot(p3["x_null_r"], p3["x_null_x"], color=COOPERATION_COLOR, lw=1.25, ls=(0, (4.0, 2.0)), zorder=5)
    ax_c.plot(sep[:, 0], sep[:, 1], color=SEPARATRIX_COLOR, lw=1.45, ls="-", zorder=6)
    for eq in meta_iii["equilibria"]:
        st = eq["stability"] == "stable"
        ax_c.plot(
            float(eq["R"]), float(eq["x"]), "o", ms=4.6,
            mfc="#111111" if st else "white", mec="white" if st else "#111111",
            mew=0.6 if st else 1.05, zorder=9, clip_on=False,
        )
    bg_p = dict(facecolor=PERSIST_BASIN_FILL, edgecolor="none", alpha=0.86, pad=0.4)
    bg_c = dict(facecolor=COLLAPSE_BASIN_FILL, edgecolor="none", alpha=0.86, pad=0.4)
    eq_in = p3["interior_equilibria"]
    ax_c.text(0.055, 0.445, r"$E_0$", fontsize=6.3, ha="left", va="top", bbox=bg_c, zorder=10)
    ax_c.text(eq_in[0, 0] + 0.065, eq_in[0, 1] - 0.015, r"$E_-^*$", fontsize=6.4, ha="left", va="center", bbox=bg_p, zorder=10)
    ax_c.text(eq_in[1, 0], eq_in[1, 1] + 0.052, r"$E_+^*$", fontsize=6.4, ha="center", va="bottom", bbox=bg_p, zorder=10)
    ax_c.text(0.74, 0.415, r"$W^s(E_-^*)$", fontsize=6.1, color=SEPARATRIX_COLOR, ha="center", va="top", bbox=bg_c, zorder=10)
    ax_c.text(0.75, 0.87, "Persistence\n" + r"($\mathcal{A}_\infty=47.8\%$)", fontsize=5.5, color="#1F4E5F", ha="center", va="center", bbox=bg_p, zorder=10)
    ax_c.text(0.32, 0.16, "Extinction basin", fontsize=5.5, color="#555049", ha="center", va="center", bbox=bg_c, zorder=10)

    ax_c.set_xlim(0.0, 1.0)
    ax_c.set_ylim(0.0, 1.0)
    ax_c.set_xticks([0.0, 0.25, 0.50, 0.75, 1.0])
    ax_c.set_yticks([0.0, 0.25, 0.50, 0.75, 1.0])
    ax_c.set_xlabel(r"Resource $R$")
    ax_c.set_ylabel(r"Cooperation $x$")
    ax_c.set_title(r"Bistable Regime III ($\varepsilon=0.05$)", fontsize=7.0, fontweight="bold", pad=4.5)
    _style_box(ax_c)
    _panel_tag(ax_c, "c", x_off=-0.18)

    _save_prl(fig, OUT_FIG_DIR / "prl_fig1")


# =========================================================================
# PRL FIGURE 2 (178 mm x 64 mm): Double-Boundary Timescale Resonance Theorem
# [T_-(p), T_+(p)], Nonlinear/Biased-IC Robustness, and Observable Separation
# =========================================================================
def build_prl_fig2() -> None:
    apply_publication_style(font_size=6.8)
    rs = dict(np.load(DATA_DIR / "prl/prl_restructure.npz", allow_pickle=False))
    pp = dict(np.load(DATA_DIR / "figure4/figure4_panel_pareto.npz", allow_pickle=False))
    fn = dict(np.load(DATA_DIR / "prl/prl_finiteN_survival.npz", allow_pickle=False))
    up = dict(np.load(DATA_DIR / "prl/prl_upgrades.npz", allow_pickle=False))
    ec = 0.119572
    eps_max = 0.135

    fig = plt.figure(figsize=(178.0 * MM_TO_INCH, 64.0 * MM_TO_INCH))
    ax_a = fig.add_axes([0.058, 0.165, 0.262, 0.720])
    ax_b = fig.add_axes([0.394, 0.165, 0.268, 0.720])
    ax_c = fig.add_axes([0.736, 0.165, 0.252, 0.720])

    # (a) Double-boundary resonance curves Delta A_inf(T) for p = 0.42, 0.50, 0.58 + exact singular limits!
    T_prof = rs["db_T_prof"]
    dA_prof = rs["db_dA_prof"] * 100.0
    asym_slow = rs["db_asym_slow"] * 100.0
    asym_fast = rs["db_asym_fast"] * 100.0

    ax_a.set_axisbelow(True)
    ax_a.grid(True, color=GRID_COLOR, lw=GRID_LINE_WIDTH, alpha=GRID_ALPHA)
    ax_a.axhspan(0.0, 14.5, facecolor="#E6F3F2", alpha=0.55, zorder=0)
    ax_a.axhline(0.0, color="#1A1A1A", lw=0.95, ls="-", zorder=2)

    p_specs = [
        (0, r"$p=0.42$", "#C75A44", "-."),
        (1, r"$p=0.50$", "#144A5B", "-"),
        (2, r"$p=0.58$", "#2B6CB0", "--"),
    ]
    for idx, lbl, col, ls in p_specs:
        ax_a.semilogx(T_prof, dA_prof[idx], color=col, lw=1.40, ls=ls, label=lbl, zorder=5)
        ax_a.plot([0.0014, 0.0036], [asym_slow[idx], asym_slow[idx]], color=col, lw=1.30, ls=":", zorder=6)
        ax_a.plot([13.0, 34.0], [asym_fast[idx], asym_fast[idx]], color=col, lw=1.30, ls=":", zorder=6)

    ax_a.annotate(
        r"$-\Delta R_-$" + "\n" + r"($T\!\to\!0^+$)",
        xy=(0.0024, -2.25), xytext=(0.0020, -4.65),
        fontsize=4.7, color="#333333", ha="left", va="top",
        arrowprops=dict(arrowstyle="->", color="#555555", lw=0.60, shrinkA=1.0, shrinkB=1.5),
        zorder=7,
    )
    ax_a.annotate(
        r"$-\Delta x_-$" + "\n" + r"($T\!\to\!\infty$)",
        xy=(22.0, -1.85), xytext=(28.0, -4.65),
        fontsize=4.7, color="#333333", ha="right", va="top",
        arrowprops=dict(arrowstyle="->", color="#555555", lw=0.60, shrinkA=1.0, shrinkB=1.5),
        zorder=7,
    )
    ax_a.text(2.4, 11.2, "Resonance gain\n" + r"($\Delta\mathcal{A}_\infty>0$)", fontsize=4.9, fontweight="bold", color="#144A5B", ha="center", va="center")
    ax_a.set_xlim(0.0015, 32.0)
    ax_a.set_ylim(-8.5, 13.8)
    ax_a.set_xticks([0.01, 0.1, 1.0, 10.0])
    ax_a.set_xticklabels(["0.01", "0.1", "1", "10"])
    ax_a.set_yticks([-8, -4, 0, 4, 8, 12])
    ax_a.minorticks_off()
    ax_a.set_xlabel("Eco\u2013social timescale ratio $T$")
    ax_a.set_ylabel(r"Basin gain $\Delta\mathcal{A}_\infty$ (pp)")
    ax_a.set_title(r"Double-boundary resonance ($\varepsilon=0.025$)", fontsize=6.9, fontweight="bold", pad=4.5)
    ax_a.legend(loc="lower center", bbox_to_anchor=(0.48, 0.015), fontsize=5.1, ncol=3, handlelength=1.25, columnspacing=0.75, frameon=True, facecolor="white", framealpha=0.92, edgecolor="none")
    _style_box(ax_a)
    _panel_tag(ax_a, "a", x_off=-0.20)

    # (b) Exact double-boundary phase diagram [T_-(p), T_+(p)] + analytical R_-/C_0 + clean upper-left inset!
    p_bnd = rs["db_p_bnd"]
    T_lo = rs["db_T_lo"]
    T_hi = rs["db_T_hi"]
    T_lo_asym = rs["db_T_lo_asym"]

    ax_b.set_axisbelow(True)
    ax_b.grid(True, color=GRID_COLOR, lw=GRID_LINE_WIDTH, alpha=GRID_ALPHA)
    ax_b.fill_between(p_bnd, 0.003, T_lo, facecolor="#F5DFD8", alpha=0.80, zorder=1)
    ax_b.fill_between(p_bnd, T_lo, T_hi, facecolor="#C8E4E1", alpha=0.85, zorder=1)
    ax_b.fill_between(p_bnd, T_hi, 15.0, facecolor="#F5DFD8", alpha=0.80, zorder=1)

    ax_b.semilogy(p_bnd, T_hi, "o-", color="#144A5B", lw=1.45, ms=2.4, mfc="white", mew=0.65, label=r"Upper $T_+(p)$", zorder=5)
    ax_b.semilogy(p_bnd, T_lo, "s-", color="#2C7589", lw=1.45, ms=2.4, mfc="white", mew=0.65, label=r"Lower $T_-(p)$", zorder=5)
    ax_b.semilogy(p_bnd, T_lo_asym, "--", color="#B87414", lw=1.35, label=r"Asymptotic $R_-/C_0$", zorder=6)

    ax_b.text(0.542, 4.90, r"Fast erosion" + "\n" + r"($T>T_+$)", fontsize=4.8, fontweight="bold", color="#7A2A22", ha="center", va="center", zorder=7)
    ax_b.text(0.542, 0.165, r"Gain" + "\n" + r"($T_-<T<T_+$)", fontsize=5.1, fontweight="bold", color="#124756", ha="center", va="center", zorder=7)
    ax_b.text(0.525, 0.0068, r"Ultra-slow erosion ($T<T_-$)", fontsize=4.55, fontweight="bold", color="#7A2A22", ha="center", va="center", zorder=7)

    ax_b.set_xlim(0.398, 0.588)
    ax_b.set_ylim(0.0038, 12.0)
    ax_b.set_xticks([0.40, 0.45, 0.50, 0.55])
    ax_b.set_yticks([0.01, 0.1, 1.0, 10.0])
    ax_b.set_yticklabels(["0.01", "0.1", "1", "10"])
    ax_b.minorticks_off()
    ax_b.set_xlabel(r"Cooperative exploration bias $p$")
    ax_b.set_ylabel(r"Boundary timescale ratio $T_\pm(p)$")
    ax_b.set_title(r"Resonance window $[T_-(p),T_+(p)]$", fontsize=6.9, fontweight="bold", pad=4.5)
    ax_b.legend(loc="lower left", bbox_to_anchor=(0.015, 0.015), fontsize=4.45, handlelength=1.25, labelspacing=0.13, frameon=True, facecolor="white", framealpha=0.92, edgecolor="none")
    _style_box(ax_b)
    _panel_tag(ax_b, "b", x_off=-0.19)

    # Inset in (b): tucked cleanly in upper-left empty whitespace (T > 0.65, p < 0.50) — ZERO curve overlap!
    ins_b = ax_b.inset_axes([0.135, 0.615, 0.430, 0.345])
    ins_b.set_facecolor("white")
    ins_b.grid(True, color=GRID_COLOR, lw=0.35, alpha=0.65)
    ins_b.axhline(0.0, color="#222222", lw=0.65)
    Tr = rs["db_T_rob"]
    ins_b.semilogx(Tr, rs["db_iiip_unif"] * 100.0, "-", color="#144A5B", lw=1.05, label="Unif")
    ins_b.semilogx(Tr, rs["db_iiip_tanh"] * 100.0, "--", color="#2F8A8C", lw=1.00, label=r"$\tanh$")
    ins_b.semilogx(Tr, rs["db_iiip_lowR"] * 100.0, ":", color="#C75A44", lw=1.10, label=r"Low-$R$")
    ins_b.semilogx(Tr, rs["db_iiip_lowX"] * 100.0, "-.", color="#2B6CB0", lw=1.05, label=r"Low-$x$")
    ins_b.set_xlim(0.008, 12.0)
    ins_b.set_ylim(-14.0, 33.0)
    ins_b.set_xticks([0.05, 1.0])
    ins_b.set_xticklabels(["0.05", "1"])
    ins_b.set_yticks([0, 25])
    ins_b.tick_params(labelsize=4.2, length=1.3, pad=0.7)
    ins_b.minorticks_off()
    ins_b.set_xlabel(r"$T$ (III')", fontsize=4.35, labelpad=0.1)
    ins_b.set_ylabel(r"$\Delta\mathcal{A}$ (pp)", fontsize=4.35, labelpad=0.1)
    ins_b.legend(loc="upper right", fontsize=3.75, handlelength=1.0, labelspacing=0.08, frameon=False)
    _style_box(ins_b)

    # (c) Observable separation & basin--stock trade-off in Regime III'
    eps_p = pp["iiip_eps"]
    r_star = pp["iiip_r_star"]
    eps_fn = fn["eps_vals"]
    surv = fn["surv"]
    surv_det = up["surv_det_200"]

    ax_c.set_axisbelow(True)
    ax_c.grid(True, color=GRID_COLOR, lw=GRID_LINE_WIDTH, alpha=GRID_ALPHA)
    ax_c.axvspan(ec, eps_max, facecolor=COLLAPSE_HATCH_BG, edgecolor="#B9B5AD", hatch="////", lw=0.0, zorder=1)
    ax_c.axvline(ec, color="#141414", lw=1.10, ls="--", zorder=5)

    ax_c.plot(eps_p, pp["iiip_basin_T0p2"], color="#144A5B", lw=1.40, label=r"$\mathcal{A}_\infty$ ($T=0.2$)", zorder=4)
    ax_c.plot([ec, ec], [0.0, float(pp["iiip_basin_T0p2"][-1])], color="#144A5B", lw=0.75, ls=":", alpha=0.8)
    ax_c.plot(eps_fn, surv_det[0], color="#144A5B", lw=1.05, ls="-.", alpha=0.92, label=r"$\mathcal{S}_\infty(200)$ ($T=0.2$)", zorder=5)
    ax_c.plot(eps_fn, surv[0, 0], color="#144A5B", lw=0.95, ls="-", marker="o", ms=2.2, mfc="white", mew=0.65,
              markevery=2, label=r"$\mathcal{S}_{100}(200)$ ($T=0.2$)", zorder=6)

    ax_c.plot(eps_p, pp["iiip_basin_T0p5"], color="#3C888D", lw=1.35, label=r"$\mathcal{A}_\infty$ ($T=0.5$)", zorder=4)
    ax_c.plot([ec, ec], [0.0, float(pp["iiip_basin_T0p5"][-1])], color="#3C888D", lw=0.75, ls=":", alpha=0.8)
    ax_c.plot(eps_fn, surv_det[1], color="#3C888D", lw=1.00, ls="-.", alpha=0.92, label=r"$\mathcal{S}_\infty(200)$ ($T=0.5$)", zorder=5)
    ax_c.plot(eps_fn, surv[1, 0], color="#3C888D", lw=0.90, ls="-", marker="s", ms=2.1, mfc="white", mew=0.65,
              markevery=2, label=r"$\mathcal{S}_{100}(200)$ ($T=0.5$)", zorder=6)

    ax_c.plot(eps_p, r_star, color=COOPERATION_COLOR, lw=1.40, ls="--", label=r"Stock $R^*(\varepsilon)$", zorder=4)
    ax_c.plot([ec, ec], [0.0, float(r_star[-1])], color=COOPERATION_COLOR, lw=0.75, ls=":", alpha=0.85)
    ax_c.plot([ec, eps_max], [0.0, 0.0], color="#141414", lw=1.15, zorder=5, clip_on=False)

    ax_c.set_xlim(0.0, eps_max)
    ax_c.set_ylim(0.0, 1.04)
    ax_c.set_xticks([0.00, 0.04, 0.08, 0.12])
    ax_c.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_c.set_xlabel(r"Exploration rate $\varepsilon$")
    ax_c.set_ylabel(r"Basin $\mathcal{A}_\infty$, Survival $\mathcal{S}$ / Stock $R^*$")
    ax_c.set_title("Basin\u2013stock trade-off: III'", fontsize=6.9, fontweight="bold", pad=4.5)
    ax_c.legend(loc="center left", bbox_to_anchor=(0.012, 0.555), fontsize=4.35, handlelength=1.40, labelspacing=0.13, frameon=True, facecolor="white", framealpha=0.92, edgecolor="none")
    _style_box(ax_c)
    _panel_tag(ax_c, "c", x_off=-0.20)

    _save_prl(fig, OUT_FIG_DIR / "prl_fig2")


# =========================================================================
# PRL FIGURE 3 (178 mm x 64 mm): Unified Global-Basin x Local-Fold Survival Law,
# Zero-Parameter Airy Collapse, and Median-Airy Finite-Horizon Thresholds
# =========================================================================
def build_prl_fig3() -> None:
    apply_publication_style(font_size=6.8)
    d1 = dict(np.load(DATA_DIR / "prl/prl_airy_collapse.npz", allow_pickle=False))
    d2 = dict(np.load(DATA_DIR / "prl/prl_effective_threshold.npz", allow_pickle=False))
    up = dict(np.load(DATA_DIR / "prl/prl_upgrades.npz", allow_pickle=False))
    rs = dict(np.load(DATA_DIR / "prl/prl_restructure.npz", allow_pickle=False))
    summary = json.loads((DATA_DIR / "prl/prl_summary.json").read_text(encoding="utf-8"))
    nf_iii = summary["dataset1_airy"]["normal_form_III"]
    nf_iiip = summary["dataset1_airy"]["normal_form_IIIp"]

    fig = plt.figure(figsize=(178.0 * MM_TO_INCH, 64.0 * MM_TO_INCH))
    ax_a = fig.add_axes([0.058, 0.162, 0.258, 0.718])
    ax_b = fig.add_axes([0.390, 0.162, 0.278, 0.718])
    ax_c = fig.add_axes([0.740, 0.162, 0.248, 0.718])

    n_colors = {
        100: "#C75A44",
        200: "#D98A4E",
        400: "#5AA09C",
        800: "#2C7589",
        1600: "#1D4E73",
        3200: "#122A45",
    }
    n_markers = {100: "o", 200: "s", 400: "^", 800: "v", 1600: "D", 3200: "P"}
    ec = nf_iii["eps_c"]

    # (a) UNIFIED GLOBAL-BASIN x LOCAL-FOLD SURVIVAL LAW: Pr_mu(tau > t) ~ B_mu * S_fold(t/lam_t(N), 0)
    t_fold = rs["sf_t_tilde"]
    s_fold = rs["sf_S_fold"]
    t_res = rs["sf_t_res_grid"]
    m_res = t_res <= 13.5

    ax_a.set_axisbelow(True)
    ax_a.grid(True, color=GRID_COLOR, lw=GRID_LINE_WIDTH, alpha=GRID_ALPHA)
    ax_a.axhline(0.5, color="#666666", lw=0.80, ls=":", zorder=2)

    surv_specs = [
        ("IIIp_T0p5_fixed", -1, r"III' fixed ($B_\mu=1.00$)", "#122A45", "o"),
        ("IIIp_T0p2_unif",  -1, r"III' unif $T\!=\!0.2$ ($0.85$)", "#2C7589", "s"),
        ("IIIp_T0p5_unif",  -1, r"III' unif $T\!=\!0.5$ ($0.58$)", "#5AA09C", "^"),
        ("IIIp_T1p2_unif",  -1, r"III' unif $T\!=\!1.2$ ($0.44$)", "#D98A4E", "v"),
        ("III_T0p5_unif",   -1, r"III unif $T\!=\!0.5$ ($0.29$)", "#C75A44", "D"),
    ]
    for key, iN, lbl, col, mk in surv_specs:
        B_mu = float(rs[f"sc_{key}_Bmu"][0])
        emp_s = rs[f"sc_{key}_surv"][iN, 1, m_res]  # cutoff R_th = 0.01
        # Zero-parameter analytical survival curve B_mu * S_fold(t_tilde, 0)
        ax_a.plot(t_fold, B_mu * s_fold, color="#1A1A1A", lw=0.90, ls="--", alpha=0.85, zorder=3)
        ax_a.plot(
            t_res[m_res], emp_s, color=col, lw=1.25, marker=mk, ms=2.3,
            mfc="white", mew=0.60, markevery=8, label=lbl, zorder=5,
        )

    ax_a.text(9.8, 0.535, r"$B_\mu=\frac{1}{2}$ median" + "\ntransition", fontsize=4.65, color="#444444", ha="center", va="bottom",
              bbox=dict(facecolor="white", edgecolor="none", alpha=0.82, pad=0.35), zorder=6)
    ax_a.set_xlim(0.0, 13.5)
    ax_a.set_ylim(0.0, 1.04)
    ax_a.set_xticks([0, 3, 6, 9, 12])
    ax_a.set_yticks([0.0, 0.25, 0.50, 0.75, 1.0])
    ax_a.set_xlabel(r"Rescaled time $t / \lambda_t(N)$ ($\varepsilon = \varepsilon_c$)")
    ax_a.set_ylabel(r"Survival $\Pr_\mu(\tau > t)$")
    ax_a.set_title(r"Unified survival $B_\mu S_{\mathrm{fold}}(t/\lambda_t,0)$", fontsize=6.9, fontweight="bold", pad=4.5)
    handles_a, labels_a = ax_a.get_legend_handles_labels()
    handles_a.append(Line2D([0], [0], color="#1A1A1A", lw=0.90, ls="--", label=r"Theory $B_\mu S_{\mathrm{fold}}$"))
    ax_a.legend(handles=handles_a, loc="upper right", bbox_to_anchor=(0.99, 0.99), fontsize=4.25, handlelength=1.25, labelspacing=0.14, frameon=True, facecolor="white", framealpha=0.92, edgecolor="none")
    _style_box(ax_a)
    _panel_tag(ax_a, "a", x_off=-0.20)

    # (b) ZERO-PARAMETER UNIVERSAL AIRY COLLAPSE
    ax_b.set_axisbelow(True)
    ax_b.grid(True, color=GRID_COLOR, lw=GRID_LINE_WIDTH, alpha=GRID_ALPHA)
    ax_b.axvline(0.0, color="#666666", lw=0.75, ls="--", zorder=2)

    z_th = np.linspace(-1.72, 5.2, 400)
    ax_b.plot(z_th, airy_universal_mfpt(z_th), color="#111111", lw=1.65, ls="-", label=r"Airy $\mathcal{F}(z)$", zorder=8)
    z_kram_line = np.linspace(-1.72, -0.75, 120)
    kram_asym = (np.pi / np.sqrt(np.abs(z_kram_line))) * np.exp((8.0 / 3.0) * (np.abs(z_kram_line) ** 1.5))
    ax_b.plot(z_kram_line, kram_asym, color=COOPERATION_COLOR, lw=1.05, ls="-.", label=r"Kramers limit", zorder=4)
    z_pos = np.linspace(0.65, 5.2, 120)
    ax_b.plot(z_pos, np.pi / np.sqrt(z_pos), color="#666666", lw=0.95, ls=":", label=r"Ghost $\pi/\sqrt{z}$", zorder=3)

    z_grid = d1["z_grid"]
    for iN, N in enumerate(d1["Ns_collapse"]):
        N_int = int(N)
        lam_t = nf_iii["lam_t_unit"] * (N_int ** (1.0 / 3.0))
        y_res = d1["tau_mean_iii"][iN] / lam_t
        ax_b.plot(
            z_grid, y_res, linestyle="none", marker=n_markers[N_int], ms=2.8,
            mfc=n_colors[N_int], mec="white", mew=0.35, alpha=0.92, zorder=6,
        )

    for iN, N in enumerate(up["kram_Ns"]):
        N_int = int(N)
        if N_int < 400:
            continue
        lam_t = nf_iii["lam_t_unit"] * (N_int ** (1.0 / 3.0))
        m_valid = np.isfinite(up["kram_tau_mean"][iN])
        ax_b.plot(
            up["kram_z"][m_valid], up["kram_tau_mean"][iN, m_valid] / lam_t,
            linestyle="none", marker=n_markers[N_int], ms=2.9,
            mfc=n_colors[N_int], mec="white", mew=0.35, alpha=0.95, zorder=7,
        )

    z_iiip = d1["z_iiip"]
    for iN, N in enumerate(d1["Ns_iiip"]):
        N_int = int(N)
        lam_t = nf_iiip["lam_t_unit"] * (N_int ** (1.0 / 3.0))
        y_res = d1["tau_mean_iiip"][iN] / lam_t
        lbl = r"III' ($N=400, 1600$)" if iN == 0 else None
        ax_b.plot(
            z_iiip, y_res, linestyle="none", marker="*", ms=4.5,
            mfc="#F3C969", mec="#1A1A1A", mew=0.45, label=lbl, zorder=9,
        )

    ax_b.set_yscale("log")
    ax_b.set_xlim(-1.78, 5.25)
    ax_b.set_ylim(1.1, 1300.0)
    ax_b.set_xticks([-1.5, 0.0, 1.5, 3.0, 4.5])
    ax_b.set_yticks([2, 10, 50, 200, 1000])
    ax_b.set_yticklabels(["2", "10", "50", "200", r"$10^3$"])
    ax_b.minorticks_off()
    ax_b.set_xlabel(r"Rescaled control $z = \alpha_\varepsilon a^{-1/3} D_{\mathrm{eff}}^{-2/3} N^{2/3}(\varepsilon-\varepsilon_c)$")
    ax_b.set_ylabel(r"Rescaled time $\langle \tau \rangle / \lambda_t(N)$")
    ax_b.set_title("Zero-parameter Airy data collapse", fontsize=6.9, fontweight="bold", pad=4.5)
    ax_b.legend(loc="lower left", bbox_to_anchor=(0.01, 0.01), fontsize=4.25, handlelength=1.25, labelspacing=0.16, frameon=True, facecolor="white", framealpha=0.92, edgecolor="none")
    _style_box(ax_b)
    _panel_tag(ax_b, "b", x_off=-0.18)

    # Inset in (b): critical N^(1/3) scaling from N = 50 to N = 6400
    ins_b = ax_b.inset_axes([0.48, 0.50, 0.48, 0.44])
    Ns_crit = d1["Ns_crit"]
    tau_crit = d1["tau_crit_mean"]
    ins_b.set_facecolor("white")
    ins_b.grid(True, color=GRID_COLOR, lw=0.35, alpha=0.7)
    n_line = np.geomspace(45, 7200, 100)
    ins_b.plot(n_line, nf_iii["crit_prefactor"] * (n_line ** (1.0 / 3.0)), color="#111111", lw=1.15, ls="--", zorder=3)
    ins_b.errorbar(Ns_crit, tau_crit, yerr=d1["tau_crit_se"], fmt="o", ms=2.6, mfc=RESOURCE_COLOR, mec="white", mew=0.35, ecolor=RESOURCE_COLOR, elinewidth=0.7, zorder=5)
    ins_b.set_xscale("log")
    ins_b.set_yscale("log")
    ins_b.set_xlim(42, 8000)
    ins_b.set_ylim(100, 900)
    ins_b.set_xticks([100, 1000])
    ins_b.set_yticks([200, 500])
    ins_b.set_yticklabels(["200", "500"])
    ins_b.tick_params(labelsize=4.7, length=1.6, pad=1.0)
    ins_b.minorticks_off()
    ins_b.set_xlabel(r"$N$", fontsize=5.0, labelpad=0.6)
    ins_b.set_ylabel(r"$\langle\tau(\varepsilon_c)\rangle$", fontsize=5.0, labelpad=0.6)
    ins_b.text(0.06, 0.79, r"$\propto N^{1/3}$", transform=ins_b.transAxes, fontsize=5.2, fontweight="bold", color="#111111")
    _style_box(ins_b)

    # (c) Fixed-horizon collapse probability P_coll(eps, N; t_hor=300) + median-Airy inset showing 1.71x separation!
    eps_g = d2["eps_grid"]
    Ns_2 = d2["Ns"]
    p_coll = d2["p_coll"]
    ci_lo, ci_hi = _bootstrap_eps_eff_ci(eps_g, p_coll, n_runs=400, n_boot=2000)

    ax_c.set_axisbelow(True)
    ax_c.grid(True, color=GRID_COLOR, lw=GRID_LINE_WIDTH, alpha=GRID_ALPHA)
    ax_c.axvline(ec, color="#222222", lw=0.95, ls="--", zorder=2)
    ax_c.axhline(0.5, color="#888888", lw=0.65, ls=":", zorder=2)

    show_Ns = [100, 200, 400, 800, 1600, 3200]
    for N_int in show_Ns:
        iN = int(np.where(Ns_2 == N_int)[0][0])
        ax_c.plot(eps_g, p_coll[iN], color=n_colors[N_int], lw=1.25, label=rf"$N={N_int}$", zorder=4)

    ax_c.annotate("Premature\ntipping", xy=(0.049, 0.42), xytext=(0.041, 0.12),
                  fontsize=4.8, color="#9B3A33", ha="center", va="center",
                  arrowprops=dict(arrowstyle="->", color="#9B3A33", lw=0.68), zorder=7)
    ax_c.set_xlim(0.034, 0.078)
    ax_c.set_ylim(-0.02, 1.03)
    ax_c.set_xticks([0.04, 0.05, 0.06, 0.07])
    ax_c.set_yticks([0.0, 0.25, 0.50, 0.75, 1.0])
    ax_c.set_xlabel(r"Exploration rate $\varepsilon$")
    ax_c.set_ylabel(r"Collapse prob. $P_{\mathrm{coll}}$ ($t_{\mathrm{hor}}=300$)")
    ax_c.set_title("Noisy tipping versus ghost trapping", fontsize=6.9, fontweight="bold", pad=4.5)
    ax_c.legend(loc="lower right", bbox_to_anchor=(0.99, 0.01), fontsize=4.2, handlelength=1.1, labelspacing=0.12, frameon=True, facecolor="white", framealpha=0.90, edgecolor="none")
    _style_box(ax_c)
    _panel_tag(ax_c, "c", x_off=-0.21)

    ins_c = ax_c.inset_axes([0.145, 0.595, 0.440, 0.375])
    ins_c.set_facecolor("white")
    ins_c.grid(True, color=GRID_COLOR, lw=0.35, alpha=0.7)
    ins_c.axhline(ec, color="#444444", lw=0.75, ls="--", zorder=2)
    eps_det_300 = float(up["eps_det_exact_h"][2])
    ins_c.axhline(eps_det_300, color="#888888", lw=0.65, ls=":", zorder=2)
    ins_c.plot(up["N_curve"], up["eps_eff_theory"], color="#111111", lw=1.15, ls="-", zorder=3)
    # Also mark mean-based crossover N*_mean = 634 vs median N*_{1/2} = 1086 (1.71x)!
    ins_c.plot(633.5, ec, "x", ms=3.5, color=COOPERATION_COLOR, mew=0.9, zorder=6)
    ins_c.plot(1085.5, ec, "^", ms=3.0, mfc="#111111", mec="white", mew=0.3, zorder=6)
    yerr_c = np.vstack((np.maximum(0.0, d2["eps_eff"] - ci_lo), np.maximum(0.0, ci_hi - d2["eps_eff"])))
    ins_c.errorbar(
        Ns_2, d2["eps_eff"], yerr=yerr_c, fmt="o", ms=2.2,
        mfc=RESOURCE_COLOR, mec="white", mew=0.35, ecolor=RESOURCE_COLOR, elinewidth=0.65, capsize=1.2, zorder=5,
    )
    ins_c.text(560, 0.0525, r"$1.71\times$", fontsize=4.4, fontweight="bold", color=COOPERATION_COLOR, ha="center")
    ins_c.set_xscale("log")
    ins_c.set_xlim(80, 4200)
    ins_c.set_ylim(0.047, 0.071)
    ins_c.set_xticks([100, 1000])
    ins_c.set_yticks([0.050, 0.066])
    ins_c.set_yticklabels(["0.05", r"$\varepsilon_c$"])
    ins_c.tick_params(labelsize=4.4, length=1.4, pad=0.8)
    ins_c.minorticks_off()
    ins_c.set_xlabel(r"$N$", fontsize=4.7, labelpad=0.3)
    ins_c.set_ylabel(r"$\varepsilon_c^{\mathrm{eff}}$", fontsize=4.7, labelpad=0.3)
    _style_box(ins_c)

    _save_prl(fig, OUT_FIG_DIR / "prl_fig3")


# =========================================================================
# SM FIGURE S3 (180 mm x 134 mm): Structured-Network ABM vs ODE (6 cases)
# =========================================================================
def build_sm_fig3() -> None:
    apply_publication_style(font_size=7.0)
    un = dict(np.load(DATA_DIR / "prl/prl_universality.npz", allow_pickle=False))
    cases = figure1_six_cases()

    fig = plt.figure(figsize=(180.0 * MM_TO_INCH, 134.0 * MM_TO_INCH))
    outer = fig.add_gridspec(2, 3, left=0.075, right=0.985, top=0.865, bottom=0.145, wspace=0.22, hspace=0.31)

    for idx, case in enumerate(cases):
        row, col = divmod(idx, 3)
        inner = outer[row, col].subgridspec(2, 1, hspace=0.09)
        ax_r = fig.add_subplot(inner[0, 0])
        ax_x = fig.add_subplot(inner[1, 0], sharex=ax_r)

        t = un[f"traj_{case.label}_time"]
        ode = un[f"traj_{case.label}_ode"]
        er_m = un[f"traj_{case.label}_er_mean"]
        lt_m = un[f"traj_{case.label}_lat_mean"]

        ax_r.plot(t, ode[:, 0], color="#111111", lw=1.25, ls="-", zorder=4)
        ax_r.plot(t, er_m[:, 0], color=RESOURCE_COLOR, lw=1.20, ls="--", zorder=5)
        ax_r.plot(t, lt_m[:, 0], color="#4E9A96", lw=1.20, ls="-.", zorder=6)

        ax_x.plot(t, ode[:, 1], color="#111111", lw=1.25, ls="-", zorder=4)
        ax_x.plot(t, er_m[:, 1], color=COOPERATION_COLOR, lw=1.20, ls="--", zorder=5)
        ax_x.plot(t, lt_m[:, 1], color="#D47A4A", lw=1.20, ls="-.", zorder=6)

        p = case.parameters
        eps_s = f"{p.eps:.3f}" if abs(p.eps * 100 - round(p.eps * 100)) > 1e-6 else f"{p.eps:.2f}"
        ax_r.set_title(rf"$\varepsilon={eps_s}$", fontsize=7.0, pad=3.2)
        ax_r.text(-0.16, 1.06, f"({chr(ord('a') + idx)})", transform=ax_r.transAxes, fontsize=8.0, fontweight="bold", ha="left", va="bottom")

        for axis in (ax_r, ax_x):
            axis.set_xlim(0.0, 150.0)
            axis.set_ylim(-0.04, 1.04)
            axis.set_xticks([0, 50, 100, 150])
            axis.set_yticks([0.0, 0.25, 0.50, 0.75, 1.0])
            axis.set_axisbelow(True)
            axis.grid(True, color=GRID_COLOR, lw=GRID_LINE_WIDTH, alpha=GRID_ALPHA)
            _style_box(axis)
            if col > 0:
                axis.tick_params(labelleft=False)
        ax_r.tick_params(labelbottom=False)
        ax_x.set_xlabel(r"Time $t$")
        if col == 0:
            ax_r.set_ylabel(r"Resource $R(t)$")
            ax_x.set_ylabel(r"Cooperation $x(t)$")

    col_centers = [0.5 * (outer[0, c].get_position(fig).x0 + outer[0, c].get_position(fig).x1) for c in range(3)]
    headers = [
        (r"Regime I ($\bar{e}_{\mathrm{mid}} < 1$)", r"$\hat{e}_C=0.1,\; \hat{e}_D=1.5$"),
        (r"Regime II ($\bar{e}_{\mathrm{mid}} = 1$)", r"$\hat{e}_C=0.5,\; \hat{e}_D=1.5;\; \varepsilon_c=0.20$"),
        (r"Regime III ($\bar{e}_{\mathrm{mid}} > 1$)", r"$\hat{e}_C=0.5,\; \hat{e}_D=2.0;\; \varepsilon_c\approx 0.066$"),
    ]
    for cx, (h1, h2) in zip(col_centers, headers):
        fig.text(cx, 0.962, h1, ha="center", va="center", fontsize=7.6, fontweight="bold")
        fig.text(cx, 0.930, h2, ha="center", va="center", fontsize=7.0, color="#333333")

    handles = [
        Line2D([0], [0], color="#111111", lw=1.25, ls="-", label="Mean-field ODE"),
        Line2D([0], [0], color=RESOURCE_COLOR, lw=1.20, ls="--", label=r"ER network $R(t)$ ($N=400, \langle k\rangle\approx 5.7$)"),
        Line2D([0], [0], color="#4E9A96", lw=1.20, ls="-.", label=r"2D lattice $R(t)$ ($20\times 20, k=4$)"),
        Line2D([0], [0], color=COOPERATION_COLOR, lw=1.20, ls="--", label=r"ER network $x(t)$"),
        Line2D([0], [0], color="#D47A4A", lw=1.20, ls="-.", label=r"2D lattice $x(t)$"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.53, 0.012), ncol=3, fontsize=6.5, handlelength=2.0, columnspacing=1.4)
    _save_prl(fig, SM_DIR / "sm_fig3")


# =========================================================================
# SM FIGURE S4 (180 mm x 138 mm): 2D Gain Heatmap in Regime III',
# Nonlinear w(R), Two-Stage Recovery Drift, & Ghost Law
# =========================================================================
def build_sm_fig4() -> None:
    apply_publication_style(font_size=7.0)
    pe = dict(np.load(DATA_DIR / "figure4/figure4_panel_e_basin_IIIp.npz", allow_pickle=False))
    un = dict(np.load(DATA_DIR / "prl/prl_universality.npz", allow_pickle=False))
    up = dict(np.load(DATA_DIR / "prl/prl_upgrades.npz", allow_pickle=False))
    pc = dict(np.load(DATA_DIR / "figure4/figure4_panel_c_scaling.npz", allow_pickle=False))

    fig = plt.figure(figsize=(180.0 * MM_TO_INCH, 138.0 * MM_TO_INCH))
    grid = fig.add_gridspec(2, 2, left=0.085, right=0.975, top=0.930, bottom=0.085, wspace=0.28, hspace=0.32)
    ax_a = fig.add_subplot(grid[0, 0])
    ax_b = fig.add_subplot(grid[0, 1])
    sub_c = grid[1, 0].subgridspec(2, 1, hspace=0.14)
    ax_c1 = fig.add_subplot(sub_c[0, 0])
    ax_c2 = fig.add_subplot(sub_c[1, 0], sharex=ax_c1)
    ax_d = fig.add_subplot(grid[1, 1])

    # (a) Signed resilience gain Delta A_inf(eps, T) in Regime III' (with colorbar!)
    t_vals, eps_vals, basin = pe["t_vals"], pe["eps_vals"], pe["basin"]
    ec = float(pe["eps_c"][0])
    eps_max = float(eps_vals[-1])
    sub_mask = eps_vals < ec
    eps_sub = eps_vals[sub_mask]
    basin_sub = basin[:, sub_mask]
    dA_sub = basin_sub - basin_sub[:, :1]
    eps_ext = np.concatenate(([0.0], eps_sub, [ec]))
    dA_ext = np.hstack((np.zeros((len(t_vals), 1)), dA_sub, dA_sub[:, -1:]))

    ax_a.set_facecolor(COLLAPSE_HATCH_BG)
    ax_a.axvspan(ec, eps_max, facecolor=COLLAPSE_HATCH_BG, edgecolor="#B9B5AD", hatch="////", lw=0.0, zorder=1)
    im_a = ax_a.pcolormesh(
        eps_ext, t_vals, dA_ext, cmap=GAIN_CMAP, norm=TwoSlopeNorm(vmin=-0.16, vcenter=0.0, vmax=0.12),
        shading="gouraud", rasterized=True, zorder=2,
    )
    cs_p = ax_a.contour(eps_ext, t_vals, dA_ext, levels=[0.04, 0.08], colors=["#FFFFFF", "#FFFFFF"], linewidths=0.60, zorder=4)
    ax_a.clabel(cs_p, fmt="+%.2f", inline=True, inline_spacing=1.5, fontsize=5.6, manual=[(0.025, 0.50), (0.042, 0.34)])
    ax_a.contour(eps_ext, t_vals, dA_ext, levels=[0.002], colors=["#1D232A"], linewidths=1.05, zorder=5)
    ridge_e, ridge_t = _smooth_optimal_ridge(eps_sub, t_vals, basin_sub)
    ax_a.plot(ridge_e, ridge_t, color="#F3C969", lw=1.60, zorder=6)
    ax_a.axvline(ec, color="#141414", lw=1.15, ls="--", zorder=7)
    ax_a.text(0.055, 0.285, "Beneficial\n" + r"($\Delta\mathcal{A}_\infty>0$)", fontsize=5.5, fontweight="bold", color="#FFFFFF", ha="center", va="center", zorder=8)
    ax_a.text(0.046, 0.85, r"$\varepsilon_{\mathrm{opt}}(T)$", fontsize=5.8, fontweight="bold", color="#6E4E0A", ha="left", va="center",
              bbox=dict(facecolor="#F4F7F6", edgecolor="none", alpha=0.82, pad=0.35), zorder=8)
    ax_a.text(0.064, 1.54, r"Erosion ($\Delta\mathcal{A}_\infty<0$)", fontsize=5.6, fontweight="bold", color="#6D2822", ha="center", va="center", zorder=8)
    ax_a.set_yscale("log")
    ax_a.set_xlim(0.0, eps_max)
    ax_a.set_ylim(0.05, 2.0)
    ax_a.set_yticks([0.05, 0.1, 0.2, 0.5, 1.0, 2.0])
    ax_a.set_yticklabels(["0.05", "0.1", "0.2", "0.5", "1.0", "2.0"])
    ax_a.minorticks_off()
    ax_a.set_xlabel(r"Exploration rate $\varepsilon$")
    ax_a.set_ylabel("Eco\u2013social timescale ratio $T$")
    ax_a.set_title(r"2D basin gain map $\Delta\mathcal{A}_\infty(\varepsilon,T)$: III'", fontsize=7.2, fontweight="bold", pad=4.5)
    _style_box(ax_a)
    _panel_tag(ax_a, "a", x_off=-0.16)
    cb_a = fig.colorbar(im_a, ax=ax_a, fraction=0.048, pad=0.025)
    cb_a.set_ticks([-0.15, -0.10, -0.05, 0.00, 0.05, 0.10])
    cb_a.ax.tick_params(labelsize=5.4, length=2.0, pad=1.5)
    cb_a.outline.set_linewidth(0.55)

    # (b) Exact infinite-time nonlinear feedback w(R)
    eps_u = un["eps_u"]

    def _plot_exact_drop(ax, e_arr, y_arr, ec_val, fold_pt=None, **kwargs):
        m = e_arr < ec_val - 1e-6
        if fold_pt is not None:
            xs = np.concatenate((e_arr[m], [fold_pt[0]]))
            ys = np.concatenate((y_arr[m], [fold_pt[1]]))
        else:
            xs = e_arr[m]
            ys = y_arr[m]
        line, = ax.plot(xs, ys, **kwargs)
        col = line.get_color()
        ax.plot([ec_val, ec_val], [ys[-1], 0.0], color=col, lw=0.75, ls=":", alpha=0.80, zorder=2)
        ax.plot([ec_val, e_arr[-1]], [0.0, 0.0], color=col, lw=1.0, ls=line.get_linestyle(), alpha=0.75, zorder=2)

    ax_b.grid(True, color=GRID_COLOR, lw=GRID_LINE_WIDTH, alpha=GRID_ALPHA)
    _plot_exact_drop(ax_b, eps_u, un["w_linear_slow"], float(un["w_linear_ec"][0]), (float(un["w_linear_fold_vals"][0]), float(un["w_linear_fold_vals"][1])), color="#144A5B", lw=1.40, label=r"Linear $2R-1$ ($T=0.2$)")
    _plot_exact_drop(ax_b, eps_u, un["w_tanh4_0p5_slow"], float(un["w_tanh4_0p5_ec"][0]), (float(un["w_tanh4_0p5_fold_vals"][0]), float(un["w_tanh4_0p5_fold_vals"][1])), color="#3C888D", lw=1.30, ls="--", label=r"$\tanh[4(R-0.5)]$ ($T=0.2$)")
    _plot_exact_drop(ax_b, eps_u, un["w_tanh8_0p5_slow"], float(un["w_tanh8_0p5_ec"][0]), (float(un["w_tanh8_0p5_fold_vals"][0]), float(un["w_tanh8_0p5_fold_vals"][1])), color="#6FB3B0", lw=1.20, ls=":", label=r"$\tanh[8(R-0.5)]$ ($T=0.2$)")
    _plot_exact_drop(ax_b, eps_u, un["w_tanh4_0p4_slow"], float(un["w_tanh4_0p4_ec"][0]), (float(un["w_tanh4_0p4_fold_vals"][0]), float(un["w_tanh4_0p4_fold_vals"][1])), color="#1F4E78", lw=1.30, ls="-.", label=r"$\tanh[4(R-0.4)]$ ($T=0.2$)")
    _plot_exact_drop(ax_b, eps_u, un["w_tanh4_0p5_fast"], float(un["w_tanh4_0p5_ec"][0]), (float(un["w_tanh4_0p5_fold_vals"][0]), float(un["w_tanh4_0p5_fold_vals"][2])), color=COOPERATION_COLOR, lw=1.30, ls="--", label=r"$\tanh[4(R-0.5)]$ ($T=1.5$)")
    ax_b.set_xlim(0.0, 0.162)
    ax_b.set_ylim(-0.02, 1.03)
    ax_b.set_xlabel(r"Exploration rate $\varepsilon$")
    ax_b.set_ylabel(r"Exact basin $\mathcal{A}_\infty(\varepsilon)$")
    ax_b.set_title("Exact infinite-time basin: nonlinear $w(R)$", fontsize=7.2, fontweight="bold", pad=4.5)
    ax_b.legend(loc="lower left", fontsize=5.3, handlelength=1.65, labelspacing=0.18, frameon=True, facecolor="white", framealpha=0.90, edgecolor="none")
    _style_box(ax_b)
    _panel_tag(ax_b, "b", x_off=-0.16)

    # (c) Two-stage cooperative recovery drift decomposition from (0.42, 0.05)
    t_rec = up["rec_t"]
    ax_c1.grid(True, color=GRID_COLOR, lw=GRID_LINE_WIDTH, alpha=GRID_ALPHA)
    ax_c1.axhline(0.6 / 1.1, color="#555555", lw=0.75, ls=":", label=r"$x_{\mathrm{crit}}=0.545$")
    ax_c1.plot(t_rec, up["rec_slow_x"], color="#144A5B", lw=1.35, ls="-", label=r"$x(t)$, $T=0.2$ (recovers)")
    ax_c1.plot(t_rec, up["rec_slow_R"], color="#3C888D", lw=1.20, ls="--", label=r"$R(t)$, $T=0.2$")
    ax_c1.plot(t_rec, up["rec_fast_x"], color=COOPERATION_COLOR, lw=1.25, ls="-", label=r"$x(t)$, $T=1.5$ (collapses)")
    ax_c1.plot(t_rec, up["rec_fast_R"], color="#D47A4A", lw=1.15, ls="--", label=r"$R(t)$, $T=1.5$")
    ax_c1.set_xlim(0.0, 60.0)
    ax_c1.set_ylim(-0.04, 0.96)
    ax_c1.set_yticks([0.0, 0.4, 0.8])
    ax_c1.tick_params(labelbottom=False)
    ax_c1.set_ylabel(r"$R(t),\, x(t)$")
    ax_c1.set_title(r"Two-stage recovery from $(0.42, 0.05)$ ($\varepsilon=0.05$)", fontsize=7.2, fontweight="bold", pad=4.5)
    ax_c1.legend(loc="center right", bbox_to_anchor=(0.99, 0.34), fontsize=4.45, handlelength=1.35, labelspacing=0.13, ncol=2, frameon=True, facecolor="white", framealpha=0.92, edgecolor="none")
    _style_box(ax_c1)
    _panel_tag(ax_c1, "c", x_off=-0.16)

    ax_c2.grid(True, color=GRID_COLOR, lw=GRID_LINE_WIDTH, alpha=GRID_ALPHA)
    ax_c2.axhline(0.0, color="#222222", lw=0.75, ls="-")
    ax_c2.plot(t_rec, up["rec_slow_dexp"], color="#144A5B", lw=1.20, ls=":", label=r"$D_{\mathrm{exp}}$ ($T=0.2$)")
    ax_c2.plot(t_rec, up["rec_slow_dimi"], color="#144A5B", lw=1.35, ls="-", label=r"$D_{\mathrm{imi}}$ ($T=0.2$)")
    ax_c2.plot(t_rec, up["rec_fast_dexp"], color=COOPERATION_COLOR, lw=1.15, ls=":", label=r"$D_{\mathrm{exp}}$ ($T=1.5$)")
    ax_c2.plot(t_rec, up["rec_fast_dimi"], color=COOPERATION_COLOR, lw=1.25, ls="-", label=r"$D_{\mathrm{imi}}$ ($T=1.5$)")
    ax_c2.set_xlim(0.0, 60.0)
    ax_c2.set_ylim(-0.025, 0.058)
    ax_c2.set_yticks([-0.02, 0.0, 0.02, 0.04])
    ax_c2.set_xlabel(r"Time $t$")
    ax_c2.set_ylabel(r"Strategy drifts")
    ax_c2.legend(loc="upper right", fontsize=4.55, handlelength=1.4, labelspacing=0.14, ncol=2, frameon=True, facecolor="white", framealpha=0.90, edgecolor="none")
    _style_box(ax_c2)

    # (d) Deterministic ghost-bottleneck scaling across 4 decades
    de = pc["delta_eps"]
    ax_d.grid(True, color=GRID_COLOR, lw=GRID_LINE_WIDTH, alpha=GRID_ALPHA)
    ax_d.loglog(de[:14], pc["tau_iii"][:14], "o", ms=3.6, mfc=RESOURCE_COLOR, mec="white", mew=0.4,
                label=rf"Regime III fit ($14/24$ pts, slope ${float(pc['slope_iii'][0]):.3f}$)")
    ax_d.loglog(de[14:], pc["tau_iii"][14:], "o", ms=3.0, mfc="white", mec=RESOURCE_COLOR, mew=0.75)
    ax_d.loglog(de, 14.5402 / np.sqrt(de), "-", color=RESOURCE_COLOR, lw=1.2, alpha=0.85)
    ax_d.loglog(de[:14], pc["tau_iiip"][:14], "D", ms=3.3, mfc=COOPERATION_COLOR, mec="white", mew=0.4,
                label=rf"Regime III' fit ($14/24$ pts, slope ${float(pc['slope_iiip'][0]):.3f}$)")
    ax_d.loglog(de[14:], pc["tau_iiip"][14:], "D", ms=2.8, mfc="white", mec=COOPERATION_COLOR, mew=0.75)
    ax_d.loglog(de, 36.5917 / np.sqrt(de), "-", color=COOPERATION_COLOR, lw=1.2, alpha=0.85)
    ax_d.set_xlabel(r"Supercritical excess $\varepsilon - \varepsilon_c$")
    ax_d.set_ylabel(r"Deterministic collapse time $\tau_{\mathrm{collapse}}$")
    ax_d.set_title(r"Ghost bottleneck $\tau = \pi / \sqrt{\alpha_\varepsilon a(\varepsilon-\varepsilon_c)}$", fontsize=7.2, fontweight="bold", pad=4.5)
    ax_d.legend(loc="upper right", fontsize=5.5, frameon=True, facecolor="white", framealpha=0.90, edgecolor="none")
    _style_box(ax_d)
    _panel_tag(ax_d, "d", x_off=-0.16)

    _save_prl(fig, SM_DIR / "sm_fig4")


# =========================================================================
# SM FIGURE S5 (180 mm x 138 mm): Raw Collapse Times (with Table S1),
# Per-N Kramers Residuals, Multi-Horizon Cubic Crossover, & Ecological Noise
# =========================================================================
def build_sm_fig5() -> None:
    apply_publication_style(font_size=7.0)
    d1 = dict(np.load(DATA_DIR / "prl/prl_airy_collapse.npz", allow_pickle=False))
    up = dict(np.load(DATA_DIR / "prl/prl_upgrades.npz", allow_pickle=False))
    summary = json.loads((DATA_DIR / "prl/prl_summary.json").read_text(encoding="utf-8"))
    nf = summary["dataset1_airy"]["normal_form_III"]

    fig = plt.figure(figsize=(180.0 * MM_TO_INCH, 138.0 * MM_TO_INCH))
    grid = fig.add_gridspec(2, 2, left=0.085, right=0.975, top=0.930, bottom=0.085, wspace=0.25, hspace=0.31)
    ax_a = fig.add_subplot(grid[0, 0])
    ax_b = fig.add_subplot(grid[0, 1])
    ax_c = fig.add_subplot(grid[1, 0])
    ax_d = fig.add_subplot(grid[1, 1])

    n_colors = {100: "#C75A44", 200: "#D98A4E", 400: "#5AA09C", 800: "#2C7589", 1600: "#1D4E73", 3200: "#122A45"}
    n_markers = {100: "o", 200: "s", 400: "^", 800: "v", 1600: "D", 3200: "P"}
    ec = nf["eps_c"]

    # (a) Raw mean collapse time <tau(eps, N)> across N=100..3200 (110/120 points >= 98% uncensored; Table S1 lists all 12 censored points)
    ax_a.grid(True, color=GRID_COLOR, lw=GRID_LINE_WIDTH, alpha=GRID_ALPHA)
    ax_a.axvline(ec, color="#222222", lw=0.95, ls="--", zorder=2)
    eps_det = np.linspace(ec + 2.5e-4, 0.0825, 200)
    ax_a.plot(eps_det, nf["C_ghost"] / np.sqrt(eps_det - ec), color="#111111", lw=1.35, ls=":", label=r"$\pi/\sqrt{\alpha_\varepsilon a(\varepsilon-\varepsilon_c)}$", zorder=7)
    eps_raw = d1["eps_raw"]
    for iN, N in enumerate(d1["Ns_raw"]):
        N_int = int(N)
        mask = d1["coll_raw_frac"][iN] >= 0.98
        ax_a.plot(
            eps_raw[mask], d1["tau_raw_mean"][iN, mask],
            color=n_colors[N_int], lw=1.10, marker=n_markers[N_int], ms=2.8,
            mfc="white", mew=0.65, label=rf"$N={N_int}$", zorder=4,
        )
    ax_a.set_yscale("log")
    ax_a.set_xlim(0.056, 0.0825)
    ax_a.set_ylim(55.0, 9000.0)
    ax_a.set_xticks([0.058, 0.066, 0.074, 0.082])
    ax_a.set_xticklabels(["0.058", r"$\varepsilon_c$", "0.074", "0.082"])
    ax_a.set_xlabel(r"Exploration rate $\varepsilon$")
    ax_a.set_ylabel(r"Mean collapse time $\langle \tau \rangle$")
    ax_a.set_title(r"Raw finite-$N$ collapse times (Table S1)", fontsize=7.2, fontweight="bold", pad=4.5)
    ax_a.legend(loc="upper right", fontsize=5.0, handlelength=1.4, labelspacing=0.18, frameon=True, facecolor="white", framealpha=0.90, edgecolor="none")
    _style_box(ax_a)
    _panel_tag(ax_a, "a", x_off=-0.16)

    # (b) Per-N relative residuals vs exact Airy F(z) across z in [-1.6, 5.0]
    ax_b.grid(True, color=GRID_COLOR, lw=GRID_LINE_WIDTH, alpha=GRID_ALPHA)
    ax_b.axhline(0.0, color="#111111", lw=0.95, ls="-", zorder=2)
    ax_b.axhspan(-10.0, 10.0, color="#E8F1F2", alpha=0.55, zorder=1)
    z_main = d1["z_grid"]
    f_main = airy_universal_mfpt(z_main)
    z_kr = up["kram_z"]
    f_kr = airy_universal_mfpt(z_kr)

    for N_int in [100, 200, 400, 800, 1600, 3200]:
        lam_t = nf["lam_t_unit"] * (N_int ** (1.0 / 3.0))
        zs_all, rel_all, se_all = [], [], []
        if N_int in up["kram_Ns"]:
            ik = int(np.where(up["kram_Ns"] == N_int)[0][0])
            for iz, zv in enumerate(z_kr):
                if zv >= -1.61 and np.isfinite(up["kram_tau_mean"][ik, iz]) and up["kram_coll_frac"][ik, iz] >= 0.98:
                    zs_all.append(zv)
                    rel_all.append((up["kram_tau_mean"][ik, iz] / lam_t / f_kr[iz] - 1.0) * 100.0)
                    se_all.append((up["kram_tau_se"][ik, iz] / lam_t / f_kr[iz]) * 100.0)
        im = int(np.where(d1["Ns_collapse"] == N_int)[0][0])
        for iz, zv in enumerate(z_main):
            zs_all.append(zv)
            rel_all.append((d1["tau_mean_iii"][im, iz] / lam_t / f_main[iz] - 1.0) * 100.0)
            se_all.append((d1["tau_se_iii"][im, iz] / lam_t / f_main[iz]) * 100.0)
        order = np.argsort(zs_all)
        ax_b.errorbar(
            np.asarray(zs_all)[order], np.asarray(rel_all)[order], yerr=np.asarray(se_all)[order],
            color=n_colors[N_int], marker=n_markers[N_int], ms=2.8, lw=0.85, elinewidth=0.65,
            mfc="white", mew=0.65, label=rf"$N={N_int}$", zorder=4,
        )
    ax_b.set_xlim(-1.75, 5.25)
    ax_b.set_ylim(-20.0, 108.0)
    ax_b.set_xlabel(r"Rescaled control $z$ (Regime III)")
    ax_b.set_ylabel(r"Relative residual $(\langle\tau\rangle/\lambda_t - \mathcal{F})/\mathcal{F}$ (%)")
    ax_b.set_title(r"Per-$N$ residuals across Airy collapse ($\pm 1\,\mathrm{SE}$)", fontsize=7.2, fontweight="bold", pad=4.5)
    ax_b.legend(loc="upper right", fontsize=5.1, ncol=2, handlelength=1.3, frameon=True, facecolor="white", framealpha=0.92, edgecolor="none")
    _style_box(ax_b)
    _panel_tag(ax_b, "b", x_off=-0.16)

    # (c) Multi-horizon ZERO-PARAMETER verification of cubic median crossover N*_{1/2}(t_hor) ~ t_hor^3
    ax_c.grid(True, color=GRID_COLOR, lw=GRID_LINE_WIDTH, alpha=GRID_ALPHA)
    h_vals = up["mh_horizons"]
    h_line = np.geomspace(135.0, 440.0, 100)
    f_med0 = float(up["F_med_0"][0])
    f_mean0 = nf["F_airy_0"]
    lam1 = nf["lam_t_unit"]
    ax_c.loglog(h_line, (h_line / (lam1 * f_med0)) ** 3, "-", color="#111111", lw=1.55,
                label=r"Zero-param median $N_{1/2}^* \propto t_{\mathrm{hor}}^3$")
    ax_c.loglog(h_line, (h_line / (lam1 * f_mean0)) ** 3, "--", color=COOPERATION_COLOR, lw=1.30,
                label=r"Mean prediction $N_{\mathrm{mean}}^*$ ($1.71\times$ lower)")
    n_emp = up["mh_N_emp"]
    yerr_mh = np.vstack((n_emp - up["mh_N_emp_lo"], up["mh_N_emp_hi"] - n_emp))
    sl = up["mh_slope"]
    ax_c.errorbar(
        h_vals, n_emp, yerr=yerr_mh, fmt="o", ms=4.2, mfc=RESOURCE_COLOR, mec="white", mew=0.5,
        ecolor=RESOURCE_COLOR, elinewidth=1.0, capsize=2.2, zorder=6,
        label=rf"MC $N_{{1/2,\mathrm{{emp}}}}^*$ (slope ${sl[0]:.2f}$, 95% CI $[{sl[1]:.2f},{sl[2]:.2f}]$)",
    )
    ax_c.set_xlim(132, 445)
    ax_c.set_ylim(55, 3900)
    ax_c.set_xticks([150, 200, 300, 400])
    ax_c.set_xticklabels(["150", "200", "300", "400"])
    ax_c.set_yticks([100, 300, 1000, 3000])
    ax_c.set_yticklabels(["100", "300", "1000", "3000"])
    ax_c.minorticks_off()
    ax_c.set_xlabel(r"Observation horizon $t_{\mathrm{hor}}$")
    ax_c.set_ylabel(r"50%-collapse crossover size $N_{1/2}^*$")
    ax_c.set_title(r"Multi-horizon cubic crossover test ($\varepsilon=\varepsilon_c$)", fontsize=7.2, fontweight="bold", pad=4.5)
    ax_c.legend(loc="upper left", fontsize=4.85, handlelength=1.45, frameon=True, facecolor="white", framealpha=0.92, edgecolor="none")
    _style_box(ax_c)
    _panel_tag(ax_c, "c", x_off=-0.16)

    ins_c = ax_c.inset_axes([0.555, 0.11, 0.42, 0.37])
    ins_c.set_facecolor("white")
    ins_c.grid(True, color=GRID_COLOR, lw=0.35, alpha=0.7)
    zm = up["z_med_grid"]
    ins_c.semilogy(zm, airy_universal_mfpt(zm), "-", color="#111111", lw=1.15, label=r"$\mathcal{F}$")
    ins_c.semilogy(zm, up["med_pde"], "--", color=COOPERATION_COLOR, lw=1.15, label=r"$\mathcal{F}_{1/2}$")
    ins_c.axvline(0.0, color="#777777", lw=0.6, ls=":")
    ins_c.set_xlim(-1.1, 4.5)
    ins_c.set_ylim(1.2, 120.0)
    ins_c.set_xticks([-1, 0, 2, 4])
    ins_c.set_yticks([2, 10, 50])
    ins_c.set_yticklabels(["2", "10", "50"])
    ins_c.tick_params(labelsize=4.5, length=1.4, pad=0.8)
    ins_c.minorticks_off()
    ins_c.set_xlabel(r"$z$", fontsize=4.8, labelpad=0.2)
    ins_c.set_ylabel(r"$\mathcal{F}, \mathcal{F}_{1/2}$", fontsize=4.8, labelpad=0.2)
    ins_c.legend(loc="upper right", fontsize=4.4, handlelength=1.2, frameon=False)
    _style_box(ins_c)

    # (d) Multiplicative ecological noise Airy collapse under D_eff^tot
    ax_d.grid(True, color=GRID_COLOR, lw=GRID_LINE_WIDTH, alpha=GRID_ALPHA)
    z_line = np.linspace(-1.15, 3.25, 200)
    ax_d.semilogy(z_line, airy_universal_mfpt(z_line), "-", color="#111111", lw=1.55, label=r"Airy $\mathcal{F}(z_{\mathrm{tot}})$")
    eco_z = up["eco_z"]
    ax_d.semilogy(eco_z, up["eco_rescaled_sig0"][0], "o", ms=3.8, mfc="#5AA09C", mec="white", mew=0.4, label=r"$\sigma_R=1.5$ ($D_{\mathrm{eco}}/D_{\mathrm{dem}}=0.26$), $N=200$")
    ax_d.semilogy(eco_z, up["eco_rescaled_sig0"][1], "s", ms=3.8, mfc="#1D4E73", mec="white", mew=0.4, label=r"$\sigma_R=1.5$ ($D_{\mathrm{eco}}/D_{\mathrm{dem}}=0.26$), $N=800$")
    ax_d.semilogy(eco_z, up["eco_rescaled_sig1"][1], "D", ms=3.5, mfc="white", mec=COOPERATION_COLOR, mew=0.85, label=r"$\sigma_R=3.0$ ($D_{\mathrm{eco}}/D_{\mathrm{dem}}=1.03$), $N=800$")
    ax_d.set_xlim(-1.2, 3.3)
    ax_d.set_ylim(1.1, 120.0)
    ax_d.set_xlabel(r"Renormalized control $z_{\mathrm{tot}}$ (using $D_{\mathrm{eff}}^{\mathrm{tot}}$)")
    ax_d.set_ylabel(r"Rescaled time $\langle\tau\rangle/\lambda_t^{\mathrm{tot}}(N)$")
    ax_d.set_title(r"Ecological noise ($\sigma_R/\sqrt{N}$ scaling)", fontsize=7.2, fontweight="bold", pad=4.5)
    ax_d.legend(loc="upper right", fontsize=5.1, frameon=True, facecolor="white", framealpha=0.92, edgecolor="none")
    _style_box(ax_d)
    _panel_tag(ax_d, "d", x_off=-0.16)

    _save_prl(fig, SM_DIR / "sm_fig5")


# =========================================================================
# SM FIGURE S6 (180 mm x 138 mm): Unified Global-Basin x Local-Fold Quantiles,
# Finite-N Survival Convergence, Exact Unstable-Manifold Cutoff Shifts, & N=800 Test
# =========================================================================
def build_sm_fig6() -> None:
    apply_publication_style(font_size=7.0)
    rs = dict(np.load(DATA_DIR / "prl/prl_restructure.npz", allow_pickle=False))
    up = dict(np.load(DATA_DIR / "prl/prl_upgrades.npz", allow_pickle=False))
    summary = json.loads((DATA_DIR / "prl/prl_summary.json").read_text(encoding="utf-8"))
    nf_iii = summary["dataset1_airy"]["normal_form_III"]

    fig = plt.figure(figsize=(180.0 * MM_TO_INCH, 138.0 * MM_TO_INCH))
    grid = fig.add_gridspec(2, 2, left=0.085, right=0.975, top=0.930, bottom=0.085, wspace=0.25, hspace=0.31)
    ax_a = fig.add_subplot(grid[0, 0])
    ax_b = fig.add_subplot(grid[0, 1])
    ax_c = fig.add_subplot(grid[1, 0])
    ax_d = fig.add_subplot(grid[1, 1])

    t_fold = rs["sf_t_tilde"]
    s_fold = rs["sf_S_fold"]
    t_res = rs["sf_t_res_grid"]

    def _f_quant(q: float) -> float:
        return float(np.interp(1.0 - q, s_fold[::-1], t_fold[::-1]))

    # (a) Unified 10%, 50%, 90% quantile collapse tau_q^(mu) / lam_t(N) vs B_mu across all 8 scenarios!
    ax_a.grid(True, color=GRID_COLOR, lw=GRID_LINE_WIDTH, alpha=GRID_ALPHA)
    ax_a.axvline(0.5, color="#144A5B", lw=0.95, ls="--", zorder=2)
    ax_a.text(0.515, 11.2, r"$B_\mu=\frac{1}{2}$" + "\nmedian\ntransition", fontsize=5.1, color="#144A5B", va="top")

    b_g90 = np.linspace(0.14, 1.0, 200)
    b_g50 = np.linspace(0.505, 1.0, 200)
    b_g10 = np.linspace(0.905, 1.0, 80)
    ax_a.plot(b_g90, [_f_quant(1.0 - 0.10 / b) for b in b_g90], "-", color="#122A45", lw=1.40, label=r"Theory $q=90\%$: $\mathcal{F}_{1-0.1/B_\mu}(0)$")
    ax_a.plot(b_g50, [_f_quant(1.0 - 0.50 / b) for b in b_g50], "-", color="#2C7589", lw=1.45, label=r"Theory $q=50\%$: $\mathcal{F}_{1-0.5/B_\mu}(0)$")
    ax_a.plot(b_g10, [_f_quant(1.0 - 0.90 / b) for b in b_g10], "-", color=COOPERATION_COLOR, lw=1.35, label=r"Theory $q=10\%$: $\mathcal{F}_{1-0.9/B_\mu}(0)$")

    sc_meta = [
        ("III_T0p5_fixed",  0.5, 0.5, 2.0),
        ("III_T0p5_unif",   0.5, 0.5, 2.0),
        ("IIIp_T0p2_unif",  0.2, 0.5, 1.6),
        ("IIIp_T0p5_unif",  0.5, 0.5, 1.6),
        ("IIIp_T1p2_unif",  1.2, 0.5, 1.6),
        ("IIIp_T0p5_fixed", 0.5, 0.5, 1.6),
        ("IIIp_T0p5_highX", 0.5, 0.5, 1.6),
        ("IIIp_T0p5_lowX",  0.5, 0.5, 1.6),
    ]
    for key, Tv, eC, eD in sc_meta:
        nf_sc = saddle_node_normal_form(Tv, eC, eD)
        Ns = rs[f"sc_{key}_Ns"]
        N_big = int(Ns[-1])
        lam_t = nf_sc["lam_t_unit"] * (N_big ** (1.0 / 3.0))
        B_mu = float(rs[f"sc_{key}_Bmu"][0])
        emp_q = rs[f"sc_{key}_emp_q"][-1, 1, :] / lam_t  # R_th = 0.01
        ax_a.plot(B_mu, emp_q[2], "s", ms=4.2, mfc="#122A45", mec="white", mew=0.45, zorder=6)
        ax_a.plot(B_mu, emp_q[1], "o", ms=4.3, mfc="#2C7589", mec="white", mew=0.45, zorder=7)
        ax_a.plot(B_mu, emp_q[0], "^", ms=4.2, mfc=COOPERATION_COLOR, mec="white", mew=0.45, zorder=6)

    ax_a.set_xlim(0.18, 1.04)
    ax_a.set_ylim(-0.3, 12.2)
    ax_a.set_xlabel(r"Fold bottleneck-entry measure $B_\mu$")
    ax_a.set_ylabel(r"Rescaled collapse quantile $\tau_q^{(\mu)} / \lambda_t(N)$")
    ax_a.set_title(r"Global-to-local quantile transition across $B_\mu$ (8 scenarios)", fontsize=7.1, fontweight="bold", pad=4.5)
    ax_a.legend(loc="upper left", fontsize=4.85, handlelength=1.45, frameon=True, facecolor="white", framealpha=0.92, edgecolor="none")
    _style_box(ax_a)
    _panel_tag(ax_a, "a", x_off=-0.16)

    # (b) Finite-N convergence of rescaled survival curves Pr_mu(tau > t) across N = 400, 1200, 3200 in Regime III'
    ax_b.grid(True, color=GRID_COLOR, lw=GRID_LINE_WIDTH, alpha=GRID_ALPHA)
    ax_b.axhline(0.5, color="#777777", lw=0.75, ls=":", zorder=2)
    m_res = t_res <= 13.5
    conv_specs = [
        ("IIIp_T0p2_unif", "#144A5B", r"III' $T=0.2$ ($B_\mu=0.855$)"),
        ("IIIp_T0p5_unif", "#3C888D", r"III' $T=0.5$ ($B_\mu=0.580$)"),
        ("IIIp_T1p2_unif", "#C75A44", r"III' $T=1.2$ ($B_\mu=0.438$)"),
    ]
    n_lss = [(0, ":"), (1, "--"), (2, "-")]
    for key, col, lbl in conv_specs:
        B_mu = float(rs[f"sc_{key}_Bmu"][0])
        ax_b.plot(t_fold, B_mu * s_fold, color="#111111", lw=1.05, ls="-", alpha=0.80, zorder=3)
        for iN, ls in n_lss:
            emp_s = rs[f"sc_{key}_surv"][iN, 1, m_res]
            ax_b.plot(t_res[m_res], emp_s, color=col, lw=1.15 if iN == 2 else 0.90, ls=ls,
                      label=lbl if iN == 2 else None, zorder=5)
    handles_b, _ = ax_b.get_legend_handles_labels()
    handles_b.extend([
        Line2D([0], [0], color="#555555", lw=0.9, ls=":", label=r"$N=400$"),
        Line2D([0], [0], color="#555555", lw=0.9, ls="--", label=r"$N=1200$"),
        Line2D([0], [0], color="#555555", lw=1.15, ls="-", label=r"$N=3200$"),
        Line2D([0], [0], color="#111111", lw=1.05, ls="-", label=r"Theory $B_\mu S_{\mathrm{fold}}$"),
    ])
    ax_b.set_xlim(0.0, 13.5)
    ax_b.set_ylim(0.0, 0.96)
    ax_b.set_xlabel(r"Rescaled time $t / \lambda_t(N)$ ($\varepsilon=\varepsilon_c$)")
    ax_b.set_ylabel(r"Empirical survival $\Pr_\mu(\tau > t)$")
    ax_b.set_title(r"Finite-$N$ convergence to $B_\mu S_{\mathrm{fold}}$ ($N=400$" + "\u2013" + r"$3200$)", fontsize=7.1, fontweight="bold", pad=4.5)
    ax_b.legend(handles=handles_b, loc="upper right", fontsize=4.65, ncol=2, handlelength=1.4, frameon=True, facecolor="white", framealpha=0.92, edgecolor="none")
    _style_box(ax_b)
    _panel_tag(ax_b, "b", x_off=-0.16)

    # (c) Exact deterministic unstable-manifold cutoff shifts Delta tau_exit(R_th1 -> R_th2) + shifted collapse inset!
    ax_c.grid(True, color=GRID_COLOR, lw=GRID_LINE_WIDTH, alpha=GRID_ALPHA)
    lag_line = np.linspace(12.0, 275.0, 100)
    ax_c.plot(lag_line, lag_line, "-", color="#111111", lw=1.20, label=r"Exact ODE $W^u(E_{\mathrm{SN}})$ identity")

    lag_specs = [
        ("III_T0p5_fixed",  "o", "#122A45", r"III $T=0.5$ fixed"),
        ("III_T0p5_unif",   "D", "#C75A44", r"III $T=0.5$ unif"),
        ("IIIp_T1p2_unif",  "v", "#D98A4E", r"III' $T=1.2$ unif"),
        ("IIIp_T0p5_fixed", "s", "#2C7589", r"III' $T=0.5$ fixed"),
        ("IIIp_T0p5_unif",  "^", "#5AA09C", r"III' $T=0.5$ unif"),
        ("IIIp_T0p2_unif",  "P", "#1F4E78", r"III' $T=0.2$ unif"),
    ]
    for key, mk, col, lbl in lag_specs:
        dt_ode = rs[f"sc_{key}_dt_exit"]
        q50s = rs[f"sc_{key}_emp_q"][-1, :, 1]  # [R_th=0.03, 0.01, 0.001]
        dt_emp = np.array([q50s[1] - q50s[0], q50s[2] - q50s[1]])
        ax_c.plot(dt_ode, dt_emp, linestyle="none", marker=mk, ms=4.5, mfc=col, mec="white", mew=0.45, label=lbl, zorder=5)

    ax_c.set_xlim(12.0, 275.0)
    ax_c.set_ylim(12.0, 275.0)
    ax_c.set_xlabel(r"Exact ODE exit lag $\Delta\tau_{\mathrm{exit}}^{\mathrm{ODE}}$ along $W^u(E_{\mathrm{SN}})$")
    ax_c.set_ylabel(r"Empirical paired median shift $\Delta\tau_{50}$")
    ax_c.set_title(r"Deterministic cutoff shifts ($0.03\!\to\!0.01\!\to\!0.001$)", fontsize=7.1, fontweight="bold", pad=4.5)
    ax_c.legend(loc="upper left", fontsize=4.75, frameon=True, facecolor="white", framealpha=0.92, edgecolor="none")
    _style_box(ax_c)
    _panel_tag(ax_c, "c", x_off=-0.16)

    # Inset in (c): shifted survival curves for R_th in {0.03, 0.01, 0.001} at III' T=0.2, N=3200 collapsing onto one curve!
    ins_c = ax_c.inset_axes([0.54, 0.10, 0.43, 0.37])
    ins_c.set_facecolor("white")
    ins_c.grid(True, color=GRID_COLOR, lw=0.35, alpha=0.7)
    nf_02 = saddle_node_normal_form(0.2, 0.5, 1.6)
    lam_02 = nf_02["lam_t_unit"] * (3200.0 ** (1.0 / 3.0))
    dt_02 = rs["sc_IIIp_T0p2_unif_dt_exit"]
    s_02 = rs["sc_IIIp_T0p2_unif_surv"][-1]
    ins_c.plot(t_res + dt_02[0] / lam_02, s_02[0], ":", color="#D98A4E", lw=1.15, label=r"$0.03\!+\!\Delta\tau$")
    ins_c.plot(t_res, s_02[1], "-", color="#144A5B", lw=1.15, label=r"$0.01$")
    ins_c.plot(t_res - dt_02[1] / lam_02, s_02[2], "--", color="#2B6CB0", lw=1.05, label=r"$0.001\!-\!\Delta\tau$")
    ins_c.set_xlim(0.5, 12.5)
    ins_c.set_ylim(0.0, 0.90)
    ins_c.set_xticks([2, 6, 10])
    ins_c.set_yticks([0.0, 0.4, 0.8])
    ins_c.tick_params(labelsize=4.4, length=1.4, pad=0.8)
    ins_c.set_xlabel(r"Shifted $t/\lambda_t$", fontsize=4.6, labelpad=0.2)
    ins_c.set_ylabel(r"$\Pr$", fontsize=4.6, labelpad=0.2)
    ins_c.legend(loc="upper right", fontsize=3.9, handlelength=1.1, frameon=False)
    _style_box(ins_c)

    # (d) Paired-trajectory cutoff & alt-IC sensitivity at N = 800 across z in [-0.6, 3.0]
    ax_d.grid(True, color=GRID_COLOR, lw=GRID_LINE_WIDTH, alpha=GRID_ALPHA)
    lam_t_800 = nf_iii["lam_t_unit"] * (800.0 ** (1.0 / 3.0))
    z_line_c = np.linspace(-0.75, 3.2, 160)
    ax_d.semilogy(z_line_c, airy_universal_mfpt(z_line_c), "-", color="#111111", lw=1.50, label=r"Airy $\mathcal{F}(z)$")
    sz = up["sens_z"]
    ax_d.semilogy(sz, up["sens_r001_std"] / lam_t_800, "^", ms=4.2, mfc="#144A5B", mec="white", mew=0.4, label=r"$R_{\mathrm{th}}=0.001$, IC $(0.40, 0.90)$")
    ax_d.semilogy(sz, up["sens_r010_std"] / lam_t_800, "o", ms=4.0, mfc="#3C888D", mec="white", mew=0.4, label=r"$R_{\mathrm{th}}=0.010$, IC $(0.40, 0.90)$ (base)")
    ax_d.semilogy(sz, up["sens_r030_std"] / lam_t_800, "v", ms=4.0, mfc="#D47A4A", mec="white", mew=0.4, label=r"$R_{\mathrm{th}}=0.030$, IC $(0.40, 0.90)$")
    ax_d.semilogy(sz, up["sens_r010_altIC"] / lam_t_800, "s", ms=3.8, mfc="white", mec=COOPERATION_COLOR, mew=0.85, label=r"$R_{\mathrm{th}}=0.010$, alt. IC $(0.30, 0.85)$")
    ax_d.set_xlim(-0.8, 3.25)
    ax_d.set_ylim(1.1, 48.0)
    ax_d.set_xlabel(r"Rescaled control $z$ ($N=800$, Regime III)")
    ax_d.set_ylabel(r"Rescaled time $\langle\tau\rangle/\lambda_t(N)$")
    ax_d.set_title("Paired-trajectory cutoff and IC sensitivity", fontsize=7.1, fontweight="bold", pad=4.5)
    ax_d.legend(loc="upper right", fontsize=4.85, frameon=True, facecolor="white", framealpha=0.92, edgecolor="none")
    _style_box(ax_d)
    _panel_tag(ax_d, "d", x_off=-0.16)

    ins_d = ax_d.inset_axes([0.485, 0.255, 0.485, 0.365])
    ins_d.set_facecolor("white")
    ins_d.grid(True, color=GRID_COLOR, lw=0.35, alpha=0.7)
    ins_d.axhline(25.0, color="#144A5B", lw=0.75, ls="--")
    ins_d.axhline(19.62, color="#D47A4A", lw=0.75, ls="--")
    ins_d.errorbar(sz, up["sens_paired_diff_001_010"], yerr=up["sens_paired_se_001_010"], fmt="^-", ms=2.6, lw=0.95, color="#144A5B", capsize=1.5, label=r"$\tau_{0.001}-\tau_{0.01}$")
    ins_d.errorbar(sz, up["sens_paired_diff_010_030"], yerr=up["sens_paired_se_010_030"], fmt="v-", ms=2.6, lw=0.95, color="#D47A4A", capsize=1.5, label=r"$\tau_{0.01}-\tau_{0.03}$")
    ins_d.set_xlim(-0.85, 3.25)
    ins_d.set_ylim(12.0, 29.0)
    ins_d.set_xticks([0, 1, 2, 3])
    ins_d.set_yticks([15, 20, 25])
    ins_d.tick_params(labelsize=4.4, length=1.4, pad=0.8)
    ins_d.set_xlabel(r"$z$", fontsize=4.7, labelpad=0.2)
    ins_d.set_ylabel(r"Paired $\Delta\tau$", fontsize=4.7, labelpad=0.2)
    ins_d.legend(loc="lower left", fontsize=4.1, handlelength=1.1, frameon=False)
    _style_box(ins_d)

    _save_prl(fig, SM_DIR / "sm_fig6")


# =========================================================================
# SM FIGURE S7 (180 mm x 138 mm): Structured-Network Survival,
# Multi-Realization Thresholds (10 ER graphs/N), Active-Link Measurement,
# and Censored Collapse-Time Bracketing
# =========================================================================
def build_sm_fig7() -> None:
    apply_publication_style(font_size=7.0)
    un = dict(np.load(DATA_DIR / "prl/prl_universality.npz", allow_pickle=False))
    up = dict(np.load(DATA_DIR / "prl/prl_upgrades.npz", allow_pickle=False))
    d2 = dict(np.load(DATA_DIR / "prl/prl_effective_threshold.npz", allow_pickle=False))
    summary = json.loads((DATA_DIR / "prl/prl_summary.json").read_text(encoding="utf-8"))
    ec_wm = summary["dataset1_airy"]["normal_form_III"]["eps_c"]

    fig = plt.figure(figsize=(180.0 * MM_TO_INCH, 138.0 * MM_TO_INCH))
    grid = fig.add_gridspec(2, 2, left=0.085, right=0.975, top=0.930, bottom=0.085, wspace=0.25, hspace=0.31)
    ax_a = fig.add_subplot(grid[0, 0])
    ax_b = fig.add_subplot(grid[0, 1])
    ax_c = fig.add_subplot(grid[1, 0])
    ax_d = fig.add_subplot(grid[1, 1])

    # (a) Structured-network stochastic survival S_400(eps; t_hor=200) in Regime III'
    eps_net = un["eps_net"]
    ax_a.grid(True, color=GRID_COLOR, lw=GRID_LINE_WIDTH, alpha=GRID_ALPHA)
    ax_a.axvline(0.11957, color="#222222", lw=0.95, ls="--")
    ax_a.plot(eps_net, un["net_wm_slow"], color="#144A5B", lw=1.40, marker="o", ms=2.9, mfc="white", label=r"Well-mixed ($T=0.2$)")
    ax_a.plot(eps_net, un["net_er_slow"], color="#3C888D", lw=1.30, marker="s", ms=2.7, mfc="white", label=r"ER $\langle k\rangle\approx 5.7$ ($T=0.2$)")
    ax_a.plot(eps_net, un["net_lat_slow"], color="#2B6CB0", lw=1.30, marker="^", ms=2.9, mfc="white", label=r"2D lattice $20\times 20$ ($T=0.2$)")
    ax_a.plot(eps_net, un["net_wm_fast15"], color=COOPERATION_COLOR, lw=1.25, ls="--", marker="o", ms=2.5, mfc="white", label=r"Well-mixed ($T=1.5$)")
    ax_a.plot(eps_net, un["net_er_fast15"], color="#D47A4A", lw=1.20, ls="--", marker="s", ms=2.4, mfc="white", label=r"ER network ($T=1.5$)")
    ax_a.plot(eps_net, un["net_lat_fast15"], color="#B04B3E", lw=1.20, ls="--", marker="^", ms=2.6, mfc="white", label=r"2D lattice ($T=1.5$)")
    ax_a.set_xlim(0.0, 0.138)
    ax_a.set_ylim(-0.02, 1.03)
    ax_a.set_xlabel(r"Exploration rate $\varepsilon$")
    ax_a.set_ylabel(r"Horizon survival $\mathcal{S}_{400}(\varepsilon; t_{\mathrm{hor}}=200)$")
    ax_a.set_title(r"Interaction topology ($N=400$, Regime III')", fontsize=7.2, fontweight="bold", pad=4.5)
    ax_a.legend(loc="lower left", fontsize=5.1, handlelength=1.65, frameon=True, facecolor="white", framealpha=0.92, edgecolor="none")
    _style_box(ax_a)
    _panel_tag(ax_a, "a", x_off=-0.16)

    # (b) Multi-realization finite-horizon tipping thresholds eps_50(N; t_hor=300)
    Ns_net = up["net_Ns"]
    idx_er54 = int(np.argmin(np.abs(up["net_eps_er"] - 0.054)))
    idx_er56 = int(np.argmin(np.abs(up["net_eps_er"] - 0.056)))
    idx_er58 = int(np.argmin(np.abs(up["net_eps_er"] - 0.058)))
    idx_lat46 = int(np.argmin(np.abs(up["net_eps_lat"] - 0.046)))
    idx_lat48 = int(np.argmin(np.abs(up["net_eps_lat"] - 0.048)))

    er_50_m = up["net_er_eps50_g"].mean(axis=1)
    er_50_sd = up["net_er_eps50_g"].std(axis=1, ddof=1)
    lat_50 = up["net_lat_eps50"]
    eta_er_meas = float(np.nanmean(up["net_er_eta_samp_g"][-1, :, idx_er56]))
    eta_lat_meas = float(up["net_lat_eta_samp"][-1, idx_lat46])
    ec_er_pa = eta_er_meas * ec_wm / (1.0 - (1.0 - eta_er_meas) * ec_wm)
    ec_lat_pa = eta_lat_meas * ec_wm / (1.0 - (1.0 - eta_lat_meas) * ec_wm)

    ax_b.grid(True, color=GRID_COLOR, lw=GRID_LINE_WIDTH, alpha=GRID_ALPHA)
    ax_b.axhline(ec_wm, color="#333333", lw=0.85, ls=":", label=rf"WM $\varepsilon_c={ec_wm:.4f}$")
    ax_b.axhline(ec_er_pa, color="#2C7589", lw=0.85, ls="--", label=rf"Pair approx. ER ({ec_er_pa:.4f})")
    ax_b.axhline(ec_lat_pa, color=COOPERATION_COLOR, lw=0.85, ls="--", label=rf"Pair approx. 2D ({ec_lat_pa:.4f})")
    ax_b.semilogx(d2["Ns"], d2["eps_eff"], "D-", color="#144A5B", lw=1.25, ms=3.2, mfc="white", label=r"Well-mixed $\varepsilon_c^{\mathrm{eff}}$")
    ax_b.errorbar(Ns_net, er_50_m, yerr=er_50_sd, fmt="o-", color="#2C7589", lw=1.35, ms=3.8, mfc="white", capsize=2.0,
                  label=r"ER (10 connected/$N$, $\pm 1\,\mathrm{SD}$)")
    ax_b.semilogx(Ns_net, lat_50, "^-", color=COOPERATION_COLOR, lw=1.35, ms=4.0, mfc="white", label=r"2D square lattice ($k=4$)")
    ax_b.set_xlim(80, 3800)
    ax_b.set_ylim(0.034, 0.071)
    ax_b.set_xlabel(r"Population size $N$")
    ax_b.set_ylabel(r"50%-collapse threshold $\varepsilon_{50}(N; t_{\mathrm{hor}}=300)$")
    ax_b.set_title("Multi-realization threshold renormalization", fontsize=7.2, fontweight="bold", pad=4.5)
    ax_b.legend(loc="lower right", fontsize=4.7, handlelength=1.45, frameon=True, facecolor="white", framealpha=0.92, edgecolor="none")
    _style_box(ax_b)
    _panel_tag(ax_b, "b", x_off=-0.16)

    # (c) Directly measured active C-D link ratios eta_samp & eta_edge
    ax_c.grid(True, color=GRID_COLOR, lw=GRID_LINE_WIDTH, alpha=GRID_ALPHA)
    er_es_m = np.nanmean(up["net_er_eta_samp_g"][:, :, idx_er56], axis=1)
    er_es_sd = np.nanstd(up["net_er_eta_samp_g"][:, :, idx_er56], axis=1, ddof=1)
    er_ee_m = np.nanmean(up["net_er_eta_edge_g"][:, :, idx_er56], axis=1)
    er_ee_sd = np.nanstd(up["net_er_eta_edge_g"][:, :, idx_er56], axis=1, ddof=1)
    lat_es = up["net_lat_eta_samp"][:, idx_lat46]

    ax_c.axhline(0.800, color="#2C7589", lw=0.85, ls=":", label=r"Bethe $k=6$: $(k-2)/(k-1)=0.800$")
    ax_c.axhline(2.0 / 3.0, color=COOPERATION_COLOR, lw=0.85, ls=":", label=r"Bethe $k=4$: $(k-2)/(k-1)=0.667$")
    ax_c.errorbar(Ns_net, er_ee_m, yerr=er_ee_sd, fmt="s--", color="#6FB3B0", lw=1.15, ms=3.4, mfc="white", capsize=1.8,
                  label=r"ER unweighted $\eta_{\mathrm{edge}}$")
    ax_c.errorbar(Ns_net, er_es_m, yerr=er_es_sd, fmt="o-", color="#2C7589", lw=1.35, ms=3.8, mfc="white", capsize=1.8,
                  label=r"ER degree-weighted $\eta_{\mathrm{samp}}$")
    ax_c.semilogx(Ns_net, lat_es, "^-", color=COOPERATION_COLOR, lw=1.35, ms=4.0, mfc="white",
                  label=r"2D lattice $\eta_{\mathrm{samp}} = \eta_{\mathrm{edge}}$")
    ax_c.set_xscale("log")
    ax_c.set_xlim(80, 3200)
    ax_c.set_ylim(0.56, 0.91)
    ax_c.set_xlabel(r"Population size $N$")
    ax_c.set_ylabel("Active $C$–$D$ link ratio " + r"$\eta = p_{CD}/[2x(1-x)]$")
    ax_c.set_title("Direct measurement of active $C$–$D$ link suppression", fontsize=7.2, fontweight="bold", pad=4.5)
    ax_c.legend(loc="lower right", fontsize=4.75, handlelength=1.55, frameon=True, facecolor="white", framealpha=0.92, edgecolor="none")
    _style_box(ax_c)
    _panel_tag(ax_c, "c", x_off=-0.16)

    # (d) Censored mean collapse-time bracketing <min(tau, 3000)> across N = 100..2500
    ax_d.grid(True, color=GRID_COLOR, lw=GRID_LINE_WIDTH, alpha=GRID_ALPHA)
    n_ref = np.geomspace(90, 2900, 80)
    ax_d.loglog(n_ref, 34.93 * (n_ref ** (1.0 / 3.0)), "--", color="#222222", lw=1.15, label=r"WM theory $34.93\,N^{1/3}$ ($\varepsilon_c=0.0661$)")
    er_tau_m = up["net_er_tau_g"].mean(axis=1)
    er_tau_se = up["net_er_tau_g"].std(axis=1, ddof=1) / np.sqrt(up["net_er_tau_g"].shape[1])
    Ns_f = Ns_net.astype(float)
    s_er56 = float(np.polyfit(np.log(Ns_f), np.log(er_tau_m[:, idx_er56]), 1)[0])
    s_er58 = float(np.polyfit(np.log(Ns_f), np.log(er_tau_m[:, idx_er58]), 1)[0])
    s_lat46 = float(np.polyfit(np.log(Ns_f), np.log(up["net_lat_tau"][:, idx_lat46]), 1)[0])
    s_lat48 = float(np.polyfit(np.log(Ns_f), np.log(up["net_lat_tau"][:, idx_lat48]), 1)[0])

    ax_d.errorbar(Ns_net, er_tau_m[:, idx_er54], yerr=er_tau_se[:, idx_er54], fmt="o:", color="#5AA09C", lw=1.00, ms=3.0, mfc="white", label=r"ER $\varepsilon=0.054$ (subcritical)")
    ax_d.errorbar(Ns_net, er_tau_m[:, idx_er56], yerr=er_tau_se[:, idx_er56], fmt="o-", color="#2C7589", lw=1.35, ms=3.7, mfc="white", label=rf"ER $\varepsilon=0.056$ (slope ${s_er56:.3f}$)")
    ax_d.errorbar(Ns_net, er_tau_m[:, idx_er58], yerr=er_tau_se[:, idx_er58], fmt="s--", color="#1D4E73", lw=1.10, ms=3.2, mfc="white", label=rf"ER $\varepsilon=0.058$ (slope ${s_er58:.3f}$)")
    ax_d.errorbar(Ns_net, up["net_lat_tau"][:, idx_lat46], yerr=up["net_lat_tau_se"][:, idx_lat46], fmt="^-", color=COOPERATION_COLOR, lw=1.35, ms=3.9, mfc="white", label=rf"2D lat $\varepsilon=0.046$ (slope ${s_lat46:.3f}$)")
    ax_d.errorbar(Ns_net, up["net_lat_tau"][:, idx_lat48], yerr=up["net_lat_tau_se"][:, idx_lat48], fmt="v--", color="#D47A4A", lw=1.10, ms=3.4, mfc="white", label=rf"2D lat $\varepsilon=0.048$ (slope ${s_lat48:.3f}$)")
    ax_d.set_xscale("log")
    ax_d.set_yscale("log")
    ax_d.set_xlim(85, 3000)
    ax_d.set_ylim(140, 2200)
    ax_d.set_xlabel(r"Population size $N$")
    ax_d.set_ylabel(r"Censored mean $\langle \min(\tau, 3000) \rangle$")
    ax_d.set_title("Network tipping-window bracketing (10 ER graphs/$N$)", fontsize=7.2, fontweight="bold", pad=4.5)
    ax_d.legend(loc="upper left", fontsize=4.65, handlelength=1.45, frameon=True, facecolor="white", framealpha=0.92, edgecolor="none")
    _style_box(ax_d)
    _panel_tag(ax_d, "d", x_off=-0.16)

    _save_prl(fig, SM_DIR / "sm_fig7")


def main(out_dir: Path | None = None) -> None:
    global OUT_FIG_DIR, SM_DIR
    if out_dir is not None:
        OUT_FIG_DIR = Path(out_dir)
        SM_DIR = Path(out_dir)
    OUT_FIG_DIR.mkdir(parents=True, exist_ok=True)
    build_prl_fig1()
    build_prl_fig2()
    build_prl_fig3()
    _save_prl(build_figure1(load_figure1_data(DATA_DIR / "figure1")), SM_DIR / "sm_fig1")
    _save_prl(build_figure2(load_figure2_data(DATA_DIR / "figure2")), SM_DIR / "sm_fig2")
    build_sm_fig3()
    build_sm_fig4()
    build_sm_fig5()
    build_sm_fig6()
    build_sm_fig7()
    print(f"Generated Main Figs. 1-3 and SM Figs. S1-S7 in {OUT_FIG_DIR}", flush=True)


if __name__ == "__main__":
    main()
