"""Reproducible calculation and figure-export CLI for behavioral exploration in CPR dynamics."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

import numpy as np
import scipy

ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from cpr_exploration.cases import figure1_six_cases  # noqa: E402
from cpr_exploration.figure1 import compute_figure1_data, plot_figure1  # noqa: E402
from cpr_exploration.figure2 import compute_figure2_data, plot_figure2  # noqa: E402
from cpr_exploration.figure3 import compute_figure3_data, plot_figure3  # noqa: E402
from cpr_exploration.figure4 import compute_figure4_data, plot_figure4  # noqa: E402


def _display_path(path: Path) -> str:
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def run_figure1(source_root: Path, figures_root: Path, smoke: bool, plot: bool, force: bool) -> dict:
    n, repeats, t_end = (50, 4, 2.0) if smoke else (300, 50, 150.0)
    out = source_root / "figure1"
    meta = compute_figure1_data(
        out_dir=out,
        n=n,
        repeats=repeats,
        t_end=t_end,
        sample_dt=0.2,
        force=force,
    )
    if plot:
        outputs = plot_figure1(out, figures_root)
        meta["exported_figures"] = [_display_path(p) for p in outputs]
    return meta


def run_figure2(source_root: Path, figures_root: Path, smoke: bool, plot: bool, force: bool) -> dict:
    n_initial, t_end = (5, 2.0) if smoke else (50, 150.0)
    out = source_root / "figure2"
    meta = compute_figure2_data(
        out_dir=out,
        n_initial=n_initial,
        t_end=t_end,
        dt=0.02,
        sample_dt=0.2,
        force=force,
    )
    if plot:
        outputs = plot_figure2(out, figures_root)
        meta["exported_figures"] = [_display_path(p) for p in outputs]
    return meta


def run_figure3(source_root: Path, figures_root: Path, smoke: bool, plot: bool, force: bool) -> dict:
    field_grid, basin_grid = (41, 31) if smoke else (121, 81)
    out = source_root / "figure3"
    meta = compute_figure3_data(
        out_dir=out,
        field_grid=field_grid,
        basin_grid=basin_grid,
        force=force,
    )
    if plot:
        outputs = plot_figure3(out, figures_root)
        meta["exported_figures"] = [_display_path(p) for p in outputs]
    return meta


def run_figure4(source_root: Path, figures_root: Path, smoke: bool, plot: bool, force: bool) -> dict:
    map_grid, basin_nt, basin_neps = (30, 8, 10) if smoke else (100, 28, 34)
    out = source_root / "figure4"
    meta = compute_figure4_data(
        out_dir=out,
        map_grid=map_grid,
        basin_nt=basin_nt,
        basin_neps=basin_neps,
        force=force,
    )
    if plot:
        outputs = plot_figure4(out, figures_root)
        meta["exported_figures"] = [_display_path(p) for p in outputs]
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--experiment",
        choices=["all", "figure1", "figure2", "figure3", "figure4"],
        default="all",
        help="Experiment module to run",
    )
    parser.add_argument(
        "--profile",
        choices=["smoke", "manuscript"],
        default="smoke",
        help="smoke is a fast verification check; manuscript runs full publication settings",
    )
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=WORKSPACE / "data",
        help="Directory for cached NPZ/CSV source data",
    )
    parser.add_argument(
        "--figures-dir",
        type=Path,
        default=WORKSPACE / "figures",
        help="Directory for exported figures",
    )
    parser.add_argument("--plot", action="store_true", help="Export figures from cached source data")
    parser.add_argument("--force", action="store_true", help="Recompute even if cached source data exists")
    args = parser.parse_args()

    args.source_dir.mkdir(parents=True, exist_ok=True)
    metadata = {
        "profile": args.profile,
        "variable_order": ["R", "x"],
        "versions": {"numpy": np.__version__, "scipy": scipy.__version__},
        "cases": [
            {"label": c.label, "regime": c.regime, "parameters": asdict(c.parameters)}
            for c in figure1_six_cases()
        ],
        "experiments": {},
    }

    for name, fn in [
        ("figure1", run_figure1),
        ("figure2", run_figure2),
        ("figure3", run_figure3),
        ("figure4", run_figure4),
    ]:
        if args.experiment in ("all", name):
            metadata["experiments"][name] = fn(
                args.source_dir,
                args.figures_dir,
                smoke=(args.profile == "smoke"),
                plot=args.plot,
                force=args.force,
            )

    meta_path = args.source_dir / "run_metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Finished. Metadata written to {meta_path}")


if __name__ == "__main__":
    main()
