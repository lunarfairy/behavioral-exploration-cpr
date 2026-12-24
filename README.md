# Behavioral Exploration in Renewable Common-Pool Resources

Core simulation, analytical verification, and figure-reproduction codebase for:

> J. Lu, T. Shi, H. Qian, and C. Tu, *Behavioral Exploration Reshapes Persistence Basins and Finite-Time Collapse in Renewable Commons*.

## Environment

- Python `>= 3.10` (tested on Python 3.12 with `numpy`, `scipy`, `matplotlib`)
- C compiler with POSIX threads (`cc`, `gcc`, or `clang`) for compiling `src/cpr_exploration/c_abm.c` automatically on first run

Install Python dependencies:

```bash
pip install -r requirements.txt
```

## Repository Layout

- `src/cpr_exploration/model.py`, `abm.py`, `numerics.py`, `cases.py`, `initial_conditions.py`: macroscopic ODE model, asynchronous finite-population Markov chain, bifurcation solvers, and benchmark configurations.
- `src/cpr_exploration/c_abm.c`: multithreaded C kernels for well-mixed and structured-network (Erdos-Renyi and 2D periodic square lattice) Monte Carlo simulations, paired multi-cutoff first-passage times, and active-link sampling.
- `src/cpr_exploration/prl_experiments.py`: Airy first-passage collapse, finite-horizon tipping thresholds, nonlinear scarcity feedback, and network universality suites.
- `src/cpr_exploration/prl_upgrades.py`: canonical backward-Kolmogorov survival PDE, multi-horizon cubic crossover test, Kramers-wing residuals, paired cutoff and ecological-noise checks, and multi-realization network ensembles.
- `src/cpr_exploration/prl_restructure.py`: double-boundary timescale resonance `[T_-(p), T_+(p)]`, unified global-basin x local-fold survival verification across eight scenarios, and censoring summary table.
- `src/cpr_exploration/prl_figures.py` (`figure1.py`--`figure4.py`, `style.py`): reproduces Main Figs. 1--3 and Supplemental Material Figs. S1--S7 from `data/` into `figures/`.
- `data/`: cached `.npz` and `.json` source datasets used by all publication figures.
- `tests/`: unit tests covering equilibria, Jacobians, transition probabilities, numerical integration, separatrices, and exact basin areas.

## Usage

### 1. Run unit tests

```bash
PYTHONPATH=src python tests/test_model.py
PYTHONPATH=src python tests/test_abm.py
PYTHONPATH=src python tests/test_numerics_and_figures.py
```

### 2. Reproduce all figures from cached datasets (`data/` -> `figures/`)

```bash
MPLBACKEND=Agg PYTHONPATH=src python -m cpr_exploration.prl_figures
```

Outputs `prl_fig1`--`prl_fig3` (Main Figs. 1--3) and `sm_fig1`--`sm_fig7` (Supplemental Material Figs. S1--S7) as vector PDF and 350-DPI PNG files inside `figures/`.

### 3. Recompute simulation datasets from scratch

```bash
MPLBACKEND=Agg PYTHONPATH=src python run.py --experiment all --profile manuscript --force
MPLBACKEND=Agg PYTHONPATH=src python -m cpr_exploration.prl_experiments
MPLBACKEND=Agg PYTHONPATH=src python -m cpr_exploration.prl_upgrades
MPLBACKEND=Agg PYTHONPATH=src python -m cpr_exploration.prl_restructure
```

For a quick end-to-end smoke check of `run.py` into a temporary directory:

```bash
MPLBACKEND=Agg PYTHONPATH=src python run.py --experiment all --profile smoke --plot --force \
    --source-dir /tmp/cpr_smoke_data --figures-dir /tmp/cpr_smoke_figs
```

## License

Released under the [MIT License](LICENSE).

## Contact

Corresponding author: Chengyi Tu (`chengyitu1986@gmail.com`).
