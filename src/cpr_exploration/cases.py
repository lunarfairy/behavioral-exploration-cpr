"""Representative parameter cases shared across manuscript figures."""
from __future__ import annotations

from dataclasses import dataclass

from .model import Parameters


@dataclass(frozen=True)
class FigureCase:
    label: str
    regime: str
    short_title: str
    parameters: Parameters


def figure1_six_cases() -> list[FigureCase]:
    """Six high-contrast cases spanning Regimes I, II, III under shared T=0.5 and (R0,x0)=(0.5,0.5).

    Clean single-parameter progression across columns:
      Column 1: Regime I   (c=0.1, d=1.5; e_mid = 0.80 < 1, persistent for all eps in (0, 1])
      Column 2: Regime II  (c=0.5, d=1.5; e_mid = 1.00 = 1, continuous collapse at eps_c = 0.20)
      Column 3: Regime III (c=0.5, d=2.0; e_mid = 1.25 > 1, saddle-node collapse at eps_c ~= 0.066)
    """
    return [
        # Top row: moderate / subthreshold exploration
        FigureCase("I_low", "I", "Damped oscillatory persistence", Parameters(T=0.5, c=0.10, d=1.50, eps=0.01)),
        FigureCase("II_sub", "II", "Subcritical persistence", Parameters(T=0.5, c=0.50, d=1.50, eps=0.05)),
        FigureCase("III_sub", "III", "Near-threshold noise tipping", Parameters(T=0.5, c=0.50, d=2.00, eps=0.05)),
        # Bottom row: high / supercritical exploration
        FigureCase("I_high", "I", "Overdamped persistence", Parameters(T=0.5, c=0.10, d=1.50, eps=0.70)),
        FigureCase("II_sup", "II", "Supercritical slow erosion", Parameters(T=0.5, c=0.50, d=1.50, eps=0.25)),
        FigureCase("III_sup", "III", "Supercritical saddle-node collapse", Parameters(T=0.5, c=0.50, d=2.00, eps=0.075)),
    ]
