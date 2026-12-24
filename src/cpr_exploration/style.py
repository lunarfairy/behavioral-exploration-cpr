"""Publication styling and four-format export conventions aligned with cpr-updown."""
from __future__ import annotations

from pathlib import Path

import matplotlib as mpl


MM_TO_INCH = 1.0 / 25.4

# cpr-updown signature muted Morandi scientific palette
RESOURCE_COLOR = "#173F67"       # Deep steel blue (Resource R)
RESOURCE_MEAN = "#3B6E8F"        # Mid steel blue (ABM mean / secondary R)
COOPERATION_COLOR = "#9E4747"    # Muted brick red (Cooperation x)
COOPERATION_MEAN = "#C4706A"     # Warm brick rose (ABM mean / secondary x)
PERSIST_COLOR = "#3F7C70"        # Muted teal
WARNING_COLOR = "#A9782B"        # Muted ochre
COLLAPSE_COLOR = "#8F3B3A"       # Deep wine red
NEUTRAL = "#5B5B5B"

ZERO_REFERENCE_COLOR = "#C8CBCF"
ZERO_REFERENCE_WIDTH = 0.55
GRID_COLOR = "#D9DDE2"
GRID_LINE_WIDTH = 0.45
GRID_ALPHA = 0.65
CLOSED_SPINE_COLOR = "#333333"
CLOSED_SPINE_WIDTH = 0.65

REGIME_FILLS = ("#EEF5F6", "#FBF5E9", "#F0F1F2")


def apply_publication_style(font_size: float = 7.0) -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "Liberation Sans"],
            "mathtext.fontset": "stixsans",
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.size": font_size,
            "axes.labelsize": font_size,
            "axes.titlesize": font_size + 0.5,
            "axes.linewidth": 0.7,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "xtick.labelsize": font_size - 0.5,
            "ytick.labelsize": font_size - 0.5,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "legend.frameon": False,
            "legend.fontsize": font_size - 0.3,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def export_figure(fig, output_base: Path) -> list[Path]:
    """Export SVG (editable text), PDF (TrueType 42), 600-DPI LZW TIFF, and 300-DPI PNG."""
    output_base.parent.mkdir(parents=True, exist_ok=True)
    outputs = [
        output_base.with_suffix(".svg"),
        output_base.with_suffix(".pdf"),
        output_base.with_suffix(".tiff"),
        output_base.with_suffix(".png"),
    ]
    fig.savefig(outputs[0], bbox_inches="tight")
    fig.savefig(outputs[1], bbox_inches="tight")
    fig.savefig(outputs[2], dpi=600, bbox_inches="tight", pil_kwargs={"compression": "tiff_lzw"})
    fig.savefig(outputs[3], dpi=300, bbox_inches="tight")
    return outputs
