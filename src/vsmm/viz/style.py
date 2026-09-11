"""Shared chart styling.

Colour choices follow the encoding's JOB, not taste:

  * EXPIRIES are an ordered magnitude, not a set of unrelated categories, so
    curves across maturity use a single-hue sequential (ordinal) blue ramp
    light -> dark.  Using eight unrelated hues for eight expiries would throw
    away the ordering the reader needs most.
  * A SINGLE series (ATM term structure) gets one colour and no legend -- the
    title names it.
  * RESIDUALS have polarity (too cheap / too expensive), so they use a
    DIVERGING blue<->red ramp with a neutral grey midpoint.  A sequential ramp
    here would hide the sign, which is the whole message.

The ordinal ramp below was checked with the palette validator (monotone
lightness, adjacent lightness gaps >= 0.06, light end clearing the surface at
2.06:1, single hue within 3 degrees) rather than chosen by eye.
"""

from __future__ import annotations

import matplotlib as mpl
import numpy as np

# Chrome and ink
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"

# Single-hue sequential blue, ordinal steps (light end clears the surface)
BLUE_ORDINAL = ["#86b6ef", "#6da7ec", "#5598e7", "#3987e5", "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b"]
BLUE = "#2a78d6"
ORANGE = "#eb6834"
AQUA = "#1baf7a"
RED = "#d03b3b"
GOOD = "#0ca30c"

# Diverging: blue <-> red through neutral grey
DIVERGING = mpl.colors.LinearSegmentedColormap.from_list(
    "blue_grey_red", ["#104281", "#2a78d6", "#86b6ef", "#f0efec", "#f0a8a8", "#e34948", "#8f1f1f"]
)
SEQUENTIAL = mpl.colors.LinearSegmentedColormap.from_list(
    "blue_seq", ["#eaf2fd", "#cde2fb", "#9ec5f4", "#5598e7", "#2a78d6", "#184f95", "#0d366b"]
)


def ordinal_colors(n: int) -> list[str]:
    """n evenly-spaced steps of the blue ordinal ramp, light -> dark.

    Light means short-dated, dark means long-dated.  Consistent across every
    chart in the project so the reader learns the mapping once.
    """
    if n <= 1:
        return [BLUE]
    idx = np.linspace(0, len(BLUE_ORDINAL) - 1, n).round().astype(int)
    return [BLUE_ORDINAL[i] for i in idx]


def apply_style():
    """Set rcParams once.  Recessive chrome, thin marks, readable ticks."""
    mpl.rcParams.update({
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "font.family": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 9,
        "axes.titlesize": 11,
        "axes.titleweight": "semibold",
        "axes.titlecolor": INK,
        "axes.titlelocation": "left",
        "axes.titlepad": 10,
        "axes.labelsize": 9,
        "axes.labelcolor": INK_SECONDARY,
        "axes.edgecolor": AXIS,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.7,
        "xtick.color": INK_MUTED,
        "ytick.color": INK_MUTED,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "legend.frameon": False,
        "legend.fontsize": 8,
        "legend.labelcolor": INK_SECONDARY,
        "lines.linewidth": 2.0,
        "lines.solid_capstyle": "round",
        "figure.dpi": 150,
        "savefig.dpi": 150,
        "savefig.bbox": "tight",
    })
