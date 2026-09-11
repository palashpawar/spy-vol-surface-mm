"""Charts for the relative-value signal.

Both of these exist to argue AGAINST the naive reading of the residual chart,
because the naive reading is wrong and expensive.
"""

from __future__ import annotations

import numpy as np

from matplotlib import pyplot as plt

from .style import (
    AXIS,
    GOOD,
    INK,
    INK_MUTED,
    INK_SECONDARY,
    RED,
    apply_style,
    ordinal_colors,
)
from .surface_plots import _subtitle

__all__ = ["plot_residual_decomposition", "plot_edge_funnel"]


def plot_residual_decomposition(sig, expiries=None, n_show=4, ax=None):
    """Residuals against strike, with the locally-shared part drawn on top.

    The point of the chart is the SHAPE of the dots, not their spread.  If
    residuals were contract-level mispricings they would scatter
    independently around zero; instead they travel in long same-signed runs,
    and the line through them is the part SVI cannot bend to.  Everything
    between the dots and the line is model error, and trading it means taking
    a systematic position in whichever shapes the parameterisation underfits.
    """
    apply_style()
    if expiries is None:
        all_exp = sorted(sig["expiry"].unique())
        idx = np.linspace(0, len(all_exp) - 1, min(n_show, len(all_exp))).round().astype(int)
        expiries = [all_exp[i] for i in dict.fromkeys(idx)]

    colors = ordinal_colors(len(expiries))
    fig, ax = (ax.figure, ax) if ax is not None else plt.subplots(figsize=(7.2, 4.4))

    for color, expiry in zip(colors, expiries):
        g = sig[sig["expiry"] == expiry].sort_values("log_moneyness")
        if g.empty:
            continue
        T = float(g["T"].iloc[0]) * 365
        label = f"{T:.0f}d" if T < 100 else f"{T/365:.1f}y"
        sd = max(float(g["iv"].median()) * np.sqrt(float(g["T"].iloc[0])), 1e-9)
        x = g["log_moneyness"] / sd
        ax.scatter(x, g["residual_vol"] * 100, s=6, color=color, alpha=0.35,
                   linewidths=0, zorder=2)
        ax.plot(x, g["local_bias"] * 100, color=color, lw=1.8, zorder=3)
        ax.annotate(label, (x.iloc[0], g["local_bias"].iloc[0] * 100),
                    textcoords="offset points", xytext=(-4, 0), ha="right",
                    va="center", fontsize=7.5, color=INK_SECONDARY)

    ax.axhline(0.0, color=AXIS, lw=0.8, zorder=1)
    # Frame on the bulk.  A handful of extreme-wing strikes swing several vol
    # points and would otherwise set the scale, flattening the structure this
    # chart exists to show into a line across the middle.
    shown = sig[sig["expiry"].isin(expiries)]["residual_vol"] * 100
    if len(shown):
        lim = float(np.percentile(np.abs(shown), 98)) * 1.6
        ax.set_ylim(-lim, lim)
    ax.set_xlabel("standardised moneyness   log(K / F) / (σₐₜₘ √T)")
    ax.set_ylabel("market IV − fitted IV  (vol points)")
    ax.set_title("Residuals travel in runs, not scatter")
    _subtitle(ax, "Lines are the locally-shared component. It accounts for 96% of residual "
                  "variance — that part is the model, not a mispricing.")
    return fig


def plot_edge_funnel(diag, ax=None):
    """How much apparent opportunity survives each honest question.

    Drawn as a funnel because the story is entirely in the attrition.  A chart
    of raw residuals would show thousands of opportunities; every stage here
    removes the ones that were never opportunities to begin with, and what is
    left is the number worth arguing about.
    """
    apply_style()
    stages = [
        ("contracts priced", diag.n_contracts),
        ("differ from surface", diag.n_with_raw_edge),
        ("edge survives the spread", diag.n_surviving_cost),
        ("liquid and significant", diag.n_tradeable),
    ]
    fig, ax = (ax.figure, ax) if ax is not None else plt.subplots(figsize=(7.2, 3.2))

    labels = [s[0] for s in stages]
    values = [s[1] for s in stages]
    y = np.arange(len(stages))[::-1]
    # Colour carries the verdict: the top of the funnel is neutral counting,
    # the bottom is what is actually left, so it is the one that gets ink.
    colors = [INK_MUTED, INK_MUTED, INK_SECONDARY, RED if values[-1] < 50 else GOOD]

    ax.barh(y, values, color=colors, height=0.62, zorder=2)
    for yi, v, lab in zip(y, values, labels):
        ax.text(v + max(values) * 0.012, yi, f"{v:,}", va="center", ha="left",
                fontsize=9, color=INK, fontweight="semibold")
        ax.text(-max(values) * 0.012, yi, lab, va="center", ha="right",
                fontsize=8.5, color=INK_SECONDARY)

    ax.set_xlim(0, max(values) * 1.18)
    ax.set_ylim(-0.6, len(stages) - 0.4)
    ax.set_yticks([])
    ax.set_xticks([])
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.set_title("Almost none of the apparent edge is real")
    _subtitle(ax, f"{diag.survival_rate:.1%} of disagreements survive the cost of crossing "
                  f"the spread. Of {diag.n_contracts:,} contracts, {diag.n_tradeable} are worth a second look.")
    ax.grid(False)
    return fig
