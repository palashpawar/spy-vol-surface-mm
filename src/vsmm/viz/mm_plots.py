"""Charts for the market-making simulator."""

from __future__ import annotations

import numpy as np
from matplotlib import pyplot as plt

from .style import AXIS, BLUE, GRID, INK, INK_SECONDARY, RED, apply_style
from .surface_plots import _subtitle

__all__ = ["plot_pnl_attribution", "plot_adverse_selection", "plot_inventory_path"]


def plot_pnl_attribution(attribution, ax=None):
    """Where a session's money came from, as a waterfall.

    A waterfall rather than a bar chart of components, because the reader's
    question is how the total was ARRIVED at, and the running balance answers
    it directly.  The residual is drawn like every other bar: it is the part
    a delta/gamma/vega/theta expansion does not describe, and hiding it inside
    the others would leave no way to see when the expansion stops being
    trustworthy.
    """
    apply_style()
    a = attribution
    steps = [
        ("spread captured", a.spread_capture),
        ("delta", a.delta),
        ("gamma", a.gamma),
        ("skew", a.skew),
        ("vega", a.vega),
        ("theta", a.theta),
        ("unexplained", a.residual),
        ("hedging cost", -a.hedge_cost),
    ]
    fig, ax = (ax.figure, ax) if ax is not None else plt.subplots(figsize=(7.6, 4.0))

    # Blue for gains, red for losses -- the same diverging pair this style
    # uses for every other signed quantity, rather than the reflexive
    # green/red of a P&L report.  The house rule exists partly so the sign
    # survives red-green colour blindness, and a waterfall is exactly the
    # chart where losing the sign loses everything.
    running = 0.0
    for i, (label, value) in enumerate(steps):
        color = BLUE if value >= 0 else RED
        ax.bar(i, value, bottom=running, color=color, width=0.62, zorder=3)
        if i < len(steps) - 1:
            ax.plot([i + 0.31, i + 0.69], [running + value] * 2, color=GRID, lw=0.9, zorder=2)
        running += value

    ax.bar(len(steps), running, color=INK, width=0.62, zorder=3)
    ax.axhline(0.0, color=AXIS, lw=0.9, zorder=1)

    labels = [s[0] for s in steps] + ["total"]
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("session P&L  ($)")
    ax.get_yaxis().set_major_formatter(
        plt.FuncFormatter(lambda v, _: f"{v/1000:,.0f}k" if abs(v) >= 1000 else f"{v:,.0f}"))
    ax.set_title("Where a market maker's session P&L comes from")
    _subtitle(ax, "Spread capture is the business. Everything after it is risk the "
                  "spread was charged for carrying.")
    return fig


def plot_adverse_selection(sweep, ax=None):
    """The cost of informed flow, and how far it can go before it wins.

    Plotted as the PAIRED cost against an otherwise identical session with no
    informed flow, because the level of any one session's P&L is mostly which
    way spot went -- common to both runs, and cancelling in the difference.
    The error bars are what is left after that cancellation.
    """
    apply_style()
    fig, ax = (ax.figure, ax) if ax is not None else plt.subplots(figsize=(7.2, 4.2))

    x = sweep["informed_fraction"].to_numpy() * 100
    y = sweep["cost_vs_no_information"].to_numpy()
    se = sweep["cost_se"].to_numpy()
    base = float(sweep["total_pnl"].iloc[0])

    ax.axhline(0.0, color=AXIS, lw=0.9, zorder=1)
    ax.fill_between(x, y - 1.96 * se, y + 1.96 * se, color=BLUE, alpha=0.15,
                    linewidth=0, zorder=2)
    ax.plot(x, y, color=BLUE, lw=2.0, zorder=4, marker="o", ms=4)

    # Where the cost would consume the whole no-information P&L.
    ax.axhline(-base, color=RED, lw=1.0, ls=(0, (4, 3)), zorder=3)
    ax.annotate("cost equals the entire\nno-information P&L", (x[-1], -base),
                textcoords="offset points", xytext=(-6, 8), ha="right",
                fontsize=7.5, color=RED)

    ax.set_xlabel("share of order flow that is informed  (%)")
    ax.set_ylabel("P&L vs an identical session with no informed flow  ($)")
    ax.get_yaxis().set_major_formatter(
        plt.FuncFormatter(lambda v, _: f"{v/1000:,.0f}k" if abs(v) >= 1000 else f"{v:,.0f}"))
    ax.set_title("What adverse selection costs")
    _subtitle(ax, "Paired against the same price paths, so the difference is information "
                  "rather than luck. Band is 95%.")
    return fig


def plot_inventory_path(path, ax=None):
    """Book vega and the delta hedge over the session.

    Two panels rather than two axes on one chart: they are in different units,
    and a dual axis would let the choice of scales imply a relationship
    between them that nobody has established.
    """
    apply_style()
    if ax is not None:
        fig, axes = ax.figure, [ax, ax]
    else:
        fig, axes = plt.subplots(2, 1, figsize=(7.2, 4.6), sharex=True,
                                 gridspec_kw={"height_ratios": [1.3, 1]})

    top, bottom = axes[0], axes[1]
    step = path["step"].to_numpy()

    top.axhline(0.0, color=AXIS, lw=0.8, zorder=1)
    top.plot(step, path["book_vega_pt"], color=BLUE, lw=1.4, zorder=3)
    top.fill_between(step, 0, path["book_vega_pt"], color=BLUE, alpha=0.12,
                     linewidth=0, zorder=2)
    top.set_ylabel("book vega\n($ per vol point)", fontsize=8.5)
    top.set_title("The book over one session")
    _subtitle(top, "Inventory is what a maker is paid to carry. The limits are what stop "
                   "it becoming a position.")

    bottom.axhline(0.0, color=AXIS, lw=0.8, zorder=1)
    bottom.plot(step, path["net_delta_pre_hedge"], color=INK_SECONDARY, lw=1.0, zorder=3)
    bottom.set_ylabel("net delta before\nhedging (shares)", fontsize=8.5)
    bottom.set_xlabel("minute of the session")

    for a in (top, bottom):
        a.get_yaxis().set_major_formatter(
            plt.FuncFormatter(lambda v, _: f"{v/1000:,.0f}k" if abs(v) >= 1000 else f"{v:,.0f}"))
    return fig
