"""Charts for the implied-volatility surface.

Each function answers one question.  The question is in the title of the
chart, and the subtitle says what the reader should take away -- a chart whose
title is "IV vs Strike" makes the reader do work the author should have done.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

from .style import (
    AXIS,
    SURFACE,
    BLUE,
    DIVERGING,
    GOOD,
    GRID,
    INK,
    INK_MUTED,
    INK_SECONDARY,
    ORANGE,
    RED,
    SEQUENTIAL,
    apply_style,
    ordinal_colors,
)

__all__ = [
    "plot_smiles",
    "plot_term_structure",
    "plot_surface_heatmap",
    "plot_surface_3d",
    "plot_fit_residuals",
    "plot_call_put_consistency",
    "plot_gamma_exposure",
]


def _subtitle(ax, text):
    """Put the takeaway under the title, in secondary ink.

    Re-sets the title with padding as a side effect: the subtitle sits in the
    same space matplotlib reserves for the title alone, so without this the
    two overlap and both become unreadable.  Doing it here rather than at each
    call site means a chart cannot acquire a subtitle and forget the pad.

    The `loc` round-trip is load-bearing.  An Axes keeps three separate title
    objects -- left, centre and right -- and bare get_title() reads the CENTRE
    one.  This style sets axes.titlelocation to "left", so set_title writes
    left while get_title reads centre: fetching without the loc returns an
    empty string and writing it back silently deletes the title.
    """
    loc = plt.rcParams.get("axes.titlelocation", "center")
    ax.set_title(ax.get_title(loc=loc), loc=loc, pad=18)
    ax.text(0.0, 1.015, text, transform=ax.transAxes, fontsize=8,
            color=INK_SECONDARY, ha="left", va="bottom")


def _support(table):
    """Quoted log-moneyness range per expiry, keyed by T.

    Used to blank out the regions of the surface where nothing is listed.  A
    fitted SVI slice will happily return a number at any k, but past the last
    quoted strike that number is a straight line drawn into the dark -- see
    fit_svi_surface, where comparing against exactly that extrapolation once
    destroyed the fit.  Painting it in a heatmap is the same mistake in a form
    the reader cannot detect.
    """
    if table is None:
        return None
    g = table.groupby("T")["log_moneyness"].agg(["min", "max"])
    return {float(T): (float(r["min"]), float(r["max"])) for T, r in g.iterrows()}


def _mask_outside_support(Z, kk, Ts, support):
    """NaN out every (T, k) cell with no quoted strike behind it."""
    if support is None:
        return Z
    Z = Z.copy()
    for i, T in enumerate(Ts):
        lo, hi = support.get(float(T), (-np.inf, np.inf))
        Z[i, (kk < lo) | (kk > hi)] = np.nan
    return Z


def plot_smiles(table, fits, expiries=None, n_show=6, ax=None, x="std"):
    """The volatility smile: IV against moneyness, market points vs SVI fit.

    Not strike on the x-axis: a $700 strike is far out of the money at one
    week and nearly at the money at two years, so strikes put the expiries on
    incomparable scales.  Log-moneyness log(K/F) fixes that much.

    It does not go far enough for THIS chart.  A 4-day smile spans about 0.05
    in log-moneyness and a 2.3-year smile spans 0.9 -- eighteen times wider --
    so a shared linear axis is set by the longest expiry and crushes every
    short one into a vertical sliver at the origin.  The reader can see the
    long-dated smile and nothing else.

    So the default here is STANDARDISED moneyness, k / (sigma_atm * sqrt(T)):
    log-moneyness measured in units of the move the market is actually pricing
    for that expiry.  One standard deviation means the same thing at every
    maturity, so the curves overlay, and the term structure of skew reads
    directly as the difference in their slopes -- which is the thing the chart
    exists to show.  It is the same yardstick the far-wing filter uses; see
    vsmm.surface.prep.

    Pass x="log" for the conventional log-moneyness view.
    """
    apply_style()
    if expiries is None:
        all_exp = sorted(table["expiry"].unique())
        idx = np.linspace(0, len(all_exp) - 1, min(n_show, len(all_exp))).round().astype(int)
        expiries = [all_exp[i] for i in dict.fromkeys(idx)]

    colors = ordinal_colors(len(expiries))
    fig, ax = (ax.figure, ax) if ax is not None else plt.subplots(figsize=(7.2, 4.6))

    for color, expiry in zip(colors, expiries):
        g = table[table["expiry"] == expiry].sort_values("log_moneyness")
        if g.empty:
            continue
        T = float(g["T"].iloc[0])
        days = T * 365
        label = f"{days:.0f}d" if days < 100 else f"{days/365:.1f}y"

        p = fits.get(expiry)
        # Scale factor for the x-axis.  Taken from the FITTED at-the-money vol
        # rather than the nearest quote, so the divisor does not jitter with
        # whichever strike happens to sit closest to the forward.
        sd = 1.0
        if x == "std":
            sd = (p.atm_vol if p is not None else float(g["iv"].median())) * np.sqrt(T)
            sd = max(sd, 1e-9)

        # Market observations: thin, semi-transparent, so the fitted line reads
        # on top of them rather than being buried.
        ax.scatter(g["log_moneyness"] / sd, g["iv"] * 100, s=5, color=color, alpha=0.45,
                   linewidths=0, zorder=2)
        if p is not None:
            kk = np.linspace(g["log_moneyness"].min(), g["log_moneyness"].max(), 300)
            ax.plot(kk / sd, p.iv(kk) * 100, color=color, lw=2.0, zorder=3, label=label,
                    solid_capstyle="round")
            # Direct label at the left end of each curve, so identity never
            # depends on matching a colour to a legend swatch.
            ax.annotate(label, (kk[0] / sd, p.iv(kk[0]) * 100), textcoords="offset points",
                        xytext=(-4, 0), ha="right", va="center", fontsize=7.5,
                        color=INK_SECONDARY)

    # Frame on where the quotes actually are, not on the last point in the
    # tail.  Deep wings span several times the width of the smile itself, so
    # an axis sized to include them compresses every curve into a sliver at
    # the origin -- the chart then technically contains the data and shows
    # none of it.  Percentile limits keep the region the reader came for.
    ax.axvline(0.0, color=AXIS, lw=0.8, ls=(0, (4, 3)), zorder=1)
    # Anchored at the TOP.  The smile bottoms out at the money by
    # construction, so the floor directly under this line is the one place a
    # curve is guaranteed to be; the ceiling there is the one place it is not.
    ax.annotate("at the money", (0, ax.get_ylim()[1]), textcoords="offset points",
                xytext=(4, -9), fontsize=7.5, color=INK_MUTED, va="top")
    ax.set_xlabel("standardised moneyness   log(K / F) / (\u03c3\u2090\u209c\u2098 \u221aT)"
                  if x == "std" else "log-moneyness   log(K / F)")
    ax.set_ylabel("implied volatility  (%)")
    ax.set_title("SPY volatility smile by expiry")
    _subtitle(ax, "Puts (left) are bid above calls at every maturity — the equity skew, "
                  "steepest at the front. Lines are SVI fits; dots are market mids."
                  if x == "std" else
                  "Puts (left) are bid above calls at every maturity — the equity skew. "
                  "Lines are SVI fits; dots are market mids.")
    # No legend.  Every curve is labelled where it ends, so a legend would ask
    # the reader to match six shades of one blue ramp to six swatches in order
    # to learn what the chart already says in place.
    return fig


def plot_term_structure(fits, ax=None):
    """ATM volatility and ATM skew against maturity, as small multiples.

    Two panels rather than one chart with two y-axes.  A dual-axis chart lets
    the author choose the apparent correlation by picking the scales, which is
    why it is never used here.
    """
    apply_style()
    rows = sorted(
        ({"T": p.T, "atm_vol": p.atm_vol, "atm_skew": p.atm_skew} for p in fits.values()),
        key=lambda r: r["T"],
    )
    df = pd.DataFrame(rows)

    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.6))

    a = axes[0]
    a.plot(df["T"], df["atm_vol"] * 100, color=BLUE, marker="o", ms=4, mew=0,
           lw=2.0, zorder=3)
    a.set_xlabel("years to expiry")
    a.set_ylabel("ATM implied volatility  (%)")
    a.set_title("Term structure of ATM volatility")
    _subtitle(a, "Upward sloping: the market pays more for long-dated variance.")
    a.set_xscale("log")
    a.set_xticks([0.01, 0.03, 0.1, 0.3, 1, 2])
    a.get_xaxis().set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))

    b = axes[1]
    b.plot(df["T"], df["atm_skew"], color=BLUE, marker="o", ms=4, mew=0, lw=2.0,
           zorder=3, label="fitted ATM skew")
    # A 1/sqrt(T) reference, scaled to the front point.  This is an
    # ANNOTATION, not a series: dashed and in muted ink, so it cannot be
    # mistaken for a second measurement.
    t = np.linspace(df["T"].min(), df["T"].max(), 200)
    ref = df["atm_skew"].iloc[0] * np.sqrt(df["T"].iloc[0] / t)
    b.plot(t, ref, color=INK_MUTED, lw=1.4, ls=(0, (4, 3)), zorder=2,
           label=r"$1/\sqrt{T}$ reference")
    b.set_xlabel("years to expiry")
    b.set_ylabel(r"ATM skew   $\partial\sigma / \partial\,\log(K/F)$")
    b.set_title("Skew decays with maturity")
    _subtitle(b, "Close to the 1/√T decay a stochastic-vol model predicts.")
    b.set_xscale("log")
    b.set_xticks([0.01, 0.03, 0.1, 0.3, 1, 2])
    b.get_xaxis().set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
    b.legend(loc="lower right")

    fig.tight_layout()
    return fig


def plot_surface_heatmap(fits, k_range=(-0.35, 0.25), ax=None, table=None):
    """The surface as a heatmap: the version you can actually read values off.

    Preferred over the 3D rendering for quantitative reading -- no occlusion,
    no perspective distortion, and a colour bar with real numbers.  The 3D plot
    is kept alongside for shape intuition, which it genuinely does better.
    """
    apply_style()
    Ts = np.array(sorted(p.T for p in fits.values()))
    by_T = {p.T: p for p in fits.values()}
    kk = np.linspace(*k_range, 200)
    Z = _mask_outside_support(np.array([by_T[T].iv(kk) * 100 for T in Ts]),
                              kk, Ts, _support(table))

    fig, ax = (ax.figure, ax) if ax is not None else plt.subplots(figsize=(7.6, 4.4))
    cmap = plt.get_cmap(SEQUENTIAL).copy()
    cmap.set_bad(SURFACE)   # unquoted region reads as blank page, not as data
    mesh = ax.pcolormesh(kk, Ts, np.ma.masked_invalid(Z), cmap=cmap,
                         shading="gouraud", rasterized=True)
    cb = fig.colorbar(mesh, ax=ax, pad=0.02)
    cb.set_label("implied volatility  (%)", color=INK_SECONDARY, fontsize=9)
    cb.ax.tick_params(colors=INK_MUTED, labelsize=8)
    cb.outline.set_visible(False)

    # Contour lines give the eye exact iso-vol levels the colour alone cannot.
    cs = ax.contour(kk, Ts, Z, levels=8, colors="white", linewidths=0.6, alpha=0.55)
    ax.clabel(cs, inline=True, fontsize=6.5, fmt="%.0f")

    ax.axvline(0.0, color="white", lw=0.9, ls=(0, (4, 3)), alpha=0.8)
    ax.set_yscale("log")
    ax.set_yticks([0.01, 0.03, 0.1, 0.3, 1, 2])
    ax.get_yaxis().set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xlabel("log-moneyness   log(K / F)")
    ax.set_ylabel("years to expiry")
    ax.set_title("SPY implied volatility surface")
    _subtitle(ax, "Dark = high vol; short-dated downside is the most expensive corner. "
                  "Blank = no strike listed there, so nothing is drawn.")
    ax.grid(False)
    return fig


def plot_surface_3d(fits, k_range=(-0.35, 0.25), table=None):
    """The surface in 3D -- for shape intuition only.

    Deliberately secondary to the heatmap.  3D surfaces occlude data, distort
    comparison by perspective, and make it impossible to read a value; what
    they do well is show the reader the SHAPE of the object in one glance,
    which is worth one figure.
    """
    apply_style()
    Ts = np.array(sorted(p.T for p in fits.values()))
    by_T = {p.T: p for p in fits.values()}
    kk = np.linspace(*k_range, 120)
    Kg, Tg = np.meshgrid(kk, Ts)
    Z = _mask_outside_support(np.array([by_T[T].iv(kk) * 100 for T in Ts]),
                              kk, Ts, _support(table))

    fig = plt.figure(figsize=(7.4, 5.0))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot_surface(Kg, Tg, Z, cmap=SEQUENTIAL, linewidth=0.2, antialiased=True,
                    rstride=1, cstride=2, edgecolor="white", alpha=0.97)
    ax.set_xlabel("log-moneyness", labelpad=8, color=INK_SECONDARY, fontsize=9)
    ax.set_ylabel("years to expiry", labelpad=8, color=INK_SECONDARY, fontsize=9)
    ax.set_zlabel("implied vol (%)", labelpad=6, color=INK_SECONDARY, fontsize=9)
    ax.set_title("SPY implied volatility surface", loc="left", color=INK)
    ax.view_init(elev=24, azim=-125)
    ax.set_box_aspect((1.5, 1.1, 0.7))
    for pane in (ax.xaxis, ax.yaxis, ax.zaxis):
        pane.pane.set_facecolor("#ffffff")
        pane.pane.set_edgecolor(GRID)
        pane._axinfo["grid"]["color"] = GRID
        pane._axinfo["grid"]["linewidth"] = 0.6
    ax.tick_params(colors=INK_MUTED, labelsize=7.5)
    return fig


def plot_fit_residuals(table, fits, ax=None):
    """Where the SVI fit misses, in vol points, signed.

    Diverging colour because the SIGN is the message: red means the market is
    above the fitted surface (relatively expensive), blue means below (cheap).
    This chart is the input to the relative-value layer, so structure in it --
    a whole expiry tinted one colour, or a systematic tilt across moneyness --
    is either a real dislocation or a fitting failure, and both are worth
    seeing before trading either.
    """
    apply_style()
    t = table.copy()
    t["fit_iv"] = [
        fits[e].iv(k) if e in fits else np.nan
        for e, k in zip(t["expiry"], t["log_moneyness"])
    ]
    t["resid"] = (t["iv"] - t["fit_iv"]) * 100

    fig, ax = (ax.figure, ax) if ax is not None else plt.subplots(figsize=(7.6, 4.4))
    lim = float(np.nanpercentile(np.abs(t["resid"]), 98))
    sc = ax.scatter(t["log_moneyness"], t["T"], c=t["resid"], cmap=DIVERGING,
                    vmin=-lim, vmax=lim, s=7, linewidths=0, rasterized=True)
    cb = fig.colorbar(sc, ax=ax, pad=0.02)
    cb.set_label("market IV − fitted IV   (vol points)", color=INK_SECONDARY, fontsize=9)
    cb.ax.tick_params(colors=INK_MUTED, labelsize=8)
    cb.outline.set_visible(False)

    ax.axvline(0.0, color=AXIS, lw=0.8, ls=(0, (4, 3)))
    ax.set_yscale("log")
    ax.set_yticks([0.01, 0.03, 0.1, 0.3, 1, 2])
    ax.get_yaxis().set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xlabel("log-moneyness   log(K / F)")
    ax.set_ylabel("years to expiry")
    ax.set_title("SVI fit residuals")
    rms = float(np.sqrt(np.nanmean(t["resid"] ** 2)))
    _subtitle(ax, f"RMS {rms:.2f} vol points. Red = rich vs the surface, blue = cheap. This is the raw relative-value signal.")
    return fig


def plot_call_put_consistency(consistency, ax=None):
    """Validation chart: does the call IV equal the put IV at each strike?

    With the correct forward it must, by put-call parity.  With a wrong
    forward the two split in OPPOSITE directions, producing a clean
    ANTISYMMETRIC tilt across moneyness -- which is exactly what a real skew
    looks like, and is the reason this chart exists.  A flat, symmetric,
    noise-shaped band is the pass condition.
    """
    apply_style()
    c = consistency.dropna(subset=["iv_diff"])
    c = c[(c["vega_call"] > 1.0) & (c["vega_put"] > 1.0)]

    fig, ax = (ax.figure, ax) if ax is not None else plt.subplots(figsize=(7.2, 4.0))
    short = c[c["T"] < 0.15]
    long = c[c["T"] >= 0.15]
    ax.scatter(short["log_moneyness"], short["iv_diff"] * 100, s=7, color=BLUE,
               alpha=0.5, linewidths=0, label="under 2 months")
    ax.scatter(long["log_moneyness"], long["iv_diff"] * 100, s=7, color=ORANGE,
               alpha=0.5, linewidths=0, label="over 2 months")
    ax.axhline(0.0, color=AXIS, lw=1.0)

    med = c["iv_diff"].median() * 100
    ax.axhline(med, color=GOOD, lw=1.4, ls=(0, (4, 3)), label=f"median {med:+.2f}")
    ax.set_xlabel("log-moneyness   log(K / F)")
    ax.set_ylabel("call IV − put IV   (vol points)")
    ax.set_title("Forward validation: call/put implied-vol agreement")
    _subtitle(ax, "Flat and centred on zero means the forward is right. A tilt across moneyness would mean a wrong forward faking a skew.")
    ax.legend(loc="upper right", ncols=3)
    return fig


def plot_gamma_exposure(gex, ax=None):
    """Where the open contracts would make dealers trade, strike by strike."""
    apply_style()
    near = gex.by_strike.loc[0.90 * gex.spot:1.10 * gex.spot] / 1e9

    fig, ax = (ax.figure, ax) if ax is not None else plt.subplots(figsize=(7.2, 4.0))
    ax.bar(near.index, near["call"], width=0.85, color=BLUE, label="calls")
    ax.bar(near.index, near["put"], width=0.85, color=ORANGE, label="puts")
    ax.axhline(0.0, color=AXIS, lw=0.8)

    top = near["call"].max() * 1.45
    ax.set_ylim(near["put"].min() * 1.08, top)
    ax.axvline(gex.spot, color=INK, lw=1.2)
    ax.text(gex.spot - 1.5, top, f"SPY {gex.spot:.0f}", ha="right", va="top", fontsize=8, color=INK)
    if np.isfinite(gex.flip):
        ax.axvline(gex.flip, color=INK_SECONDARY, lw=1.2, ls=(0, (4, 3)))
        ax.text(gex.flip + 1.5, top, f"flip {gex.flip:.0f}", ha="left", va="top",
                fontsize=8, color=INK_SECONDARY)
    ax.set_xlabel("strike")
    ax.set_ylabel("$ billions per 1% move")
    sign = "−" if gex.net < 0 else "+"
    ax.set_title(f"Net gamma exposure: {sign}\\${abs(gex.net) / 1e9:.1f} billion per 1% move")
    _subtitle(ax, "Assumes dealers are long every call and short every put, which no public data can confirm.")
    ax.legend(loc="lower right")
    return fig
