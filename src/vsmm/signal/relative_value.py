"""Turning surface residuals into a rich/cheap signal, and refusing to
overstate what one snapshot can prove.

A residual is not an edge.  The distance between a quote and the fitted
surface is the starting point, and almost everything that matters happens
after it:

  * you have to CROSS THE SPREAD to trade.  An edge of 0.4 vol points on a
    contract quoted 1.2 vol points wide is not an edge, it is a rounding
    error inside the cost of expressing it.
  * the residual has to be LARGE RELATIVE TO WHAT THE QUOTE PINS DOWN.  A
    contract the market quotes 3 vol points wide has not told you its vol to
    better than 3 vol points, so a 1-point residual there is silence, not
    disagreement.
  * the residual has to be ABOUT THE CONTRACT, not about the model.  This is
    the one people skip, and it is the one that matters most.  SVI has five
    parameters per expiry.  Where the true smile has a shape those five cannot
    take, every strike in that region is missed in the SAME DIRECTION, and the
    resulting run of same-signed residuals looks exactly like a cluster of
    mispriced contracts.  It is not.  It is the model, and trading it means
    systematically buying whatever SVI underfits.

So the signal here is not the residual.  It is the residual, divided by what
the quote actually pins down, net of the cost of crossing, and with the
locally-shared component removed.

WHAT ONE SNAPSHOT CANNOT DO
---------------------------
It cannot tell you whether the signal PREDICTS anything.  Predictiveness is a
statement about what happens next, and this data has no next: the CBOE feed is
a snapshot with no history (see vsmm.data.cboe).  No amount of cleverness here
substitutes for a time series, and a "backtest" built by re-fitting the same
snapshot would measure nothing but its own arithmetic.

What a single cross-section CAN establish, and what this module reports:

  * how much apparent edge survives the spread                (a cost question)
  * whether what survives is concentrated in contracts nobody
    trades                                                 (a liquidity question)
  * whether residuals are independent across strikes or move
    together in runs                                          (a model question)
  * whether the signal is stable under reasonable changes to
    the fit                                                  (a robustness question)

Those four are enough to decide whether a signal is worth carrying forward to
a market-making simulator.  They are not enough to call it profitable, and
this module does not.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

__all__ = [
    "SignalConfig",
    "SignalDiagnostics",
    "compute_signal",
    "diagnose_signal",
    "signal_stability",
]


@dataclass(frozen=True)
class SignalConfig:
    """What counts as a tradeable disagreement."""

    min_vega: float = 5.0           # below this, a vol view is not expressible
    min_open_interest: float = 100  # a contract nobody holds cannot be exited
    max_iv_spread: float = 0.05     # 5 vol points wide: the quote says nothing
    cost_fraction: float = 0.5      # you pay half the spread to cross, in vol
    min_abs_z: float = 2.0          # residual must clear the quote's own noise
    detrend_window: int = 5         # strikes, for removing the local model bias


@dataclass
class SignalDiagnostics:
    """The four questions above, answered in numbers."""

    n_contracts: int = 0
    n_with_raw_edge: int = 0
    n_surviving_cost: int = 0
    n_tradeable: int = 0
    median_abs_residual_vol: float = np.nan
    median_iv_spread: float = np.nan
    median_abs_edge_after_cost: float = np.nan
    frac_edge_in_illiquid: float = np.nan
    run_length_observed: float = np.nan
    run_length_if_independent: float = np.nan
    notes: list = field(default_factory=list)

    @property
    def survival_rate(self) -> float:
        return self.n_surviving_cost / self.n_with_raw_edge if self.n_with_raw_edge else 0.0

    def __repr__(self):
        return (
            f"SignalDiagnostics({self.n_contracts:,} contracts; "
            f"raw edge {self.n_with_raw_edge:,} -> survives cost {self.n_surviving_cost:,} "
            f"({self.survival_rate:.1%}) -> tradeable {self.n_tradeable:,}; "
            f"median |resid| {self.median_abs_residual_vol*100:.3f} vs median quote width "
            f"{self.median_iv_spread*100:.3f} vol pts; "
            f"residual runs {self.run_length_observed:.2f} vs {self.run_length_if_independent:.2f} "
            f"if independent)"
        )


def _local_component(k, resid, window):
    """The part of the residual shared with neighbouring strikes.

    A centred rolling median over strikes, ordered by log-moneyness.  Median
    rather than mean so that one genuinely odd contract does not drag the
    baseline it is supposed to be measured against -- which would be the
    signal quietly erasing itself.

    What is removed here is model error.  Five SVI parameters cannot reproduce
    every shape a real smile takes, and where they fall short they fall short
    smoothly, across a whole neighbourhood of strikes at once.  A single
    contract out of line with its immediate neighbours is a different claim
    entirely, and it is the only one this module is willing to make.
    """
    order = np.argsort(k)
    out = np.empty_like(resid)
    s = pd.Series(resid[order])
    smooth = s.rolling(window, center=True, min_periods=2).median().to_numpy()
    out[order] = smooth
    return out


def compute_signal(table, fits, config: SignalConfig | None = None) -> pd.DataFrame:
    """Score every contract against the fitted surface.

    Returns the input table with these columns added:

        fitted_iv          the surface's vol at this strike
        residual_vol       market iv - fitted iv, in vol (not vol points)
        local_bias         the residual shared with neighbouring strikes
        idio_vol           residual minus local_bias: the contract's own
                           disagreement, which is the only part worth trading
        z                  idio_vol / (iv_spread / 2), i.e. the disagreement
                           measured in units of what the quote pins down
        cost_vol           the vol cost of crossing the spread
        edge_after_cost    signed edge left after paying that cost, 0 if none
        tradeable          passes every liquidity and size gate

    Sign convention: POSITIVE means the market IV is above the surface, i.e.
    the contract is RICH and the trade is to sell it.
    """
    cfg = config or SignalConfig()
    out = []

    for expiry, grp in table.groupby("expiry", sort=True):
        p = fits.get(expiry)
        if p is None:
            continue
        g = grp.copy()
        k = g["log_moneyness"].to_numpy(float)

        g["fitted_iv"] = p.iv(k)
        g["residual_vol"] = g["iv"] - g["fitted_iv"]
        g["local_bias"] = _local_component(k, g["residual_vol"].to_numpy(float),
                                           cfg.detrend_window)
        g["idio_vol"] = g["residual_vol"] - g["local_bias"]
        out.append(g)

    if not out:
        return pd.DataFrame()

    sig = pd.concat(out, ignore_index=True)

    # What the quote pins down.  Half the bid-ask width in vol terms is the
    # market's own statement of how precisely it knows this contract's vol;
    # a residual smaller than that is inside the noise.
    half_width = np.maximum(sig["iv_spread"] / 2.0, 1e-4)
    sig["z"] = sig["idio_vol"] / half_width

    # And the cost of acting.  You lift the offer or hit the bid, so you give
    # up the half-spread -- the same quantity, now as a cost rather than an
    # error bar.  Charging it in VOL terms keeps the whole signal in one unit.
    sig["cost_vol"] = cfg.cost_fraction * sig["iv_spread"]
    raw = sig["idio_vol"].abs() - sig["cost_vol"]
    sig["edge_after_cost"] = np.sign(sig["idio_vol"]) * np.maximum(raw, 0.0)

    sig["tradeable"] = (
        (sig["edge_after_cost"].abs() > 0)
        & (sig["z"].abs() >= cfg.min_abs_z)
        & (sig["vega"] >= cfg.min_vega)
        & (sig["open_interest"] >= cfg.min_open_interest)
        & (sig["iv_spread"] <= cfg.max_iv_spread)
    )
    return sig


def diagnose_signal(sig, config: SignalConfig | None = None) -> SignalDiagnostics:
    """Answer the four questions this module claims it can answer."""
    cfg = config or SignalConfig()
    d = SignalDiagnostics()
    if sig.empty:
        return d

    d.n_contracts = len(sig)
    d.median_abs_residual_vol = float(sig["residual_vol"].abs().median())
    d.median_iv_spread = float(sig["iv_spread"].median())

    has_raw = sig["idio_vol"].abs() > 0
    d.n_with_raw_edge = int(has_raw.sum())
    survives = sig["edge_after_cost"].abs() > 0
    d.n_surviving_cost = int(survives.sum())
    d.n_tradeable = int(sig["tradeable"].sum())
    d.median_abs_edge_after_cost = (
        float(sig.loc[survives, "edge_after_cost"].abs().median()) if survives.any() else 0.0
    )

    # Is what survives concentrated in contracts nobody trades?  If the edge
    # lives where there is no open interest, it is not an opportunity, it is
    # the reason those quotes are loose in the first place.
    if survives.any():
        illiquid = sig["open_interest"] < cfg.min_open_interest
        d.frac_edge_in_illiquid = float((survives & illiquid).sum() / survives.sum())

    # Are residuals independent across strikes?  Count runs of same sign
    # within each expiry.  Under independence the mean run length is 2; much
    # longer means the residual is a property of the neighbourhood -- the
    # model missing a shape -- rather than of the contract.
    runs, signs = [], 0
    for _, g in sig.groupby("expiry"):
        s = np.sign(g.sort_values("log_moneyness")["residual_vol"].to_numpy())
        s = s[s != 0]
        if len(s) < 2:
            continue
        n_runs = 1 + int((np.diff(s) != 0).sum())
        runs.append(len(s) / n_runs)
        signs += len(s)
    d.run_length_observed = float(np.mean(runs)) if runs else np.nan
    d.run_length_if_independent = 2.0
    return d


def signal_stability(table, fits_a, fits_b, config: SignalConfig | None = None) -> pd.DataFrame:
    """Compare the signal under two different fits of the same data.

    The question is whether a contract called rich stays rich when the surface
    is fitted slightly differently.  A signal that flips sign under a
    defensible change of weighting was never measuring the contract; it was
    measuring an arbitrary choice made upstream, and it will flip again
    tomorrow for reasons nobody can see.

    Returns one row per contract with both scores and whether they agree.
    """
    cfg = config or SignalConfig()
    a = compute_signal(table, fits_a, cfg)
    b = compute_signal(table, fits_b, cfg)
    keys = ["expiry", "strike"]
    m = a[keys + ["idio_vol", "z", "tradeable"]].merge(
        b[keys + ["idio_vol", "z", "tradeable"]], on=keys, suffixes=("_a", "_b")
    )
    m["same_sign"] = np.sign(m["idio_vol_a"]) == np.sign(m["idio_vol_b"])
    m["both_tradeable"] = m["tradeable_a"] & m["tradeable_b"]
    return m
