"""Gamma exposure (GEX): how many dollars dealers must trade when SPY moves 1%.

A dealer who hedges an option has to buy or sell stock as its delta changes,
and gamma is how fast that happens.  Added over every open contract, with
gamma per share and a contract worth 100 shares:

    exposure = sign * gamma * open_interest * 100 * S * (1% of S)

Negative means dealers sell as SPY falls and buy as it rises, which pushes in
the direction of the move.  Positive means the reverse.

THE SIGN IS AN ASSUMPTION
-------------------------
No public data says who holds each contract.  The usual convention, used here,
is that customers sell calls and buy puts, so dealers are long every call (+1)
and short every put (-1).  `call_share` scales the calls, because the answer
depends on it: the flip rises as dealers hold fewer of the calls.

FOUR WAYS TO GET A WRONG NUMBER THAT LOOKS RIGHT
------------------------------------------------
  * Using the prepared IV table.  It keeps one side of each strike and drops
    the nearest expiries, which is right for a surface and loses more than
    half the open interest here.  This reads the whole chain.
  * Counting expired options.  An evening snapshot still lists that day's
    expiry, with a gamma.
  * Timing from an after-hours snapshot.  The quotes froze at the close, so
    time runs from the close.  Six hours is a quarter of a next-day option.
  * Dropping the next-day expiry because it has no parity forward.  It is a
    large share of all gamma, so its forward is carried from spot instead.

One chain gives one evening's levels.  Nothing here says they predict prices.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..data.calendar import NY, expiry_instant, year_fraction
from ..pricing.black_scholes import black_greeks
from .forward import imply_forward_curve

__all__ = ["GammaExposure", "gamma_exposure"]


@dataclass(frozen=True)
class GammaExposure:
    """Dollar exposures are per 1% move in the underlying."""

    spot: float
    net: float
    flip: float               # level where net crosses zero; nan if it never does
    call_wall: float          # strike with the most call exposure
    put_wall: float           # strike with the most put exposure
    by_strike: pd.DataFrame   # columns call, put
    by_expiry: pd.Series      # call plus put exposure, both counted as positive
    profile: pd.Series        # net exposure if the underlying were at each level
    oi_used: float
    oi_dropped: float         # open interest with no volatility on either side


def _live_contracts(snapshot) -> tuple[pd.DataFrame, float]:
    """Open contracts that had not expired when the quotes were made."""
    # New York first: at 22:31 there, the UTC date is already tomorrow.
    # shortcut: a weekend snapshot is timed from Saturday or Sunday 16:00, fix if one is ever used
    close = expiry_instant(snapshot.snapshot_ts.tz_convert(NY))
    priced_at = min(snapshot.snapshot_ts, close)

    q = snapshot.quotes
    q = q[(q["open_interest"] > 0) & (q["expiry"].map(expiry_instant) > priced_at)].copy()
    q["T"] = year_fraction(priced_at, q["expiry"])
    either_side = q.groupby(["expiry", "strike"])["cboe_iv"].transform("max")
    q["iv"] = q["cboe_iv"].fillna(either_side)
    missing = q["iv"].isna()
    return q[~missing], float(q.loc[missing, "open_interest"].sum())


def gamma_exposure(snapshot, curve, forwards: pd.DataFrame | None = None,
                   call_share: float = 1.0) -> GammaExposure:
    """Exposure by strike, the net total, the flip level and the walls.

    `call_share` is the part of each call's open interest that dealers are net
    long.  1.0 is the usual convention.
    """
    if forwards is None:
        forwards = imply_forward_curve(snapshot, curve)
    spot = float(forwards["spot_used"].iloc[0])

    q, oi_dropped = _live_contracts(snapshot)
    T, K, iv = (q[c].to_numpy(float) for c in ("T", "strike", "iv"))
    is_call = q["is_call"].to_numpy(bool)
    df = curve.discount(T)
    carry = q["expiry"].map(forwards["forward"]).to_numpy(float) / spot
    carry = np.where(np.isfinite(carry), carry, 1.0 / df)
    signed_oi = np.where(is_call, call_share, -1.0) * q["open_interest"].to_numpy(float)

    def exposure(level: float) -> np.ndarray:
        # Each contract keeps its own vol as spot moves.  100 shares * 1% = 1.
        gamma = black_greeks(level * carry, K, T, iv, df, is_call, spot=level).gamma
        return signed_oi * gamma * level**2

    here = exposure(spot)
    by_strike = pd.DataFrame({
        "call": pd.Series(np.where(is_call, here, 0.0)).groupby(K).sum(),
        "put": pd.Series(np.where(is_call, 0.0, here)).groupby(K).sum(),
    }).rename_axis("strike")

    levels = np.arange(np.ceil(0.85 * spot), 1.15 * spot)
    net = np.array([exposure(x).sum() for x in levels])
    i = np.flatnonzero(np.diff(np.sign(net)))
    crossings = levels[i] - net[i] * np.diff(levels)[i] / np.diff(net)[i]
    flip = float(min(crossings, key=lambda x: abs(x - spot))) if len(crossings) else float("nan")

    return GammaExposure(
        spot=spot, net=float(here.sum()), flip=flip,
        call_wall=float(by_strike["call"].idxmax()), put_wall=float(by_strike["put"].idxmin()),
        by_strike=by_strike,
        by_expiry=pd.Series(np.abs(here)).groupby(q["expiry"].to_numpy()).sum(),
        profile=pd.Series(net, index=levels),
        oi_used=float(q["open_interest"].sum()), oi_dropped=oi_dropped,
    )
