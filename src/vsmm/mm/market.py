"""The world the market maker trades in: a spot path and a moving surface.

WHY THIS IS SIMULATED, AND WHAT THAT COSTS
------------------------------------------
The CBOE feed is a snapshot with no history (see vsmm.data.cboe).  There is no
way to ask it what happened in the next five minutes, so there is no way to
replay a real session.  Everything intraday here is generated.

That boundary is drawn deliberately and it is the single most important thing
to understand about this layer.  What is CALIBRATED to real data:

    the surface's level and shape         from the fitted SVI slices
    the spreads we compete against        from the quoted bid/ask
    the depth at each strike              from bid_size / ask_size
    the relative activity of contracts    from volume and open interest

What is ASSUMED, because no free snapshot source can supply it:

    how fast implied vol moves intraday   (vol_of_vol)
    how much realised vol differs
      from implied                        (realised_ratio)
    how vol responds to spot              (spot_vol_beta -- constrained by an
                                           observable regularity, see below)
    what fraction of flow is informed     (see vsmm.mm.flow)

Those four are the parameters that decide whether market making is
profitable, and none of them is measured here.  So the headline output of this
layer is not a P&L.  It is the BOUNDARY: the level of adverse selection at
which the spread stops covering its costs.  A single simulated P&L would be a
statement about the assumptions; the boundary is a statement about the book.

THE SURFACE MOVES AS ONE FACTOR
-------------------------------
Implied vol is shocked by a single multiplicative level factor applied to
total variance, so the whole surface breathes in and out and every slice keeps
its fitted shape.  This is a real simplification: in practice the level, the
skew and the term structure move somewhat separately, and a book that is flat
vega but long skew has risk this model cannot see.

It is the right simplification for THIS question.  Level is far and away the
dominant factor in index vol, and the thing being measured -- whether the
quoted spread covers adverse selection -- is driven by the level move that
follows a trade.  A three-factor surface would add machinery without changing
the answer, and would invite the reader to believe the skew dynamics were
calibrated, which they could not be.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["MarketConfig", "MarketState", "simulate_market_path"]

MINUTES_PER_SESSION = 390
TRADING_DAYS = 252.0


@dataclass(frozen=True)
class MarketConfig:
    """Dynamics of the simulated session.  Every field is an assumption."""

    n_steps: int = MINUTES_PER_SESSION
    realised_ratio: float = 1.0
        # realised vol as a multiple of ATM implied.  1.0 means the market is
        # priced fairly; below 1.0 a short-gamma book earns the difference,
        # above 1.0 it pays it.  This is the single biggest lever on a market
        # maker's P&L and it is an input here, not a finding.
    vol_of_vol: float = 0.60
        # annualised vol of the INDEPENDENT part of the level factor.  60% is
        # in the range usually quoted for index implied vol, but it is an
        # assumption.
    spot_vol_beta: float = -10.0
        # the leverage effect: relative change in the vol LEVEL per unit
        # relative move in spot.
        #
        # PINNED TO SOMETHING OBSERVABLE.  The level factor cannot be measured
        # from a snapshot, but its combination with the fitted skew can be
        # checked against a regularity that is not in dispute: index
        # FIXED-STRIKE implied vols are roughly sticky, drifting slightly up
        # when spot falls.  On this surface a 1% fall moves the average fitted
        # strike by -1.10 vol points through the skew slide alone, and the
        # value here is the one that offsets it to about +0.16 vol points at
        # the money.  It is chosen to reproduce a known fact about the market,
        # not to produce a preferred answer -- which matters, because this is
        # the parameter the whole result turns on (see
        # simulate_session's skew and vega lines, which are two halves of the
        # same spot move and very nearly cancel).
        #
        # Omitting this term is not a simplification, it is a sign error, and
        # it inverts the entire simulation.  The fitted surface is sticky in
        # moneyness, so a fall in spot slides every strike UP a downward-
        # sloping skew and implied vols mechanically FALL.  With no
        # compensating level move the model says spot down, vol down -- the
        # opposite of what index options do.  A maker short puts into a
        # sell-off then books a PROFIT on vega, informed flow becomes
        # harmless, and the simulated P&L IMPROVES as adverse selection rises.
        # That was observed, and this term is why.
    vol_mean_reversion: float = 8.0
        # per year.  Keeps the level from wandering off over a session.
    spot_drift: float = 0.0
        # zero by design: a market maker's P&L should not depend on a view.
    seed: int | None = None


@dataclass(frozen=True)
class MarketState:
    """One instant: where spot is, and where the vol level sits."""

    step: int
    t_years: float          # elapsed time, for theta
    spot: float
    vol_factor: float       # multiplies TOTAL VARIANCE, so iv scales as sqrt

    def iv_of(self, base_iv):
        """Apply the level shock to a fitted implied vol.

        The factor multiplies variance rather than vol so that a shock means
        the same thing at every maturity: total variance is the additive,
        comparable quantity, which is the same reason the SVI fit works in it.
        """
        return np.asarray(base_iv, dtype=float) * np.sqrt(self.vol_factor)


def simulate_market_path(spot0: float, atm_vol: float, config: MarketConfig | None = None):
    """Generate one session of spot and vol-level states.

    Spot follows a driftless geometric Brownian motion at the REALISED vol,
    which is `realised_ratio` times the at-the-money implied.  Separating the
    two is the whole point: an option book is priced off implied and hedged
    against realised, and the gap between them is where a gamma position makes
    or loses money.

    The vol factor is a mean-reverting log-normal process.  Mean reversion
    matters more than it might seem -- without it a single large shock early
    in the session leaves the book marked at a level it never returns from,
    and the resulting P&L is a statement about one draw rather than about the
    strategy.
    """
    cfg = config or MarketConfig()
    rng = np.random.default_rng(cfg.seed)

    dt = 1.0 / TRADING_DAYS / cfg.n_steps
    realised = atm_vol * cfg.realised_ratio

    states = [MarketState(0, 0.0, spot0, 1.0)]
    spot, log_factor = spot0, 0.0
    for step in range(1, cfg.n_steps + 1):
        z_spot, z_vol = rng.standard_normal(2)

        prev_spot = spot
        spot *= np.exp((cfg.spot_drift - 0.5 * realised**2) * dt
                       + realised * np.sqrt(dt) * z_spot)
        spot_return = spot / prev_spot - 1.0

        # Ornstein-Uhlenbeck in logs, so the factor stays positive, plus the
        # leverage term.  The factor multiplies VARIANCE and vol is its square
        # root, so a relative vol response of `spot_vol_beta` needs twice that
        # in log-variance -- hence the 2.
        log_factor += (-cfg.vol_mean_reversion * log_factor * dt
                       + 2.0 * cfg.spot_vol_beta * spot_return
                       + cfg.vol_of_vol * np.sqrt(dt) * z_vol)

        states.append(MarketState(step, step * dt, float(spot), float(np.exp(log_factor))))
    return states


def realised_vol_of(states) -> float:
    """Annualised realised vol of a generated path.

    Used to confirm the path delivers the realised vol it was asked for, which
    is the assumption the gamma P&L rests on entirely.
    """
    spots = np.array([s.spot for s in states])
    rets = np.diff(np.log(spots))
    dt = states[1].t_years - states[0].t_years
    return float(np.std(rets, ddof=1) / np.sqrt(dt))
