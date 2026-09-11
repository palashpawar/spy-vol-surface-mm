"""Order flow, fills, and the reason market making is not free money.

ADVERSE SELECTION IS THE WHOLE PROBLEM
--------------------------------------
Quote a two-sided market and you are paid the spread on every trade.  If that
were the end of it, a maker would simply quote everything and count the money.
It is not the end of it, because the people who choose to trade with you are
not a random sample.  Some of them know something, and the ones who know
something trade in the direction that is about to be right.

So a maker's P&L is a race between two quantities:

    spread earned          proportional to how much you trade
    adverse selection      proportional to how much you trade, TIMES the
                           fraction of that flow that is informed, TIMES how
                           far the market moves after they hit you

Widening the spread raises the first and lowers the volume that drives both.
The equilibrium is not obvious, it is not stable, and it is the thing this
module exists to let you measure.

HOW INFORMED FLOW IS MODELLED HERE
----------------------------------
A fraction of arrivals are informed, and an informed order is simply one that
is on the right side: it buys the contract if that contract will be worth more
at the end of the information horizon THAN ITS OWN DECAY IMPLIES, and sells it
if it will be worth less.  Uninformed orders are a coin flip.

Measuring against decay rather than against today's price is not a detail.
Over half an hour theta dominates an option's price change, so "will be worth
more later" is false for almost every contract almost always; an informed
trader defined that way simply sells everything, the maker ends up long the
entire board, and -- as observed before this was fixed -- the simulated P&L
IMPROVES with more informed flow.  Theta is not information.  Everybody knows
what the clock does.

Defining it on the CONTRACT's value rather than on the vol level is the second
thing this had to get right.  An earlier version made informed traders right
about the vol level only, and the measured adverse selection came out as noise
-- positive as often as negative.  The reason is worth keeping: over half an
hour an index option's price is moved roughly three and a half times more by
spot than by the level of implied vol, so a trader who knows only the level
knows the smaller half of what determines their P&L.  Their information was
real and was being measured through a much larger source of variance.

Being right about the contract subsumes both, needs no assumption about which
kind of information it is, and is what "informed" means to the maker on the
other side, who does not care why they were run over.

This uses the future, deliberately and legitimately.  The path was generated
first, so "what the informed trader knows" is available; nothing here is
claiming to predict a real market.  The alternative -- drawing informed flow
without reference to the subsequent move -- would produce trades labelled
informed that cost nothing, which is not adverse selection, it is bookkeeping.

The parameter that matters is `informed_fraction`, and it is NOT calibrated.
No snapshot can reveal it.  Treat the simulator's output as a function of this
number rather than as a number, and read vsmm.mm.simulator.adverse_selection_
breakeven, which solves for the level at which the strategy stops working.

WINNING THE TRADE
-----------------
Quoting a good price is necessary and not sufficient -- you also have to be
there first.  A maker strictly inside the current market takes the trade; one
matching the best price shares it in proportion to displayed size, which is
what `bid_size`/`ask_size` from the CBOE feed are carried through the whole
pipeline for.  A maker quoting worse than the market gets nothing, which is
the case people forget when they model fills as certain.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["FlowConfig", "Fill", "sample_step_flow"]


@dataclass(frozen=True)
class FlowConfig:
    """Order arrival and information.  `informed_fraction` is an assumption."""

    daily_trades_scale: float = 0.25
        # fraction of each contract's observed daily volume that arrives as
        # separate marketable orders during the simulated session.  Volume
        # counts contracts, not trades, so this is a crude divisor and is
        # meant to be: what it fixes is the RELATIVE activity across strikes,
        # which is calibrated, not the absolute rate, which is not.
    informed_fraction: float = 0.15
    information_horizon: int = 30
        # minutes ahead that an informed order is right about.  This has to
        # match the horizon the markout is measured over, and the reason is
        # not bookkeeping.  An informed trader who knows only the next SIXTY
        # SECONDS, marked out over thirty minutes, is being measured through
        # twenty-nine minutes of noise: the adverse selection is real but
        # invisible, and the measured markout difference comes out positive
        # about as often as negative.  Informed flow in a real market is not
        # a one-minute signal either.
    mean_trade_size: float = 5.0
    size_dispersion: float = 1.0        # lognormal sigma of trade size
    tick_tolerance: float = 0.005
        # dollars within which two quotes count as the same price, and so
        # share the queue rather than one strictly winning.


@dataclass(frozen=True)
class Fill:
    """One trade, from the MAKER's point of view.

    `signed_size` is positive when the maker BOUGHT (customer sold to us).
    `edge_vol` is how far from fair we transacted, in vol points, and is
    always positive on a fill we wanted -- it is the gross compensation before
    any of it is given back.
    """

    idx: int
    signed_size: float
    price: float
    fair_price: float
    edge_vol: float
    informed: bool


def _fill_probability(our_price, market_price, our_size, market_size, side, tol):
    """Chance of winning the trade at a quoted price.

    side = +1 when we are the one SELLING to the customer (our ask competes
    against the market's ask, and lower wins); -1 when we are buying.
    """
    if not np.isfinite(our_price):
        return 0.0
    better = (market_price - our_price) if side > 0 else (our_price - market_price)
    if better > tol:
        return 1.0                                   # strictly inside: alone
    if better < -tol:
        return 0.0                                   # outside: never reached
    total = our_size + max(market_size, 0.0)         # at the same price: queue
    return our_size / total if total > 0 else 0.0


def sample_step_flow(universe, quotes, fair_prices, market_quotes, future_fair_prices,
                     rng, config: FlowConfig | None = None):
    """Sample one step's trades against our quotes.

    Parameters
    ----------
    universe : DataFrame with one row per quoted contract, carrying
        `volume`, `bid`, `ask`, `bid_size`, `ask_size`, `vega`
    quotes : (bid_price, ask_price, quote_size) arrays, our side of the market
    fair_prices : our surface's value for each contract
    market_quotes : (bid_price, ask_price) everyone else is showing RIGHT NOW.
        Re-derived each step from the current fair value and the persistent
        quoted width, not carried over from the snapshot: a competitor whose
        prices are frozen while ours move is not a competitor, and an earlier
        version of this traded thousands of times a day against exactly that
        artefact.
    future_fair_prices : (actual, carry_only) fair values at the end of the
        information horizon.  `carry_only` is the same instant with spot and
        the vol level unchanged, so the difference between them is the part of
        the move that was not already knowable.  Informed orders buy what beats
        its own decay and sell what does not.  This is the only place the
        future is used, and it is legitimate because the path was generated
        before any of it.

    Returns a list of Fill.
    """
    cfg = config or FlowConfig()
    bid_px, ask_px, quote_size = quotes
    mkt_bid_px, mkt_ask_px = market_quotes

    n_steps_scale = universe["_arrival_rate"].to_numpy(float)
    n_orders = rng.poisson(n_steps_scale)

    fills = []
    for i in np.flatnonzero(n_orders):
        for _ in range(int(n_orders[i])):
            # Every draw is taken unconditionally, even when it is not used.
            # This is common random numbers, and it is what makes two runs at
            # different `informed_fraction` comparable: drawing the direction
            # only in the uninformed branch consumes a different number of
            # values per order, so the two runs desynchronise after the first
            # informed trade and end up on unrelated paths.  The difference
            # between them is then dominated by that, not by information --
            # measured, it put a $50,000 standard deviation on a $20,000
            # effect and made the sweep unreadable.
            u_informed = rng.random()
            u_direction = rng.random()
            u_fill = rng.random()
            size = float(np.clip(
                rng.lognormal(np.log(cfg.mean_trade_size), cfg.size_dispersion),
                1.0, 250.0))

            informed = u_informed < cfg.informed_fraction
            if informed:
                actual, carry_only = future_fair_prices
                customer_buys = bool(actual[i] > carry_only[i])
            else:
                customer_buys = u_direction < 0.5

            if customer_buys:
                p = _fill_probability(ask_px[i], float(mkt_ask_px[i]),
                                      quote_size, float(universe["ask_size"].iat[i]),
                                      +1, cfg.tick_tolerance)
                if u_fill >= p:
                    continue
                traded = min(size, quote_size)
                price = float(ask_px[i])
                signed = -traded                      # we sold
            else:
                p = _fill_probability(bid_px[i], float(mkt_bid_px[i]),
                                      quote_size, float(universe["bid_size"].iat[i]),
                                      -1, cfg.tick_tolerance)
                if u_fill >= p:
                    continue
                traded = min(size, quote_size)
                price = float(bid_px[i])
                signed = +traded                      # we bought

            fair = float(fair_prices[i])
            vega_i = max(float(universe["vega"].iat[i]), 1e-9)
            # Edge in vol terms: dollars away from fair converted through
            # vega, so a cent on a wing option and a dollar at the money sit
            # on the same scale.  Positive on any fill we wanted.
            edge_vol = (price - fair) / vega_i if signed < 0 else (fair - price) / vega_i

            fills.append(Fill(int(i), signed, price, fair, float(edge_vol), informed))
    return fills


def attach_arrival_rates(universe, n_steps: int, config: FlowConfig | None = None):
    """Per-step Poisson intensity for each contract, from observed volume.

    The SHAPE of this across strikes is the calibrated part and it matters:
    real option flow is overwhelmingly concentrated in a handful of near-dated,
    near-the-money strikes, and a simulator that spreads arrivals evenly would
    quietly hand the maker a diversified book it could never actually build.
    A floor keeps every quoted contract reachable, so the book is not purely a
    function of yesterday's volume.
    """
    cfg = config or FlowConfig()
    u = universe.copy()
    daily = np.maximum(u["volume"].to_numpy(float), 0.0) * cfg.daily_trades_scale
    daily = daily / max(cfg.mean_trade_size, 1e-9)
    u["_arrival_rate"] = np.maximum(daily / n_steps, 1e-4)
    return u
