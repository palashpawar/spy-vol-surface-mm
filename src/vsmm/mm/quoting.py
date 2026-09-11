"""Setting two-sided markets around the fitted surface.

A market maker's quote answers three questions at once, and conflating them is
how desks lose money without noticing which part lost it:

  WHERE IS FAIR?      The fitted surface.  Not the last trade, not the mid of
                      the current market -- those already contain whatever the
                      last informed trader knew.
  HOW WIDE?           Wide enough to cover adverse selection and the cost of
                      hedging what you take on.  This is a cost calculation,
                      not a preference.
  WHERE, RELATIVE
  TO FAIR?            Skewed against your inventory.  A maker who is already
                      long vega should be showing a lower market than one who
                      is flat, because the two do not value the next unit the
                      same way.

QUOTING IN VOL, NOT IN DOLLARS
------------------------------
The spread is set in vol points and converted to a price through vega.  This
is the difference between a book that is consistently priced and one that
looks consistent and is not.  A flat five-cent spread is enormous on a
four-cent wing option and invisible on a forty-dollar at-the-money straddle;
quoting a fixed VOL width charges the same risk premium per unit of what is
actually being traded, which is volatility.

Then a floor in dollars is applied last, because the exchange has a tick and
you cannot quote inside it.  On low-vega contracts the tick, not the model, is
what sets the spread -- a fact worth seeing in the output rather than
smoothing over.

WHY THE SKEW IS LINEAR IN VEGA
------------------------------
The inventory adjustment shifts the quoted mid by a coefficient times current
vega exposure.  Linear because the marginal risk of one more unit is roughly
constant over the range a limit keeps you in; if the limit is doing its job
you are never in the region where the curvature matters.  When vega reaches
the limit the affected side is pulled entirely, which is a hard constraint
rather than a price -- past a certain point no spread compensates for size you
have no intention of carrying.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["QuoteConfig", "make_quotes"]


@dataclass(frozen=True)
class QuoteConfig:
    """How the maker prices risk."""

    spread_multiple_of_market: float = 1.0
        # our half-spread as a multiple of the PREVAILING half-spread in the
        # same contract.  Quoting a fixed width in vol, as an earlier version
        # of this did, ignores the only thing that decides whether you trade:
        # what everyone else is showing.  The median SPY quote in the fitted
        # table is 0.088 vol points wide, and a maker showing a flat 1.0 vol
        # point would never trade at the money and would be picked off in the
        # wings.  At 1.0 we match the market and share the queue; below 1.0 we
        # improve and take the whole trade for less money; above 1.0 we are
        # behind and get nothing.  Which of those is right is a question the
        # simulator answers rather than assumes.
    min_half_spread_vol: float = 0.0002
        # 0.02 vol points.  A hard floor so that a contract someone else is
        # quoting absurdly tight cannot drag us to zero compensation.
    min_half_spread_dollars: float = 0.01      # one tick
    inventory_skew_fraction: float = 0.7
        # how far the mid shifts at FULL vega utilisation, as a fraction of
        # our own half-spread.  Expressing it this way rather than as an
        # absolute vol amount is what keeps the quote honest: at 1.0 the
        # favoured side sits exactly AT fair, so any value <= 1.0 guarantees
        # we never quote through our own fair value and therefore never book
        # negative edge on a fill.  An earlier version used an absolute 1.0
        # vol point, which against a 0.044 vol point half-spread meant the
        # skew swamped the spread 23x and the maker paid customers to trade:
        # spread capture came out NEGATIVE, which is arithmetically
        # impossible for a maker quoting around its own fair value and was
        # the tell that the units were wrong.
    max_book_vega: float = 25_000.0            # dollars per vol point
    max_contract_position: int = 400
        # contracts, per strike, each way.  An aggregate vega limit is not a
        # position limit and the difference is not academic: a book can sit
        # near zero NET vega while holding thousands of contracts long in one
        # strike and thousands short in another.  That book is neutral to the
        # surface moving up and down, and enormously exposed to it changing
        # SHAPE -- which is the risk a vol maker actually carries.  Without
        # this limit the simulated book reached 30,000 contracts gross at a
        # net vega of $6,000 per point, and single minutes cost $90,000 on
        # smile moves of a tenth of a vol point.
    quote_size: int = 10                       # contracts shown each side
    widen_with_inventory: float = 0.5
        # extra half-spread, as a fraction of base, at the vega limit.  Being
        # near the limit makes the next unit worse than the last, and the
        # spread should say so as well as the skew.


def make_quotes(fair_iv, vega, book_vega: float, market_half_spread_vol,
                position=None, config: QuoteConfig | None = None):
    """Two-sided markets in VOL terms for a set of contracts.

    Parameters
    ----------
    fair_iv : the surface's vol for each contract -- where we think fair is
    vega : each contract's vega PER 1.00 OF VOL (i.e. Greeks.vega), used to
        convert a vol width into a price and to apply the tick floor
    book_vega : current signed vega of the whole book, in dollars per VOL
        POINT -- the unit `max_book_vega` is written in
    market_half_spread_vol : half the width everyone else is showing in this
        contract, in vol.  This is what we compete against, and quoting
        without reference to it is the difference between a simulation and a
        fantasy.
    position : current signed position in each contract, for the per-strike
        limit.  Omit to apply only the aggregate vega limit.

    Returns (bid_iv, ask_iv, half_spread_vol).

    The skew is applied to the MID and the spread is symmetric around it, so
    inventory changes which side is attractive without ever making our bid
    cross our own ask.
    """
    cfg = config or QuoteConfig()
    fair_iv = np.asarray(fair_iv, dtype=float)
    vega = np.asarray(vega, dtype=float)
    market_half = np.asarray(market_half_spread_vol, dtype=float)

    utilisation = np.clip(book_vega / cfg.max_book_vega, -1.0, 1.0)

    half_vol = cfg.spread_multiple_of_market * market_half
    half_vol = np.maximum(half_vol, cfg.min_half_spread_vol)
    half_vol = half_vol * (1.0 + cfg.widen_with_inventory * abs(utilisation))

    # Long vega -> shift the whole market DOWN, so our bid is less attractive
    # to a seller and our offer is more attractive to a buyer.  The sign is
    # the entire mechanism: it makes the flow that reduces our position the
    # cheap one to trade against.  Scaled BY our own half-spread, so the shift
    # can never carry a quote past fair.
    skew_vol = -cfg.inventory_skew_fraction * half_vol * utilisation
    mid_iv = fair_iv + skew_vol

    # The tick floor, applied in vol terms via vega so it stays in one unit.
    # Where vega is small this dominates completely, which is the honest
    # result: on a contract worth four cents, the tick IS the spread.
    with np.errstate(divide="ignore", invalid="ignore"):
        tick_vol = np.where(vega > 1e-9, cfg.min_half_spread_dollars / vega, np.inf)
    half_floor = np.maximum(half_vol, tick_vol)
    bid_iv = mid_iv - half_floor
    ask_iv = mid_iv + half_floor

    # At the vega limit, stop showing the side that would make it worse.
    # NaN means "no quote", which every downstream consumer must handle
    # explicitly rather than silently treating as a price.
    if utilisation >= 1.0:
        bid_iv = np.full_like(bid_iv, np.nan)     # too long: will not buy more
    elif utilisation <= -1.0:
        ask_iv = np.full_like(ask_iv, np.nan)     # too short: will not sell more

    # And the same rule per strike, which the aggregate cannot express.
    if position is not None:
        pos = np.asarray(position, dtype=float)
        bid_iv = np.where(pos >= cfg.max_contract_position, np.nan, bid_iv)
        ask_iv = np.where(pos <= -cfg.max_contract_position, np.nan, ask_iv)

    return bid_iv, ask_iv, half_floor
