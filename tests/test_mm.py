"""Tests for the market-making simulator.

Structure of the argument these tests make, in order:

  1. The simulated WORLD behaves like the one it claims to model: the path
     delivers the realised vol it was asked for, and vol goes UP when spot
     goes down.  The second is not decoration -- with the sign wrong, a maker
     short puts into a sell-off books a profit and the whole simulation
     inverts.
  2. The QUOTES are arbitrage-free against our own fair value.  We never bid
     above fair or offer below it, whatever the inventory, so booked edge can
     never be negative.
  3. FILLS require actually being competitive, and informed orders are on the
     right side of the subsequent move.
  4. The ATTRIBUTION is exact.  Every dollar of the change in portfolio value
     is assigned, and the residual is what is left over rather than a plug.
  5. The RESULT has the shape the theory demands: uninformed flow pays,
     informed flow costs, and more of it costs more.

Every number here is a property of the model, not a claim about the market.
The inputs that decide profitability are assumptions; see vsmm.mm.market.
"""

from __future__ import annotations

import numpy as np
import pytest

from vsmm.mm.flow import FlowConfig, _fill_probability
from vsmm.mm.market import MarketConfig, simulate_market_path, realised_vol_of
from vsmm.mm.quoting import QuoteConfig, make_quotes
from vsmm.mm.simulator import (
    SimConfig,
    adverse_selection_breakeven,
    build_universe,
    simulate_session,
)
from vsmm.surface.svi import fit_svi_surface


@pytest.fixture(scope="session")
def fits(iv_table):
    return fit_svi_surface(iv_table)


# ---------------------------------------------------------------------------
# 1. The simulated world
# ---------------------------------------------------------------------------


def test_path_delivers_the_realised_vol_it_was_asked_for():
    """The gamma P&L rests entirely on this, so it is worth pinning."""
    states = simulate_market_path(750.0, 0.20, MarketConfig(seed=7, spot_vol_beta=0.0))
    assert realised_vol_of(states) == pytest.approx(0.20, rel=0.12)


def test_realised_ratio_scales_realised_vol_away_from_implied():
    lo = realised_vol_of(simulate_market_path(
        750.0, 0.20, MarketConfig(seed=7, realised_ratio=0.5, spot_vol_beta=0.0)))
    hi = realised_vol_of(simulate_market_path(
        750.0, 0.20, MarketConfig(seed=7, realised_ratio=1.5, spot_vol_beta=0.0)))
    assert lo == pytest.approx(0.10, rel=0.15)
    assert hi == pytest.approx(0.30, rel=0.15)


def test_vol_rises_when_spot_falls():
    """The leverage effect, and the sign that inverts everything if wrong.

    Without it the fitted surface -- which is sticky in moneyness -- makes
    implied vol FALL as spot falls, because every strike slides up a
    downward-sloping skew.  A maker short puts into a sell-off then profits on
    vega, informed flow becomes harmless, and simulated P&L improves as
    adverse selection rises.
    """
    down = [s for s in simulate_market_path(750.0, 0.20, MarketConfig(seed=3))]
    moves = [(b.spot / a.spot - 1.0, b.vol_factor / a.vol_factor - 1.0)
             for a, b in zip(down, down[1:])]
    ds, dv = np.array(moves).T
    assert np.corrcoef(ds, dv)[0, 1] < -0.8, "spot and vol must move against each other"


def test_no_leverage_effect_when_beta_is_zero():
    """The escape hatch has to actually disable it, or the test above proves
    nothing about the parameter."""
    states = simulate_market_path(750.0, 0.20, MarketConfig(seed=3, spot_vol_beta=0.0))
    moves = [(b.spot / a.spot - 1.0, b.vol_factor / a.vol_factor - 1.0)
             for a, b in zip(states, states[1:])]
    ds, dv = np.array(moves).T
    assert abs(np.corrcoef(ds, dv)[0, 1]) < 0.2


def test_paths_are_reproducible_and_seeds_differ():
    a = simulate_market_path(750.0, 0.2, MarketConfig(seed=1))
    b = simulate_market_path(750.0, 0.2, MarketConfig(seed=1))
    c = simulate_market_path(750.0, 0.2, MarketConfig(seed=2))
    assert a[-1].spot == b[-1].spot
    assert a[-1].spot != c[-1].spot


# ---------------------------------------------------------------------------
# 2. Quotes
# ---------------------------------------------------------------------------


FAIR = np.array([0.15, 0.20, 0.25])
VEGA = np.array([100.0, 120.0, 90.0])
MKT_HALF = np.array([0.0005, 0.0006, 0.0004])


@pytest.mark.parametrize("book_vega", [-25_000, -10_000, 0.0, 10_000, 25_000])
def test_we_never_quote_through_our_own_fair_value(book_vega):
    """The invariant that makes negative booked edge impossible.

    An earlier version skewed by an absolute vol amount that was 23 times the
    half-spread, so a loaded book quoted straight through fair and spread
    capture came out NEGATIVE -- arithmetically impossible for a maker
    quoting around its own mid, and the tell that the units were wrong.
    """
    bid, ask, _ = make_quotes(FAIR, VEGA, book_vega, MKT_HALF)
    if np.isfinite(bid).all():
        assert (bid <= FAIR + 1e-12).all(), "bid above fair: we would pay away edge"
    if np.isfinite(ask).all():
        assert (ask >= FAIR - 1e-12).all(), "offer below fair"


def test_long_inventory_shifts_the_market_down():
    """So that the flow which reduces the position is the cheap one to hit."""
    flat_b, flat_a, _ = make_quotes(FAIR, VEGA, 0.0, MKT_HALF)
    long_b, long_a, _ = make_quotes(FAIR, VEGA, 20_000.0, MKT_HALF)
    assert (long_b < flat_b).all()
    assert (long_a < flat_a).all()


def test_short_inventory_shifts_the_market_up():
    flat_b, flat_a, _ = make_quotes(FAIR, VEGA, 0.0, MKT_HALF)
    short_b, short_a, _ = make_quotes(FAIR, VEGA, -20_000.0, MKT_HALF)
    assert (short_b > flat_b).all()
    assert (short_a > flat_a).all()


def test_at_the_vega_limit_the_worsening_side_is_pulled():
    cfg = QuoteConfig()
    bid, ask, _ = make_quotes(FAIR, VEGA, cfg.max_book_vega, MKT_HALF, config=cfg)
    assert np.isnan(bid).all(), "at the long limit we must stop bidding"
    assert np.isfinite(ask).all(), "but must still offer"

    bid, ask, _ = make_quotes(FAIR, VEGA, -cfg.max_book_vega, MKT_HALF, config=cfg)
    assert np.isfinite(bid).all()
    assert np.isnan(ask).all()


def test_per_strike_limit_pulls_only_the_offending_contract():
    """An aggregate vega limit cannot express this, and the difference is a
    book that sits near zero net vega holding thousands of contracts long in
    one strike and short in another -- neutral to the surface moving, hugely
    exposed to it changing shape."""
    cfg = QuoteConfig()
    pos = np.array([cfg.max_contract_position, 0.0, -cfg.max_contract_position])
    bid, ask, _ = make_quotes(FAIR, VEGA, 0.0, MKT_HALF, position=pos, config=cfg)
    assert np.isnan(bid[0]) and np.isfinite(ask[0])      # too long here
    assert np.isfinite(bid[1]) and np.isfinite(ask[1])   # fine here
    assert np.isfinite(bid[2]) and np.isnan(ask[2])      # too short here


def test_spread_tracks_the_prevailing_market_width():
    tight = make_quotes(FAIR, VEGA, 0.0, np.full(3, 0.0003))[2]
    wide = make_quotes(FAIR, VEGA, 0.0, np.full(3, 0.0030))[2]
    assert (wide > tight).all()


def test_tick_floor_binds_on_low_vega_contracts():
    """On a contract worth cents, the exchange's tick is the spread, not the
    model.  Worth seeing in the output rather than smoothed over."""
    cfg = QuoteConfig()
    half = make_quotes(np.array([0.4]), np.array([0.2]), 0.0, np.array([0.0005]), config=cfg)[2]
    assert half[0] == pytest.approx(cfg.min_half_spread_dollars / 0.2, rel=1e-9)


# ---------------------------------------------------------------------------
# 3. Fills
# ---------------------------------------------------------------------------


def test_a_better_price_wins_the_whole_trade():
    assert _fill_probability(1.00, 1.05, 10, 500, +1, 0.005) == 1.0   # our offer lower
    assert _fill_probability(1.05, 1.00, 10, 500, -1, 0.005) == 1.0   # our bid higher


def test_a_worse_price_never_trades():
    assert _fill_probability(1.10, 1.00, 10, 500, +1, 0.005) == 0.0
    assert _fill_probability(0.90, 1.00, 10, 500, -1, 0.005) == 0.0


def test_matching_the_market_shares_the_queue_by_size():
    p = _fill_probability(1.00, 1.00, 10, 90, +1, 0.005)
    assert p == pytest.approx(0.10)


def test_a_pulled_quote_cannot_trade():
    assert _fill_probability(np.nan, 1.00, 10, 90, +1, 0.005) == 0.0


# ---------------------------------------------------------------------------
# 4. Attribution
# ---------------------------------------------------------------------------


def test_attribution_accounts_for_every_dollar(iv_table, fits):
    """The terms must ADD to the change in portfolio value, not approximately
    describe it."""
    r = simulate_session(iv_table, fits)
    a = r.attribution
    assert a.total == pytest.approx(a.explained, abs=1e-6)


def test_skew_and_vega_separate_cleanly(iv_table, fits):
    """With the vol level frozen, every penny of implied-vol P&L must be in
    the SKEW line and none in vega -- otherwise the split is not measuring
    what it claims and a risk manager reads a vol view the book does not have.
    """
    cfg = SimConfig(market=MarketConfig(vol_of_vol=0.0, spot_vol_beta=0.0, seed=4))
    a = simulate_session(iv_table, fits, cfg).attribution
    assert a.vega == pytest.approx(0.0, abs=1e-6)
    assert abs(a.skew) > 0.0


def test_spread_capture_is_never_negative(iv_table, fits):
    r = simulate_session(iv_table, fits)
    assert r.attribution.spread_capture > 0
    assert (r.fills["edge_vol"] >= -1e-12).all(), "a fill booked at negative edge"


def test_position_limits_are_respected(iv_table, fits):
    cfg = SimConfig(seed=3)
    r = simulate_session(iv_table, fits, cfg)
    assert r.path["book_vega_pt"].abs().max() <= cfg.quote.max_book_vega * 1.6
    # Per CONTRACT, which is (expiry, strike) -- the same strike is listed at
    # many expiries and they are separate positions.  The cap is enforced when
    # quoting, so a single fill can carry the position at most one quote-size
    # past it.
    per_contract = r.fills.groupby(["expiry", "strike"])["signed_size"].sum()
    assert per_contract.abs().max() <= (
        cfg.quote.max_contract_position + cfg.quote.quote_size)


def test_simulation_is_reproducible(iv_table, fits):
    a = simulate_session(iv_table, fits, SimConfig(seed=11))
    b = simulate_session(iv_table, fits, SimConfig(seed=11))
    assert a.attribution.total == b.attribution.total
    assert a.n_fills == b.n_fills


def test_universe_is_liquid_and_bounded(iv_table):
    cfg = SimConfig()
    u = build_universe(iv_table, cfg)
    assert len(u) <= cfg.universe_size
    assert (u["vega"] >= cfg.min_vega).all()
    assert (u["T"] <= cfg.max_T).all()


# ---------------------------------------------------------------------------
# 5. The shape of the result
# ---------------------------------------------------------------------------


def test_informed_flow_marks_out_against_us_and_uninformed_does_not(iv_table, fits):
    """The signature the whole layer depends on.  If these are the same, the
    flow model is not doing its job and nothing downstream means anything."""
    diffs = []
    for seed in (1, 2, 3):
        r = simulate_session(iv_table, fits, SimConfig(market=MarketConfig(seed=seed), seed=seed))
        diffs.append(r.markout_informed - r.markout_uninformed)
        assert r.markout_informed < 0, "informed flow should move against us"
    assert np.mean(diffs) < -5.0, f"mean markout gap only {np.mean(diffs):.2f}"


def test_no_informed_flow_means_no_markout_gap(iv_table, fits):
    cfg = SimConfig(flow=FlowConfig(informed_fraction=0.0), seed=5)
    r = simulate_session(iv_table, fits, cfg)
    assert r.informed_share == 0.0
    assert np.isnan(r.markout_informed)


def test_adverse_selection_costs_money_and_more_of_it_costs_more(iv_table, fits):
    """The sweep must slope the right way.

    It did not, twice, for reasons worth remembering: informed traders defined
    as buying whatever rises in price are really informed about THETA, and
    simply sell everything; and with the leverage effect missing, being run
    over on puts before a sell-off was profitable.  Both produced a simulator
    whose P&L IMPROVED with adverse selection.
    """
    df = adverse_selection_breakeven(
        iv_table, fits, SimConfig(), fractions=[0.0, 0.3, 0.6], n_paths=4)
    costs = df["cost_vs_no_information"].to_numpy()
    assert costs[-1] < 0, "heavy informed flow must cost money"
    assert costs[-1] < costs[1], "and more of it must cost more"


def test_uninformed_flow_alone_is_profitable(iv_table, fits):
    """The other half: with nobody informed, being paid the spread should win.
    Averaged over paths, because one session's P&L is mostly which way spot
    went."""
    totals = []
    for seed in range(1, 7):
        cfg = SimConfig(flow=FlowConfig(informed_fraction=0.0),
                        market=MarketConfig(seed=seed), seed=seed)
        totals.append(simulate_session(iv_table, fits, cfg).attribution.total)
    assert np.mean(totals) > 0
