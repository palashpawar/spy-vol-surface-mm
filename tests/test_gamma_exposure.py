"""Tests for gamma exposure.

The arithmetic is one line.  What goes wrong is which contracts are counted
and what time it is, so most of these use a small hand-built chain where the
answer can be worked out separately.
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from vsmm.data.cboe import ChainSnapshot
from vsmm.surface.gamma_exposure import gamma_exposure

SPOT = 100.0
EVENING = "2026-09-10 22:31"        # New York; already 2026-09-11 in UTC
TODAY, NEXT_DAY, MONTH = date(2026, 9, 10), date(2026, 9, 11), date(2026, 10, 9)


def _chain(rows, at=EVENING):
    """rows: (expiry, strike, is_call, open_interest, iv)"""
    quotes = pd.DataFrame(rows, columns=["expiry", "strike", "is_call", "open_interest", "cboe_iv"])
    ts = pd.Timestamp(at, tz="America/New_York").tz_convert("UTC")
    return ChainSnapshot("TEST", ts, SPOT, SPOT, SPOT, 0.2, quotes)


def _forwards(expiry=MONTH, forward=SPOT):
    return pd.DataFrame({"forward": [forward], "spot_used": [SPOT]}, index=[expiry])


def _gamma(K, days, iv, forward=SPOT):
    """Written out here rather than imported, so the module is not checking itself."""
    sd = iv * np.sqrt(days / 365)
    d1 = np.log(forward / K) / sd + sd / 2
    return np.exp(-d1**2 / 2) / np.sqrt(2 * np.pi) / (SPOT * sd) * (forward / SPOT)


def test_one_contract_matches_the_formula_and_puts_are_negative(curve):
    call = gamma_exposure(_chain([(MONTH, 105.0, True, 1000, 0.2)]), curve, _forwards())
    put = gamma_exposure(_chain([(MONTH, 105.0, False, 1000, 0.2)]), curve, _forwards())
    # 1,000 contracts of 100 shares, and a 1% move of a $100 stock is $1.
    expected = _gamma(105.0, 29, 0.2) * 1000 * 100 * 1.0 * SPOT * curve.discount(29 / 365)
    assert call.net == pytest.approx(expected, rel=1e-9)
    assert put.net == pytest.approx(-expected, rel=1e-9)


def test_the_expiry_that_ended_at_the_close_is_not_counted(curve):
    live = (MONTH, 100.0, False, 1000, 0.2)
    with_expired = gamma_exposure(_chain([(TODAY, 100.0, False, 5000, 0.2), live]), curve, _forwards())
    assert with_expired.oi_used == 1000
    assert with_expired.net == pytest.approx(gamma_exposure(_chain([live]), curve, _forwards()).net)


@pytest.mark.parametrize("at, hours", [(EVENING, 24.0), ("2026-09-10 12:00", 28.0)])
def test_time_runs_from_the_close_or_from_a_midday_snapshot(curve, at, hours):
    g = gamma_exposure(_chain([(NEXT_DAY, 100.0, True, 1000, 0.2)], at), curve, _forwards(NEXT_DAY))
    assert g.net == pytest.approx(_gamma(100.0, hours / 24, 0.2) * 1000 * SPOT**2, rel=1e-3)


def test_a_live_expiry_without_a_forward_is_still_counted(curve):
    g = gamma_exposure(_chain([(NEXT_DAY, 100.0, True, 1000, 0.2), (MONTH, 100.0, True, 1000, 0.2)]),
                       curve, _forwards(MONTH))
    assert g.by_expiry[NEXT_DAY] == pytest.approx(_gamma(100.0, 1, 0.2) * 1000 * SPOT**2, rel=1e-3)


def test_both_sides_count_and_a_missing_vol_comes_from_the_other_side(curve):
    full = [(MONTH, 90.0, True, 700, 0.25), (MONTH, 90.0, False, 300, 0.25)]
    gap = [(MONTH, 90.0, True, 700, np.nan), full[1]]
    a, b = (gamma_exposure(_chain(rows), curve, _forwards()) for rows in (full, gap))
    assert a.oi_used == b.oi_used == 1000
    assert a.net > 0                                   # 700 in-the-money calls outweigh 300 puts
    assert b.net == pytest.approx(a.net)

    neither = gap[:1] + [(MONTH, 90.0, False, 300, np.nan), (MONTH, 100.0, True, 10, 0.2)]
    c = gamma_exposure(_chain(neither), curve, _forwards())
    assert (c.oi_used, c.oi_dropped) == (10, 1000)


def test_agrees_with_cboe_on_a_real_chain(snapshot, curve):
    g = gamma_exposure(snapshot, curve)
    q = snapshot.quotes
    cboe = np.where(q["is_call"], 1, -1) * q["cboe_gamma"] * q["open_interest"] * g.spot**2
    ours = g.by_strike.sum(axis=1)
    theirs = cboe.groupby(q["strike"]).sum().reindex(ours.index)
    assert np.corrcoef(ours, theirs)[0, 1] > 0.99
    assert g.net == pytest.approx(cboe.sum(), rel=0.15)
    assert g.oi_used + g.oi_dropped == q["open_interest"].sum()


def test_flip_is_where_the_profile_changes_sign(curve):
    puts_below = (MONTH, 95.0, False, 1000, 0.2)
    g = gamma_exposure(_chain([puts_below, (MONTH, 105.0, True, 1000, 0.2)]), curve, _forwards())
    assert 95.0 < g.flip < 105.0
    assert g.profile[:g.flip].max() < 0 < g.profile[g.flip:].min()
    assert (g.put_wall, g.call_wall) == (95.0, 105.0)
    assert np.isnan(gamma_exposure(_chain([puts_below]), curve, _forwards()).flip)


def test_dealers_holding_fewer_calls_raises_the_flip(curve):
    chain = _chain([(MONTH, 95.0, False, 1000, 0.2), (MONTH, 105.0, True, 1000, 0.2)])
    usual, fewer = (gamma_exposure(chain, curve, _forwards(), w) for w in (1.0, 0.5))
    assert fewer.flip > usual.flip
    assert fewer.net < usual.net
