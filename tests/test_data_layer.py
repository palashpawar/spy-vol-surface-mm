"""Tests for the data layer: OCC parsing, day counts, rate curve.

These are the unglamorous tests that prevent the expensive bugs.  Every
mistake caught here would otherwise surface as a "signal" three layers later.
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from vsmm.data.calendar import (
    expiry_instant,
    trading_days_between,
    year_fraction,
)
from vsmm.data.cboe import parse_occ_symbols
from vsmm.data.rates import RateCurve, _bey_to_continuous


# ---------------------------------------------------------------------------
# OCC symbol parsing
# ---------------------------------------------------------------------------


def test_parse_occ_symbols_basic():
    s = pd.Series(["SPY260918C00500000", "SPY260918P00757500", "QQQ280121C01000000"])
    out = parse_occ_symbols(s)
    assert out["root"].tolist() == ["SPY", "SPY", "QQQ"]
    assert out["expiry"].tolist() == [date(2026, 9, 18), date(2026, 9, 18), date(2028, 1, 21)]
    assert out["is_call"].tolist() == [True, False, True]
    assert out["strike"].tolist() == [500.0, 757.5, 1000.0]


def test_fractional_strikes_are_exact():
    """Strikes are parsed as integer-thousandths, then divided.

    Reading "00757500" as a float and scaling would work here but is the kind
    of thing that produces 757.4999999 on some inputs, and a strike that is
    off by a hundredth of a cent will not join against a clean strike grid --
    producing silently empty merges downstream.
    """
    s = pd.Series([f"SPY260918C{int(k * 1000):08d}" for k in [757.5, 0.5, 1.25, 12.75, 2500.0]])
    out = parse_occ_symbols(s)
    assert out["strike"].tolist() == [757.5, 0.5, 1.25, 12.75, 2500.0]


def test_unparseable_symbol_raises_rather_than_silently_dropping():
    """A schema change upstream must be loud.

    If CBOE ever changes the symbol format, dropping the bad rows would leave
    a chain that looks fine but is missing contracts -- and a surface fitted
    to a silently-truncated chain is worse than no surface.
    """
    with pytest.raises(ValueError, match="unparseable"):
        parse_occ_symbols(pd.Series(["SPY260918X00500000"]))


# ---------------------------------------------------------------------------
# Day counts
# ---------------------------------------------------------------------------


def test_expiry_is_at_4pm_new_york_not_midnight():
    """PM settlement.  Using midnight costs 8 hours of a 0DTE option's life."""
    inst = expiry_instant(date(2026, 9, 18))
    assert inst.hour == 16 and inst.minute == 0
    assert str(inst.tz) == "America/New_York"


def test_naive_timestamp_is_rejected():
    """Timezone bugs here are worth 4-5 hours of T, i.e. ~20% vol on a 1DTE.

    Refusing naive input is the only reliable defence: a naive timestamp
    produces a plausible-looking number, so nothing downstream would flag it.
    """
    with pytest.raises(ValueError, match="timezone-aware"):
        year_fraction(pd.Timestamp("2026-09-10 20:00"), date(2026, 9, 18))


def test_weekend_effect_is_real_and_large():
    """THE reason both conventions exist.

    Snapshot Thursday evening.  Friday's expiry has 0.73 calendar days but a
    full trading session ahead, so trading time is ~2x calendar time.
    Monday's expiry has 3.73 calendar days but only 2 sessions, so the ratio
    flips below 1.  Price the front of the curve on calendar time and every
    weekend puts a dip in it that is pure artefact -- and a term-structure
    signal will trade that dip forever.
    """
    snap = pd.Timestamp("2026-09-11 02:31:44", tz="UTC")  # Thursday after the close

    cal_fri = year_fraction(snap, date(2026, 9, 11), "calendar")
    trd_fri = year_fraction(snap, date(2026, 9, 11), "trading")
    assert trd_fri / cal_fri > 1.8  # trading time nearly doubles it

    cal_mon = year_fraction(snap, date(2026, 9, 14), "calendar")
    trd_mon = year_fraction(snap, date(2026, 9, 14), "trading")
    assert trd_mon / cal_mon < 0.85  # and the weekend inflates calendar time

    # The distortion is a FRONT-of-curve effect; it washes out with maturity.
    cal_yr = year_fraction(snap, date(2027, 9, 17), "calendar")
    trd_yr = year_fraction(snap, date(2027, 9, 17), "trading")
    assert abs(trd_yr / cal_yr - 1.0) < 0.02


def test_holidays_are_excluded_from_trading_time():
    """Thanksgiving 2026 is 26 November.  The week must be 4 sessions, not 5."""
    mon = pd.Timestamp("2026-11-23 09:30", tz="America/New_York")
    sat = pd.Timestamp("2026-11-28 09:30", tz="America/New_York")
    assert trading_days_between(mon, sat) == pytest.approx(4.0, abs=1e-9)


def test_intraday_fraction_of_a_session():
    """A 0DTE option at 15:30 has a fraction of a session left, not 0 or 1."""
    t = pd.Timestamp("2026-09-15 15:30", tz="America/New_York")
    expiry = expiry_instant(date(2026, 9, 15))
    frac = trading_days_between(t, expiry)
    assert frac == pytest.approx(0.5 / 6.5, rel=1e-9)


def test_expiring_contract_is_floored_not_negative():
    """An expired contract must not produce a negative or zero T.

    sqrt(negative T) is nan and would propagate through the whole chain; the
    caller drops these, but the floor means they cannot poison anything first.
    """
    snap = pd.Timestamp("2026-09-18 21:00", tz="UTC")  # after the 16:00 ET expiry
    T = year_fraction(snap, date(2026, 9, 18), "calendar")
    assert T > 0 and T < 1e-3


# ---------------------------------------------------------------------------
# Rate curve
# ---------------------------------------------------------------------------


def test_bey_to_continuous_conversion():
    """r_cc = 2*ln(1+y/2).  At 4% this is a 4bp correction -- small but free."""
    assert _bey_to_continuous(np.array([4.0]))[0] == pytest.approx(0.039605255, abs=1e-9)
    assert _bey_to_continuous(np.array([0.0]))[0] == 0.0


def test_curve_interpolates_and_extrapolates_flat():
    c = RateCurve(np.array([0.25, 1.0, 2.0]), np.array([0.040, 0.043, 0.046]))
    assert c.rate(1.0) == pytest.approx(0.043)
    assert c.rate(1.5) == pytest.approx(0.0445)         # linear between knots
    assert c.rate(0.01) == pytest.approx(0.040)          # flat below the front
    assert c.rate(30.0) == pytest.approx(0.046)          # flat beyond the back
    assert c.discount(1.0) == pytest.approx(np.exp(-0.043))


def test_curve_rejects_unsorted_tenors():
    """Silent mis-sorting would make np.interp return nonsense."""
    with pytest.raises(ValueError, match="ascending"):
        RateCurve(np.array([1.0, 0.5]), np.array([0.04, 0.03]))


def test_flat_curve_reports_its_own_rate_in_repr():
    """A hardcoded rate should be visible in logs, not hidden behind a default."""
    assert "4.0000%" in repr(RateCurve.flat(0.04))


# ---------------------------------------------------------------------------
# Snapshot integrity, against the committed fixture
# ---------------------------------------------------------------------------


def test_fixture_snapshot_loads_cleanly(snapshot):
    assert snapshot.symbol == "SPY"
    assert snapshot.snapshot_ts.tz is not None
    assert 700 < snapshot.spot_mid < 800
    assert snapshot.n_expiries == 8
    assert len(snapshot.quotes) > 3000


def test_quotes_have_no_crossed_markets_after_filtering(snapshot):
    """Sanity check on the source: a bid above an ask is impossible.

    A handful of one-sided quotes (bid = 0) is normal and expected; a CROSSED
    two-sided quote would mean the feed is stitching together stale sides, and
    every mid computed from it would be wrong.
    """
    q = snapshot.quotes
    two_sided = q[(q["bid"] > 0) & (q["ask"] > 0)]
    assert (two_sided["ask"] >= two_sided["bid"]).all()
    assert len(two_sided) / len(q) > 0.85  # most contracts are two-sided


def test_cboe_zero_iv_is_treated_as_missing(snapshot):
    """CBOE writes iv = 0.0 where it declined to compute one.

    Left as 0.0 that becomes a cluster of zero-vol options at the bottom of
    every surface plot and a pile of fake outliers for the signal.
    """
    assert not (snapshot.quotes["cboe_iv"] == 0.0).any()
    assert snapshot.quotes["cboe_iv"].notna().sum() > 1000
