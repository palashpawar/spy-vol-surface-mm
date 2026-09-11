"""Time-to-expiry conventions.

This module exists because "time to expiry" is not one number, and picking
the wrong convention shows up as a fake term structure -- which the
relative-value signal would then happily trade.

Three things have to be right:

1. THE EXPIRY INSTANT.  SPY options are PM-settled: trading ceases at
   16:00 America/New_York on the expiry date.  Using midnight instead costs
   you 8 hours, which on a 1-day option is a 33% error in T and roughly a
   20% error in the implied vol.

2. THE DAY COUNT.  Two defensible choices:
     calendar : (expiry - now) / 365 days.  The market convention for
         quoting, and what almost every vendor surface uses.
     trading  : count only exchange sessions / 252.  Closer to the truth
         about where variance actually accumulates, because the market does
         not move while it is closed.
   The gap is not academic.  On a Friday, a Monday-expiry option has 3
   calendar days but 1 trading day.  Price it on calendar time and its
   implied vol prints ~70% of the Monday-morning number -- a "weekend
   effect" that is pure artefact.  Every weekend the whole front of the
   surface dips, and a term-structure signal will trade that dip forever.

3. A FLOOR.  An expiring option has T -> 0, where vol is undefined and the
   solver divides by sqrt(T).  We floor at a fraction of a day and let the
   caller drop those contracts.

Default is `calendar`, because the entire point of this project is comparing
our implied vols against the market's, and the market quotes on calendar
time.  Use `trading` when asking a question about realised dynamics -- e.g.
in vsmm.vol, where realised variance is measured per session.
"""

from __future__ import annotations

from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

__all__ = [
    "NY",
    "MARKET_CLOSE",
    "CALENDAR_DAYS_PER_YEAR",
    "TRADING_DAYS_PER_YEAR",
    "expiry_instant",
    "year_fraction",
    "trading_days_between",
    "US_MARKET_HOLIDAYS",
]

NY = ZoneInfo("America/New_York")
MARKET_CLOSE = time(16, 0)  # SPY options are PM-settled
CALENDAR_DAYS_PER_YEAR = 365.0
TRADING_DAYS_PER_YEAR = 252.0

# Full-day NYSE/CBOE closures.  Hardcoded rather than pulled from a library so
# the project has no exchange-calendar dependency, and extended to cover the
# expiries present in the chains we fetch.  Half-days (the 1pm closes after
# Thanksgiving, Christmas Eve, July 3rd) are deliberately NOT special-cased:
# they are worth ~0.2 of a session and the added complexity is not repaid at
# the precision this project needs.
US_MARKET_HOLIDAYS = frozenset(
    date(*d)
    for d in [
        # 2026
        (2026, 1, 1), (2026, 1, 19), (2026, 2, 16), (2026, 4, 3), (2026, 5, 25),
        (2026, 6, 19), (2026, 7, 3), (2026, 9, 7), (2026, 11, 26), (2026, 12, 25),
        # 2027
        (2027, 1, 1), (2027, 1, 18), (2027, 2, 15), (2027, 3, 26), (2027, 5, 31),
        (2027, 6, 18), (2027, 7, 5), (2027, 9, 6), (2027, 11, 25), (2027, 12, 24),
        # 2028
        (2028, 1, 17), (2028, 2, 21), (2028, 4, 14), (2028, 5, 29), (2028, 6, 19),
        (2028, 7, 4), (2028, 9, 4), (2028, 11, 23), (2028, 12, 25),
        # 2029
        (2029, 1, 1), (2029, 1, 15), (2029, 2, 19), (2029, 3, 30), (2029, 5, 28),
        (2029, 6, 19), (2029, 7, 4), (2029, 9, 3), (2029, 11, 22), (2029, 12, 25),
    ]
)


def expiry_instant(expiry: date | pd.Timestamp) -> pd.Timestamp:
    """The exact moment an option stops trading: 16:00 New York on expiry day.

    Returned tz-aware so that arithmetic against a UTC snapshot timestamp
    cannot silently mix zones -- pandas raises on naive/aware subtraction,
    which is the behaviour we want.
    """
    d = pd.Timestamp(expiry).date()
    return pd.Timestamp(datetime.combine(d, MARKET_CLOSE), tz=NY)


def trading_days_between(start: pd.Timestamp, end: pd.Timestamp) -> np.ndarray | float:
    """Number of exchange sessions in (start, end], counted fractionally.

    The first and last partial days are prorated by how much of the 6.5-hour
    session remains, which matters enormously for 0-1 DTE contracts: at 15:30
    on expiry day a 0DTE option has 0.077 sessions left, not 1 and not 0.
    """
    start = pd.Timestamp(start).tz_convert(NY)
    end = pd.Timestamp(end).tz_convert(NY)
    if end <= start:
        return 0.0

    session_hours = 6.5  # 09:30 to 16:00 ET

    def frac_remaining(ts: pd.Timestamp) -> float:
        """Fraction of ts's own session still ahead of ts."""
        if not _is_session(ts.date()):
            return 0.0
        open_ts = ts.replace(hour=9, minute=30, second=0, microsecond=0, nanosecond=0)
        close_ts = ts.replace(hour=16, minute=0, second=0, microsecond=0, nanosecond=0)
        if ts <= open_ts:
            return 1.0
        if ts >= close_ts:
            return 0.0
        return (close_ts - ts).total_seconds() / 3600.0 / session_hours

    if start.date() == end.date():
        if not _is_session(start.date()):
            return 0.0
        return max(0.0, (end - start).total_seconds() / 3600.0 / session_hours)

    total = frac_remaining(start)
    # Whole sessions strictly between the two dates.
    day = start.date() + timedelta(days=1)
    while day < end.date():
        if _is_session(day):
            total += 1.0
        day += timedelta(days=1)
    # Elapsed portion of the final day's session.
    if _is_session(end.date()):
        open_ts = end.replace(hour=9, minute=30, second=0, microsecond=0, nanosecond=0)
        close_ts = end.replace(hour=16, minute=0, second=0, microsecond=0, nanosecond=0)
        clipped = min(max(end, open_ts), close_ts)
        total += (clipped - open_ts).total_seconds() / 3600.0 / session_hours
    return total


def _is_session(d: date) -> bool:
    return d.weekday() < 5 and d not in US_MARKET_HOLIDAYS


def year_fraction(
    snapshot_ts,
    expiry,
    convention: str = "calendar",
    min_years: float = 1.0 / (365.0 * 24.0),  # one hour
):
    """Years from `snapshot_ts` to the expiry instant.

    Parameters
    ----------
    snapshot_ts : tz-aware timestamp (scalar or array-like) of the quote.
    expiry : expiry date (scalar or array-like).
    convention : 'calendar' (/365) or 'trading' (/252).
    min_years : floor, so that an expiring contract yields a small positive T
        rather than zero or negative.  Contracts at the floor should be
        dropped by the caller, not traded -- see ChainPrep.drop_expiring.

    Returns a float or ndarray of years.
    """
    exp_arr = np.atleast_1d(np.asarray(expiry, dtype=object))
    exp_instants = pd.DatetimeIndex([expiry_instant(e) for e in exp_arr])

    snap = pd.Timestamp(snapshot_ts) if np.ndim(snapshot_ts) == 0 else pd.DatetimeIndex(snapshot_ts)
    if isinstance(snap, pd.Timestamp):
        if snap.tz is None:
            raise ValueError(
                "snapshot_ts must be timezone-aware.  A naive timestamp here is "
                "the single most expensive bug in this pipeline: mistaking a UTC "
                "snapshot for New York time shifts T by 4-5 hours, which is a 20% "
                "implied-vol error on a 1-day option and a visible fake kink in "
                "the front of the term structure."
            )
        snaps = pd.DatetimeIndex([snap] * len(exp_instants))
    else:
        if snap.tz is None:
            raise ValueError("snapshot_ts must be timezone-aware")
        snaps = snap

    if convention == "calendar":
        seconds = (exp_instants.tz_convert("UTC") - snaps.tz_convert("UTC")).total_seconds()
        years = np.asarray(seconds) / (CALENDAR_DAYS_PER_YEAR * 86400.0)
    elif convention == "trading":
        sessions = np.array(
            [trading_days_between(s, e) for s, e in zip(snaps, exp_instants)], dtype=float
        )
        years = sessions / TRADING_DAYS_PER_YEAR
    else:
        raise ValueError(f"convention must be 'calendar' or 'trading', got {convention!r}")

    years = np.maximum(years, min_years)
    return float(years[0]) if np.ndim(expiry) == 0 else years
