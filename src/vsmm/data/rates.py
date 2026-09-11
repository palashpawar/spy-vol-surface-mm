"""Risk-free discount curve.

WHY THIS MODULE EXISTS
----------------------
Implied vol requires a discount factor D = exp(-r*T).  You might hope to imply
r from the options themselves via put-call parity, and for EUROPEAN options
you can -- see vsmm.surface.forward, where the parity regression recovers a
4.00% rate to six decimal places on synthetic European prices.

For AMERICAN options it does not work, and the failure is structural rather
than a matter of noise.  A deep in-the-money American put sits at its exercise
value K - S, which is a line in K with slope exactly 1.  That makes the parity
line's slope exactly -1 in the in-the-money-put region, forcing the implied D
to 1 and the implied rate to zero or negative.  On the real SPY chain the raw
parity fit returns implied rates between -0.26 and -1.6, which are not rates.
Iterating a de-Americanisation inside the regression does not rescue it either
(it converges to ~3.5% against a true 4.0%).

So the rate is taken from Treasury CMT yields instead.

DOES THE APPROXIMATION MATTER?  Much less than you would think, and it is
worth knowing why.  Because the FORWARD is implied directly from parity rather
than built as S*exp((r-q)T), an error in r does not move the forward at all --
it is absorbed into the implied dividend yield, which is a residual we report
but never use for pricing.  The rate's only real job is discounting, and a
50bp rate error changes an implied vol by about 0.5% of its own value: 0.07
vol points on a 14-vol option.  Compare that with the 0.4 vol points of FAKE
SKEW produced by a $2.77 forward error, and the priorities are clear.

CAVEAT.  SPY's embedded financing rate is not Treasury: it is closer to
SOFR/OIS plus a stock-borrow spread.  Treasury is a documented approximation
on the order of 10-30bp, i.e. well inside the tolerance computed above.
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

__all__ = ["RateCurve", "TREASURY_CSV_URL", "load_treasury_curve"]

TREASURY_CSV_URL = (
    "https://home.treasury.gov/resource-center/data-chart-center/interest-rates/"
    "daily-treasury-rates.csv/{year}/all?type=daily_treasury_yield_curve"
    "&field_tdr_date_value={year}&page&_format=csv"
)

# Treasury CMT column labels -> tenor in years.
_TENOR_YEARS = {
    "1 Mo": 1 / 12, "1.5 Month": 1.5 / 12, "2 Mo": 2 / 12, "3 Mo": 0.25,
    "4 Mo": 4 / 12, "6 Mo": 0.5, "1 Yr": 1.0, "2 Yr": 2.0, "3 Yr": 3.0,
    "5 Yr": 5.0, "7 Yr": 7.0, "10 Yr": 10.0, "20 Yr": 20.0, "30 Yr": 30.0,
}


@dataclass(frozen=True)
class RateCurve:
    """A zero curve of CONTINUOUSLY COMPOUNDED rates.

    Continuous compounding throughout, because that is what exp(-rT) means and
    because converting once at the boundary is safer than converting at every
    use.  Treasury publishes bond-equivalent (semi-annual) yields, so
    `load_treasury_curve` applies r_cc = 2*ln(1 + y/2) on the way in.
    """

    tenors: np.ndarray   # years, ascending
    rates: np.ndarray    # continuously compounded zero rates
    as_of: date | None = None
    source: str = "flat"

    def __post_init__(self):
        if len(self.tenors) != len(self.rates):
            raise ValueError("tenors and rates must have the same length")
        if len(self.tenors) == 0:
            raise ValueError("curve needs at least one point")
        if not np.all(np.diff(self.tenors) > 0):
            raise ValueError("tenors must be strictly ascending")

    @classmethod
    def flat(cls, rate: float, as_of: date | None = None) -> RateCurve:
        """A single-rate curve.  Explicit, so a hardcoded rate is visible."""
        return cls(np.array([1.0]), np.array([float(rate)]), as_of, source=f"flat({rate:.4%})")

    def rate(self, T):
        """Zero rate at T by linear interpolation, FLAT beyond the ends.

        Linear in rate-versus-tenor (rather than in log-discount) because with
        14 Treasury points the difference is immaterial, and because flat
        extrapolation of a rate is the conservative choice: it will not invent
        a negative discount factor for a 3-day option the way extrapolating a
        slope can.
        """
        T = np.asarray(T, dtype=float)
        return np.interp(T, self.tenors, self.rates)

    def discount(self, T):
        """D = exp(-r(T) * T)."""
        T = np.asarray(T, dtype=float)
        return np.exp(-self.rate(T) * np.maximum(T, 0.0))

    def __repr__(self):
        pts = ", ".join(f"{t:g}y={r:.3%}" for t, r in zip(self.tenors[:4], self.rates[:4]))
        return f"RateCurve({self.source}, as_of={self.as_of}, {pts}{', ...' if len(self.tenors) > 4 else ''})"


def _bey_to_continuous(y_pct: np.ndarray) -> np.ndarray:
    """Treasury bond-equivalent yield (percent, semi-annual) -> continuous.

    r_cc = 2 * ln(1 + y/2).  At 4% the difference is 4.00% -> 3.96%, i.e. 4bp.
    Small, but it is free to get right and it removes a systematic bias.
    """
    y = np.asarray(y_pct, dtype=float) / 100.0
    return 2.0 * np.log1p(y / 2.0)


def load_treasury_curve(
    as_of: date | str | pd.Timestamp | None = None,
    cache_dir: str | Path | None = "data/raw",
    timeout: float = 30.0,
) -> RateCurve:
    """Load the Treasury CMT yield curve for a date.

    Picks the most recent published date at or before `as_of`, so a weekend or
    holiday snapshot resolves to the previous session rather than failing.

    The CSV is cached per year under `cache_dir`.  Caching is not just a speed
    optimisation: an analysis that silently depends on a live HTTP call is not
    reproducible, and re-running it next month would quietly use a different
    curve and produce different numbers for the same snapshot.
    """
    ts = pd.Timestamp(as_of) if as_of is not None else pd.Timestamp.today()
    year = ts.year

    raw: str | None = None
    cache_path = Path(cache_dir) / f"treasury_yields_{year}.csv" if cache_dir else None
    if cache_path and cache_path.exists():
        raw = cache_path.read_text()
    else:
        import requests

        resp = requests.get(TREASURY_CSV_URL.format(year=year), timeout=timeout)
        resp.raise_for_status()
        raw = resp.text
        if cache_path:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(raw)

    df = pd.read_csv(io.StringIO(raw))
    df["Date"] = pd.to_datetime(df["Date"], format="%m/%d/%Y")
    on_or_before = df[df["Date"] <= ts.normalize()]
    if on_or_before.empty:
        raise ValueError(f"no Treasury curve published on or before {ts.date()}")
    row = on_or_before.sort_values("Date").iloc[-1]

    cols = [c for c in _TENOR_YEARS if c in df.columns and pd.notna(row[c])]
    tenors = np.array([_TENOR_YEARS[c] for c in cols], dtype=float)
    rates = _bey_to_continuous(np.array([row[c] for c in cols], dtype=float))
    order = np.argsort(tenors)

    return RateCurve(
        tenors=tenors[order],
        rates=rates[order],
        as_of=row["Date"].date(),
        source="treasury_cmt",
    )
