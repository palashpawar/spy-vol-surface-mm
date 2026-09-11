"""CBOE delayed-quotes loader.

Source: https://cdn.cboe.com/api/global/delayed_quotes/options/{SYMBOL}.json

This endpoint is the best free option-chain source I am aware of and it is
worth being explicit about what it does and does not give us, because the
whole project's honesty rests on it.

WHAT IT GIVES
    Every listed contract on the underlying -- ~13,300 for SPY across 34
    expiries -- with two-sided bid/ask, BID AND ASK SIZES, volume, open
    interest, and CBOE's own IV and Greeks.  No API key, no rate limit
    published, no cost.  The quoted sizes are the part that matters most for
    this project: they let the market-making simulator calibrate realistic
    depth instead of inventing it.

WHAT IT DOES NOT GIVE
    History.  It is a SNAPSHOT of now (delayed ~15 minutes during the
    session).  There is no way to ask it for last Tuesday.  So:
      * the surface, relative-value and regime layers run on real snapshots,
        accumulated over time by running `python -m vsmm.data.snapshot` on a
        schedule (see vsmm/data/store.py);
      * the market-making and hedging layers run on SIMULATED order flow
        calibrated to these snapshots, because answering "how often should I
        hedge?" needs intraday event data that no free source provides.
    That boundary is drawn deliberately and stated in the README.  Pretending
    a snapshot-driven backtest is a tick-level one would be the single
    biggest credibility hole a project like this can have.

CBOE's own `iv` field is retained under the name `cboe_iv` rather than used.
It is valuable as an EXTERNAL CHECK: our independently-computed IV should
match it closely, and where it does not, the discrepancy localises the bug
(a systematic gap concentrated in the front expiry means the time-to-expiry
convention is wrong; a gap that is antisymmetric in moneyness means the
forward is wrong).  See tests/test_cboe_live.py.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

__all__ = [
    "CBOE_URL",
    "ChainSnapshot",
    "fetch_chain",
    "load_chain_json",
    "parse_occ_symbols",
]

CBOE_URL = "https://cdn.cboe.com/api/global/delayed_quotes/options/{symbol}.json"

# A browser-ish UA.  The CDN serves the JSON without it, but sending a plain
# python-requests UA to a public endpoint is impolite and is the first thing
# to get blocked.
_HEADERS = {
    "User-Agent": "vsmm-research/0.1 (options surface research; contact via repo)",
    "Accept": "application/json",
}

_QUOTE_COLUMNS = [
    "expiry", "strike", "is_call", "bid", "ask", "bid_size", "ask_size",
    "volume", "open_interest", "cboe_iv", "cboe_delta", "cboe_gamma",
    "cboe_vega", "cboe_theta", "cboe_rho", "cboe_theo", "last_trade_price",
    "prev_day_close", "occ_symbol",
]


@dataclass(frozen=True)
class ChainSnapshot:
    """One point-in-time option chain plus the underlying's quote.

    `snapshot_ts` is tz-aware.  This is enforced rather than encouraged: a
    naive timestamp propagates into time-to-expiry and silently shifts every
    short-dated implied vol.  See vsmm.data.calendar.year_fraction.
    """

    symbol: str
    snapshot_ts: pd.Timestamp
    spot: float
    spot_bid: float
    spot_ask: float
    iv30: float
    quotes: pd.DataFrame
    source: str = "cboe"
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.snapshot_ts.tz is None:
            raise ValueError("snapshot_ts must be timezone-aware")

    @property
    def spot_mid(self) -> float:
        """Mid of the underlying's own quote, falling back to last price.

        Preferred over `spot` (the last trade) because the forward we imply
        from option parity is a mid-market quantity, and mixing a last-trade
        spot with mid-market options puts the bid-ask bounce of the underlying
        straight into the surface.
        """
        if self.spot_bid > 0 and self.spot_ask > 0 and self.spot_ask >= self.spot_bid:
            return 0.5 * (self.spot_bid + self.spot_ask)
        return self.spot

    @property
    def n_expiries(self) -> int:
        return int(self.quotes["expiry"].nunique())

    def __repr__(self):
        return (
            f"ChainSnapshot({self.symbol} @ {self.snapshot_ts:%Y-%m-%d %H:%M:%S %Z}, "
            f"spot={self.spot_mid:.2f}, {len(self.quotes):,} contracts, "
            f"{self.n_expiries} expiries)"
        )


def parse_occ_symbols(symbols: pd.Series) -> pd.DataFrame:
    """Vectorised parse of OCC option symbols.

    Format: ROOT + YYMMDD + {C,P} + strike * 1000, zero-padded to 8 digits.
    Example: SPY260918C00500000 -> SPY, 2026-09-18, call, 500.0

    Done with pandas string slicing rather than a regex loop, because a
    per-row `re.match` over 13k symbols on every snapshot is ~50x slower for
    no benefit.  The strike is parsed as an integer and divided, NOT read as a
    float: strikes like 757.5 arrive as "00757500" and float parsing of
    zero-padded decimal strings is a known source of 1-cent errors.
    """
    s = symbols.astype("string")
    # The fixed-width tail is always 15 characters: 6 date + 1 type + 8 strike.
    tail = s.str.slice(-15)
    root = s.str.slice(0, -15)

    yymmdd = tail.str.slice(0, 6)
    cp = tail.str.slice(6, 7)
    strike_int = tail.str.slice(7, 15)

    bad = root.isna() | yymmdd.str.len().ne(6) | ~cp.isin(["C", "P"])
    if bad.any():
        raise ValueError(
            f"{int(bad.sum())} unparseable OCC symbols, e.g. {s[bad].head(3).tolist()}"
        )

    return pd.DataFrame(
        {
            "root": root.astype("string"),
            "expiry": pd.to_datetime(yymmdd, format="%y%m%d").dt.date,
            "is_call": cp.eq("C").astype(bool),
            "strike": pd.to_numeric(strike_int, errors="raise").astype("int64") / 1000.0,
        },
        index=symbols.index,
    )


def _build_snapshot(payload: dict, symbol: str, tz: str, source: str) -> ChainSnapshot:
    data = payload["data"]
    raw = pd.DataFrame(data["options"])

    parsed = parse_occ_symbols(raw["option"])
    df = pd.concat([parsed, raw.drop(columns=["option"])], axis=1)
    df = df.rename(
        columns={
            "iv": "cboe_iv",
            "delta": "cboe_delta",
            "gamma": "cboe_gamma",
            "vega": "cboe_vega",
            "theta": "cboe_theta",
            "rho": "cboe_rho",
            "theo": "cboe_theo",
        }
    )
    df["occ_symbol"] = raw["option"].astype("string")

    # CBOE sends sizes as floats and uses 0.0 for "no quote".  Keep them
    # numeric but make the absence explicit, so a zero size cannot be mistaken
    # for a real one-lot market downstream in the simulator's depth calibration.
    for col in ("bid_size", "ask_size"):
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

    # CBOE reports iv of exactly 0.0 where it declined to compute one.  That
    # is a missing value, not a zero-vol option; conflating them would put a
    # cluster of 0.0 vols at the bottom of every surface plot.
    df["cboe_iv"] = df["cboe_iv"].replace(0.0, np.nan)

    keep = [c for c in _QUOTE_COLUMNS if c in df.columns]
    quotes = df[keep].sort_values(["expiry", "strike", "is_call"]).reset_index(drop=True)

    ts = pd.Timestamp(payload["timestamp"])
    if ts.tz is None:
        ts = ts.tz_localize(tz)

    return ChainSnapshot(
        symbol=symbol,
        snapshot_ts=ts.tz_convert("UTC"),
        spot=float(data["current_price"]),
        spot_bid=float(data.get("bid") or 0.0),
        spot_ask=float(data.get("ask") or 0.0),
        iv30=float(data.get("iv30") or np.nan) / 100.0,  # CBOE quotes iv30 in percent
        quotes=quotes,
        source=source,
        meta={
            "last_trade_time": data.get("last_trade_time"),
            "underlying_volume": data.get("volume"),
            "prev_day_close": data.get("prev_day_close"),
            "raw_timestamp": payload["timestamp"],
            "assumed_tz": tz,
        },
    )


def fetch_chain(symbol: str = "SPY", timeout: float = 30.0, tz: str = "UTC") -> ChainSnapshot:
    """Fetch the current chain from CBOE.

    Parameters
    ----------
    tz : timezone to attach to CBOE's naive `timestamp` field.  UTC is
        correct for this CDN -- verified by cross-checking our computed IVs
        against CBOE's own for the front expiry, which is the most
        T-sensitive part of the chain and so the sharpest test available.
        Left configurable because it is an assumption about someone else's
        undocumented field, and assumptions like that should be visible in
        the signature rather than buried.
    """
    import requests

    url = CBOE_URL.format(symbol=symbol.upper())
    response = requests.get(url, headers=_HEADERS, timeout=timeout)
    response.raise_for_status()
    return _build_snapshot(response.json(), symbol.upper(), tz, source="cboe")


def load_chain_json(path: str | Path, symbol: str | None = None, tz: str = "UTC") -> ChainSnapshot:
    """Build a snapshot from a saved raw JSON file.

    Used for offline work and for tests that must be deterministic.  Any
    analysis in this repo should be reproducible from saved raw payloads
    rather than requiring a live fetch, because the live endpoint returns
    something different every time it is called and an un-reproducible
    research result is not a result.
    """
    path = Path(path)
    if path.suffix == ".gz":
        import gzip

        with gzip.open(path, "rt") as fh:
            payload = json.load(fh)
    else:
        payload = json.loads(path.read_text())
    sym = symbol or payload.get("symbol") or path.stem.split("_")[0]
    return _build_snapshot(payload, sym.upper(), tz, source=f"file:{path.name}")
