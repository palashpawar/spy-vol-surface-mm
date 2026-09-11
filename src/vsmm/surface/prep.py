"""Turn a raw option chain into a clean, fittable implied-volatility table.

This is the bridge between "13,296 quotes off a CDN" and "a surface you can
fit".  Most of the work is deciding what to THROW AWAY, and the decisions are
where the judgement lives.

ONE IV PER STRIKE, FROM THE OUT-OF-THE-MONEY SIDE
-------------------------------------------------
Every strike has a call and a put.  In theory they imply the same vol; in
practice you should only ever invert ONE of them, the out-of-the-money one:

  * All the vega is there.  A deep in-the-money option is almost entirely
    intrinsic value, so its price says almost nothing about vol -- inverting
    it recovers a number that reprices correctly and is still meaningless (see
    tests/test_implied_vol.py::test_recovered_vol_is_accurate_where_vega_is_meaningful).
  * All the liquidity is there.  OTM contracts carry the tight spreads and the
    open interest, because they are what people actually trade.
  * The early-exercise correction is smallest there.

So: strikes below the forward use the PUT, strikes above use the CALL.  The
in-the-money twin is redundant -- put-call parity determines it exactly from
the OTM price and the forward we already fitted.

WEIGHTING BY THE QUOTE'S OWN IV WIDTH
-------------------------------------
When fitting, each point is weighted by 1 / (iv_ask - iv_bid)^2.  This is more
honest than the usual vega weighting.  Vega weighting says "trust points where
price is sensitive to vol"; IV-width weighting says "trust points where the
MARKET has pinned the vol tightly", which is what we actually want to know.
The two agree near the money and diverge in the wings, where a low-vega
contract can still have a tight vol because its spread is a penny -- and where
a high-vega long-dated contract can be quoted 3 vol points wide.

QUALITY FILTERS
---------------
Each one exists because of a specific way a real chain lies to you:

  two_sided          A zero bid is not a price.  ~4.6% of SPY contracts.
  spread cap         A contract quoted $3.80 wide on a $2 mid carries no
                     information; its mid is the midpoint of ignorance.
  vega floor         Below this the vol is not resolvable from the quote.
  |standardised
   moneyness| cap    Strikes so far out that their vol is pure extrapolation.
                     Measured in units of the expiry's AT-THE-MONEY
                     sigma*sqrt(T) -- one standard deviation of the move the
                     market is pricing -- which is the only scale-free way to
                     say "far" across expiries.  Standardising by each quote's
                     OWN vol instead would defeat the filter, because wing vol
                     is precisely what is inflated out there.
  iv sanity          Rejects vols the solver could not bracket.

Everything filtered is COUNTED and reported in PrepDiagnostics, not silently
dropped.  A jump in a rejection count is the earliest warning that upstream
data has changed.  The counts RECONCILE:

    n_raw = window + one_sided + itm_twin + wide + iv_fail + low_vega
            + far_wing + kept

and tests/test_prep.py asserts it.  That matters more than it sounds: the
in-the-money twin alone is half the chain, so a gate that forgets to count
can hide a thousand quotes without changing any number anyone is watching.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..data.calendar import year_fraction
from ..pricing.black_scholes import black_greeks
from ..pricing.implied_vol import implied_vol
from .forward import de_americanize, imply_forward_curve, implied_spot

__all__ = ["PrepConfig", "PrepDiagnostics", "prepare_iv_table", "call_put_iv_consistency"]


@dataclass(frozen=True)
class PrepConfig:
    """Filter thresholds.  Defaults tuned on the live SPY chain."""

    min_T: float = 2.0 / 365.0          # drop same-day/next-day: T-error dominates
    max_T: float = 2.5                  # beyond this, liquidity is not real
    max_rel_spread: float = 0.50        # spread / mid
    max_abs_spread: float = 2.00        # dollars, for low-priced wings
    min_vega: float = 0.50              # 1 vol point must move price >= $0.005
    max_std_moneyness: float = 4.0      # |k| / (sigma*sqrt(T))
    min_iv: float = 0.01
    max_iv: float = 3.00
    de_americanise: bool = True
    convention: str = "calendar"


@dataclass
class PrepDiagnostics:
    """How many quotes died at each gate, and where."""

    n_raw: int = 0
    n_expiries_raw: int = 0
    n_dropped_expiry_window: int = 0
    n_dropped_one_sided: int = 0
    n_dropped_itm_twin: int = 0         # the redundant in-the-money leg; about
                                        # half the chain, and the biggest
                                        # category by far.  Counted rather than
                                        # assumed, so that n_raw reconciles.
    n_dropped_wide_spread: int = 0
    n_dropped_iv_failed: int = 0
    n_dropped_low_vega: int = 0
    n_dropped_far_wing: int = 0
    n_kept: int = 0
    n_expiries_kept: int = 0
    mean_early_premium: float = 0.0
    notes: list = field(default_factory=list)

    @property
    def retention(self) -> float:
        return self.n_kept / self.n_raw if self.n_raw else 0.0

    def __repr__(self):
        return (
            f"PrepDiagnostics(raw={self.n_raw:,} -> kept={self.n_kept:,} "
            f"({self.retention:.1%}), expiries {self.n_expiries_raw}->{self.n_expiries_kept}; "
            f"dropped: window={self.n_dropped_expiry_window:,} "
            f"one_sided={self.n_dropped_one_sided:,} itm_twin={self.n_dropped_itm_twin:,} "
            f"wide={self.n_dropped_wide_spread:,} "
            f"iv_fail={self.n_dropped_iv_failed:,} low_vega={self.n_dropped_low_vega:,} "
            f"far_wing={self.n_dropped_far_wing:,})"
        )


def _atm_iv(k, iv, ok):
    """Implied vol at the forward, interpolated from the two quotes that
    straddle it.

    Used as the yardstick for "how far out is this strike".  Interpolating
    rather than taking the nearest quote matters when the strike grid is
    coarse relative to the smile's curvature, which is the case at the front
    of the SPY chain: the closest listed strike to a 3-day forward can sit
    half a vol point off the true at-the-money level.  Outside the quoted
    range np.interp clamps to the end point, which is the nearest quote --
    the right fallback.
    """
    m = ok & np.isfinite(iv) & (iv > 0)
    if not m.any():
        return np.nan
    order = np.argsort(k[m])
    return float(np.interp(0.0, k[m][order], iv[m][order]))


def prepare_iv_table(
    snapshot,
    curve,
    config: PrepConfig | None = None,
    forwards: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, PrepDiagnostics]:
    """Build the tidy IV table that every downstream layer consumes.

    Returns (table, diagnostics).  One row per (expiry, strike), taken from
    the out-of-the-money side, with:

        T, strike, forward, discount, log_moneyness, std_moneyness
        mid, mid_euro, spread, iv, iv_bid, iv_ask, iv_spread
        total_var, vega, delta, weight, volume, open_interest

    `iv_bid` / `iv_ask` are the vols implied by the BID and the ASK.  They are
    not decoration: the market-making simulator needs the quote width in VOL
    terms to know what spread it is competing against, and `iv_spread` is the
    fitting weight.
    """
    cfg = config or PrepConfig()
    diag = PrepDiagnostics()

    q = snapshot.quotes
    diag.n_raw = len(q)
    diag.n_expiries_raw = int(q["expiry"].nunique())

    if forwards is None:
        forwards = imply_forward_curve(
            snapshot, curve, convention=cfg.convention, de_americanise=cfg.de_americanise
        )
    spot = float(forwards["spot_used"].iloc[0]) if "spot_used" in forwards else implied_spot(snapshot, curve)

    frames = []
    premium_sum, premium_n = 0.0, 0

    for expiry, grp in q.groupby("expiry", sort=True):
        T = float(year_fraction(snapshot.snapshot_ts, expiry, cfg.convention))
        if not (cfg.min_T <= T <= cfg.max_T) or expiry not in forwards.index:
            diag.n_dropped_expiry_window += len(grp)
            continue

        row = forwards.loc[expiry]
        F, D, r = float(row["forward"]), float(row["discount"]), float(row["rate"])
        qy = float(row["implied_div_yield"])

        g = grp.copy()
        # Gate 1: a genuine two-sided market.
        good = (g["bid"] > 0) & (g["ask"] > g["bid"])
        diag.n_dropped_one_sided += int((~good).sum())
        g = g[good]
        if g.empty:
            continue

        g["mid"] = 0.5 * (g["bid"] + g["ask"])
        g["spread"] = g["ask"] - g["bid"]

        # Gate 2: keep only the OUT-OF-THE-MONEY side of each strike.
        otm = np.where(g["strike"].to_numpy() < F, ~g["is_call"].to_numpy(), g["is_call"].to_numpy())
        diag.n_dropped_itm_twin += int((~otm).sum())
        g = g[otm]
        if g.empty:
            continue

        # Gate 3: spread cap.  Either test may pass -- a $0.05-wide quote on a
        # $0.06 option has a 83% relative spread but is still the tightest
        # market the tick size allows, so an absolute floor has to override.
        wide = (g["spread"] > cfg.max_rel_spread * g["mid"]) & (g["spread"] > 0.05)
        wide |= g["spread"] > cfg.max_abs_spread
        diag.n_dropped_wide_spread += int(wide.sum())
        g = g[~wide]
        if g.empty:
            continue

        K = g["strike"].to_numpy(float)
        is_call = g["is_call"].to_numpy(bool)
        mid = g["mid"].to_numpy(float)
        bid = g["bid"].to_numpy(float)
        ask = g["ask"].to_numpy(float)

        # De-Americanise the mid, and the bid/ask with the same correction.
        # Applying one premium to all three is deliberate: the early-exercise
        # value is a property of the CONTRACT, not of which side of the market
        # you are looking at, so subtracting a separately-computed premium
        # from each would inject spurious width into the IV spread.
        if cfg.de_americanise:
            spot_tree = F * np.exp(-(r - qy) * T)
            prem = np.zeros_like(mid)
            for side in (True, False):
                m = is_call == side
                if not m.any():
                    continue
                _, p_side, _ = de_americanize(mid[m], spot_tree, K[m], T, r, qy, side, F, D)
                prem[m] = p_side
            premium_sum += float(prem.sum())
            premium_n += int(prem.size)
        else:
            prem = np.zeros_like(mid)

        mid_e, bid_e, ask_e = mid - prem, bid - prem, ask - prem

        iv, vega_at = implied_vol(mid_e, F, K, T, D, is_call, return_vega=True)
        iv_bid = implied_vol(bid_e, F, K, T, D, is_call)
        iv_ask = implied_vol(ask_e, F, K, T, D, is_call)

        ok = np.isfinite(iv) & (iv > cfg.min_iv) & (iv < cfg.max_iv)
        diag.n_dropped_iv_failed += int((~ok).sum())

        low_vega = ok & (vega_at < cfg.min_vega)
        diag.n_dropped_low_vega += int(low_vega.sum())
        ok &= ~low_vega
        if not ok.any():
            continue

        k = np.log(K / F)
        # Standardise by THIS EXPIRY'S AT-THE-MONEY VOL, not by each quote's
        # own vol.  Dividing by the quote's own iv makes the cap useless: wing
        # vol is exactly what is inflated out there, so the denominator grows
        # with the distance you are trying to measure and the filter never
        # bites.  On the live SPY chain the own-iv version caps at 3.35 while
        # the same strikes sit 18 ATM-sigmas out.  One sigma has to mean the
        # same thing at every strike of an expiry, or it is not a ruler.
        atm_iv = _atm_iv(k, iv, ok)
        denom = atm_iv * np.sqrt(T) if np.isfinite(atm_iv) and atm_iv > 0 else np.nan
        std_mny = k / denom if np.isfinite(denom) else np.full_like(k, np.inf)
        far = ok & (np.abs(std_mny) > cfg.max_std_moneyness)
        diag.n_dropped_far_wing += int(far.sum())
        ok &= ~far
        if not ok.any():
            continue

        greeks = black_greeks(F, K, T, iv, D, is_call, spot=spot)

        # The IV spread is the fitting weight.  Where the bid or ask could not
        # be inverted (a bid of 0.01 on a wing contract often cannot), fall
        # back to a wide default so the point is kept but heavily discounted
        # rather than dropped -- those wing points are exactly where the
        # surface most needs anchoring.
        iv_spread = iv_ask - iv_bid
        iv_spread = np.where(np.isfinite(iv_spread) & (iv_spread > 0), iv_spread, 0.20)

        frames.append(
            pd.DataFrame({
                "expiry": expiry, "T": T, "strike": K, "is_call": is_call,
                "forward": F, "discount": D, "spot": spot,
                "log_moneyness": k, "std_moneyness": std_mny,
                "bid": bid, "ask": ask, "mid": mid, "mid_euro": mid_e,
                "spread": ask - bid, "early_premium": prem,
                "iv": iv, "iv_bid": iv_bid, "iv_ask": iv_ask, "iv_spread": iv_spread,
                "total_var": iv**2 * T,
                "vega": greeks.vega, "delta": greeks.delta, "gamma": greeks.gamma,
                "theta": greeks.theta,
                "volume": g["volume"].to_numpy(float),
                "open_interest": g["open_interest"].to_numpy(float),
                # Quoted depth.  Carried through because the market-making
                # simulator calibrates fill sizes and queue position to it
                # rather than inventing them; see vsmm.data.cboe on why this
                # feed was chosen.
                "bid_size": g["bid_size"].to_numpy(float),
                "ask_size": g["ask_size"].to_numpy(float),
                "cboe_iv": g["cboe_iv"].to_numpy(float),
                "weight": 1.0 / np.maximum(iv_spread, 1e-3) ** 2,
            })[ok].reset_index(drop=True)
        )

    if not frames:
        return pd.DataFrame(), diag

    table = pd.concat(frames, ignore_index=True).sort_values(["T", "strike"]).reset_index(drop=True)
    diag.n_kept = len(table)
    diag.n_expiries_kept = int(table["expiry"].nunique())
    diag.mean_early_premium = premium_sum / premium_n if premium_n else 0.0
    return table, diag


def call_put_iv_consistency(snapshot, curve, config: PrepConfig | None = None) -> pd.DataFrame:
    """Diagnostic: invert BOTH legs of each strike and compare.

    This is the sharpest available test of the forward, and the reason it is
    worth its runtime.  Put-call parity means that with the CORRECT forward,
    the call IV and the put IV at a given strike must agree.  Get the forward
    wrong and they split in OPPOSITE directions -- an antisymmetric signature
    that is unmistakable once you plot it, and that looks exactly like a real
    skew if you never check.

    So the sign structure of the residual localises the bug:
      * antisymmetric in moneyness  -> the forward is wrong
      * one-sided, growing with T   -> the early-exercise correction is off
      * symmetric and noisy         -> just quote noise, nothing to fix

    Returns one row per strike with iv_call, iv_put and their difference.
    """
    cfg = config or PrepConfig()
    forwards = imply_forward_curve(
        snapshot, curve, convention=cfg.convention, de_americanise=cfg.de_americanise
    )
    rows = []
    for expiry, grp in snapshot.quotes.groupby("expiry", sort=True):
        T = float(year_fraction(snapshot.snapshot_ts, expiry, cfg.convention))
        if not (cfg.min_T <= T <= cfg.max_T) or expiry not in forwards.index:
            continue
        r0 = forwards.loc[expiry]
        F, D, r, qy = (float(r0[c]) for c in ("forward", "discount", "rate", "implied_div_yield"))

        g = grp[(grp["bid"] > 0) & (grp["ask"] > grp["bid"])].copy()
        g["mid"] = 0.5 * (g["bid"] + g["ask"])
        piv = g.pivot_table(index="strike", columns="is_call", values="mid")
        piv = piv.dropna()
        if piv.empty or True not in piv.columns or False not in piv.columns:
            continue
        K = piv.index.to_numpy(float)
        C, P = piv[True].to_numpy(float), piv[False].to_numpy(float)

        if cfg.de_americanise:
            spot_tree = F * np.exp(-(r - qy) * T)
            C, _, _ = de_americanize(C, spot_tree, K, T, r, qy, True, F, D)
            P, _, _ = de_americanize(P, spot_tree, K, T, r, qy, False, F, D)

        iv_c, vc = implied_vol(C, F, K, T, D, True, return_vega=True)
        iv_p, vp = implied_vol(P, F, K, T, D, False, return_vega=True)
        rows.append(pd.DataFrame({
            "expiry": expiry, "T": T, "strike": K, "log_moneyness": np.log(K / F),
            "iv_call": iv_c, "iv_put": iv_p, "iv_diff": iv_c - iv_p,
            "vega_call": vc, "vega_put": vp,
        }))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
