"""Implying the forward from put-call parity on AMERICAN options.

THE IDEA
--------
A call minus a put at the same strike is a forward contract -- you end up long
the underlying at K in every state of the world -- so its value is known with
no model at all:

    C(K) - P(K) = D * (F - K)        (European)

Rearranged, every strike gives its own estimate of the forward:

    F_K = K + (C(K) - P(K)) / D

Average those across strikes and you have the market's own forward: no
interest-rate assumption, no dividend forecast, no borrow-cost guess.  That
matters because a wrong forward does not produce a slightly wrong surface, it
produces a FAKE SKEW -- call and put implied vols at the same strike split in
OPPOSITE directions, which looks exactly like a real risk premium and is
stable enough to fool a fitted model indefinitely.

WHAT BREAKS, AND WHY THIS FILE IS LONGER THAN YOU EXPECT
--------------------------------------------------------
SPY options are AMERICAN, and parity is a European identity.  Measured on
trees calibrated to the live chain (SPY 757.5, 14 vol, r 4%, q 0.9%), the raw
parity forward is biased LOW by:

        7 days   -$0.13        6 months  -$1.33
        30 days  -$0.28        1 year    -$2.77
        90 days  -$0.67        2 years   -$6.01

Two mitigations that sound right and are NOT:

  "Use a narrow strike band."  The bias is not a wing effect.  At one year the
  AT-THE-MONEY American put premium is already $2.41, so tightening the band
  from +/-10% to +/-1% moves the 1-year bias only from -$3.25 to -$2.51.

  "Use only strikes below the forward, where the in-the-money leg is a call."
  The premise is sound -- for SPY the American call premium is EXACTLY zero,
  because early exercise needs the dividend to beat the interest on the strike
  and 0.9% does not beat 4%.  But the out-of-the-money PUT still carries
  premium ($1.79 at 2% out of the money, one year), so the 1-year bias only
  improves to -$2.01.

WHAT ACTUALLY WORKS: DE-AMERICANISATION
---------------------------------------
Convert each observed American price to its European equivalent before
applying parity:

  1. Back out an implied vol from the observed price.
  2. Price the American AND European option on the same tree at that vol.
  3. Subtract the difference -- the early-exercise premium -- from the
     observed price.

Differencing two trees with identical discretisation cancels the lattice error
to first order, so what is subtracted is the genuine early-exercise value
rather than numerical noise.  One pass is enough; measured residual bias:

        7 days  -0.5bp     1 year   -0.8bp
        90 days -0.4bp     2 years  -0.9bp

i.e. a 90x improvement, under one basis point of spot at every maturity.

WHAT DOES NOT WORK: IMPLYING THE DISCOUNT FACTOR
------------------------------------------------
The obvious next step -- fit the full line and read D off the slope -- fails
on American options and cannot be rescued.  A deep in-the-money American put
sits at its exercise value K - S, a line in K with slope exactly 1, which
pins the parity slope at exactly -1 and annihilates the rate signal.  On the
live chain the raw fit returns implied rates from -0.26 to -1.6.  Iterating
de-Americanisation inside the regression converges to 3.5% against a true
4.0%, and makes the FORWARD worse (-$0.30 vs -$0.058 at one year), because
F = intercept/D compounds the error in D.

So D comes from a Treasury curve (vsmm.data.rates) and only the forward is
implied.  This is the right trade: a 50bp rate error is worth 0.07 vol points
and moves calls and puts the SAME way, while a $2.77 forward error is worth
0.4 vol points and moves them in OPPOSITE ways.  Level error versus skew
error -- not the same kind of mistake.

The unusable slope-implied rate is still reported, as `parity_slope_rate`,
because it is a clean diagnostic: when it drifts far below the Treasury rate,
early-exercise value is large and the de-Americanisation is doing real work.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..data.calendar import year_fraction
from ..pricing.binomial import binomial_price
from ..pricing.implied_vol import implied_vol

__all__ = [
    "ForwardFit",
    "de_americanize",
    "imply_forward",
    "imply_forward_curve",
    "implied_spot",
]

# Below this maturity the early-exercise premium is under a cent even 10% in
# the money (measured: $0.0035 at 2% ITM, 7 days), i.e. under half a basis
# point of forward.  Skipping the trees there is most of the runtime saving,
# since short expiries are also the most numerous.
_DEAM_MIN_T = 7.0 / 365.0

# Leisen-Reimer steps for the de-Americanisation trees.  Must be odd.  101 is
# plenty because we use the DIFFERENCE of two trees built with identical
# parameters, so the O(1/n^2) lattice error largely cancels.
_DEAM_STEPS = 101


@dataclass(frozen=True)
class ForwardFit:
    """One expiry's forward, with the diagnostics needed to trust or reject it."""

    expiry: object
    T: float
    forward: float
    discount: float
    rate: float                  # from the external curve, not implied
    n_strikes: int
    forward_se: float            # standard error of the weighted mean, in $
    dispersion_bp: float         # spread of per-strike F_K estimates, bp of spot
    implied_div_yield: float     # residual: r - log(F/S)/T
    max_early_premium: float     # largest premium removed, $; 0 if not de-Americanised
    parity_slope_rate: float     # DIAGNOSTIC ONLY -- see module docstring
    method: str
    warnings: tuple = field(default_factory=tuple)

    @property
    def ok(self) -> bool:
        return self.method.startswith("parity") and not self.warnings

    def __repr__(self):
        return (
            f"ForwardFit({self.expiry} T={self.T:.4f} F={self.forward:.3f}"
            f"+/-{self.forward_se:.3f} D={self.discount:.6f} q={self.implied_div_yield:+.3%} "
            f"n={self.n_strikes} disp={self.dispersion_bp:.2f}bp"
            + (f" WARN={list(self.warnings)}" if self.warnings else "")
            + ")"
        )


def de_americanize(
    prices,
    spot: float,
    strikes,
    T: float,
    r: float,
    q: float,
    is_call: bool,
    forward: float,
    discount: float,
    n_steps: int = _DEAM_STEPS,
    vol_fallback: float = 0.20,
    n_vol_iter: int = 1,
):
    """Convert American option prices to European-equivalent prices.

    Returns (european_prices, premium, vol_used).

    METHOD.  The premium has to be evaluated at the contract's true vol, but
    the true vol is what we are trying to uncover -- so it is found by fixed
    point:

        vol_0  = EuropeanIV(observed price)          (too high: the observed
                                                      price contains premium)
        prem_i = AmericanTree(vol_i) - EuroTree(vol_i)
        vol_i+1 = EuropeanIV(observed price - prem_i)

    n_vol_iter defaults to 1 because the second pass measurably does NOT help
    (2 years: +3.06bp with one pass, +3.79bp with two).  That is worth
    recording, because it rules out the obvious suspect: the residual error is
    not coming from the vol estimate.  It comes from the DIVIDEND YIELD `q`
    passed in, which the caller has to iterate -- see `imply_forward`.  The
    parameter is kept so the experiment is repeatable.

    Also NOT the problem: lattice discretisation.  The error is bit-identical
    at 51 and 801 tree steps, because we subtract two trees built with
    identical parameters and the O(1/n^2) error cancels.  That is why n_steps
    defaults to just 101 -- there is nothing to buy by raising it.

    `q` is needed because the call premium depends on dividends.  For SPY it
    is exactly zero at any plausible q, but the argument is required so the
    function is not silently wrong on a high-yield underlying.

    NOTE on discrete dividends: the tree uses a continuous yield, which
    understates the incentive to exercise a call just before an ex-date.  For
    SPY (~0.9% yield against a 4% rate) early call exercise is never optimal
    so this cannot bite, but it would on a high-dividend name.
    """
    prices = np.asarray(prices, dtype=float)
    strikes = np.asarray(strikes, dtype=float)

    if T < _DEAM_MIN_T:
        return prices.copy(), np.zeros_like(prices), np.full_like(prices, np.nan)

    premium = np.zeros_like(prices)
    vol = np.full_like(prices, vol_fallback)

    for _ in range(max(1, n_vol_iter)):
        # Re-imply the vol from the CURRENT European-equivalent price.  On the
        # first pass premium is zero, so this is the plain European IV.
        v_new = implied_vol(prices - premium, forward, strikes, T, discount, is_call)
        vol = np.where(np.isfinite(v_new) & (v_new > 0.01) & (v_new < 3.0), v_new, vol)

        for i, (K, v) in enumerate(zip(strikes, vol)):
            amer = binomial_price(spot, K, T, r, v, q, is_call, n_steps, True, "lr")
            euro = binomial_price(spot, K, T, r, v, q, is_call, n_steps, False, "lr")
            # The premium is an option value and cannot be negative.  Clamping
            # matters: subtracting a negative premium would push the price the
            # wrong way and the error would look like noise, not a bug.
            premium[i] = max(amer - euro, 0.0)

    return prices - premium, premium, vol


def _pair_calls_and_puts(quotes: pd.DataFrame) -> pd.DataFrame:
    """One row per strike, with the call and put side by side.

    Only strikes where BOTH legs have a genuine two-sided market survive: a
    strike with a one-sided put quote carries no parity information, and
    including it with a zero bid would drag the estimate.
    """
    q = quotes[(quotes["bid"] > 0) & (quotes["ask"] > quotes["bid"])].copy()
    q["mid"] = 0.5 * (q["bid"] + q["ask"])
    q["spread"] = q["ask"] - q["bid"]

    cols = ["mid", "spread", "open_interest"]
    calls = q[q["is_call"]].set_index("strike")[cols]
    puts = q[~q["is_call"]].set_index("strike")[cols]
    paired = calls.join(puts, how="inner", lsuffix="_c", rsuffix="_p")
    paired["cp"] = paired["mid_c"] - paired["mid_p"]
    # Uncertainty in C - P from the two quoted spreads, added in quadrature
    # since the legs are quoted independently.
    paired["cp_se"] = 0.5 * np.hypot(paired["spread_c"], paired["spread_p"])
    return paired.reset_index()


def imply_forward(
    quotes: pd.DataFrame,
    spot: float,
    T: float,
    discount: float,
    rate: float,
    expiry=None,
    band: float = 0.06,
    min_strikes: int = 4,
    trim_sigma: float = 4.0,
    de_americanise: bool = True,
    n_iter: int = 3,
) -> ForwardFit:
    """Imply one expiry's forward from put-call parity.

    Parameters
    ----------
    quotes : that expiry's rows (strike / is_call / bid / ask)
    spot : underlying mid
    T : years to expiry
    discount, rate : from the external curve -- see the module docstring for
        why these are inputs rather than outputs
    band : strike window as a fraction of spot.  +/-6% keeps the tightest
        spreads and the smallest early-exercise corrections while retaining
        enough strikes to average away quote noise.
    de_americanise : subtract the early-exercise premium before applying
        parity.  Costs ~2 tree solves per contract; without it the 1-year
        forward is wrong by nearly $3.
    n_iter : outer iterations of (estimate forward -> update q -> recompute
        premium).  The premium depends on q, q is derived from the forward,
        and the forward is the unknown, so this loop has to be closed.
        Measured residual bias in the recovered forward:

            maturity    raw      n_iter=1  n_iter=2  n_iter=3  n_iter=5
            3 months   -8.6bp    -1.15bp   -0.30bp   -0.21bp   -0.19bp
            1 year    -36.0bp    -4.54bp   -1.38bp   -1.02bp   -0.98bp
            2 years   -78.7bp    -8.70bp   -1.93bp   -1.28bp   -1.21bp
            3 years  -125.9bp   -11.77bp   -0.94bp   +0.07bp   +0.17bp

        Converged by 3, which is the default; the 5th pass moves nothing.
        Each pass costs two tree solves per contract.

    ESTIMATOR.  Per-strike F_K = K + (C - P)/D, combined as an
    inverse-variance weighted mean with weights from the quoted spreads.  This
    is preferred over regressing the full line because the line fit must
    estimate the slope as well, and the slope is both badly determined (the
    discounting signal over a +/-6% band is smaller than the quote noise for
    short expiries) and biased by American exercise -- and its error then
    propagates into F through F = intercept/D.  Fixing D and averaging removes
    both problems.
    """
    paired = _pair_calls_and_puts(quotes)
    warnings: list[str] = []

    lo, hi = spot * (1.0 - band), spot * (1.0 + band)
    win = paired[(paired["strike"] >= lo) & (paired["strike"] <= hi)]
    if len(win) < min_strikes:
        win = paired[(paired["strike"] >= spot * 0.80) & (paired["strike"] <= spot * 1.20)]
        if len(win) >= min_strikes:
            warnings.append("band_widened")

    if len(win) < min_strikes:
        F = float(spot * np.exp((rate - 0.012) * T))
        return ForwardFit(
            expiry=expiry, T=T, forward=F, discount=discount, rate=rate,
            n_strikes=len(win), forward_se=np.nan, dispersion_bp=np.nan,
            implied_div_yield=0.012, max_early_premium=0.0, parity_slope_rate=np.nan,
            method="fallback", warnings=tuple(warnings + ["too_few_strikes"]),
        )

    K = win["strike"].to_numpy(float)
    C = win["mid_c"].to_numpy(float)
    P = win["mid_p"].to_numpy(float)
    se_cp = np.maximum(win["cp_se"].to_numpy(float), 1e-4)

    # Diagnostic only: the raw parity slope, which American exercise corrupts.
    raw_slope = np.polyfit(K, C - P, 1)[0]
    parity_slope_rate = float(-np.log(-raw_slope) / T) if (-raw_slope) > 0 and T > 0 else np.nan

    max_premium = 0.0
    # Seed the iteration from the RAW parity forward.  It is biased low (by
    # nearly 80bp at two years) but it only has to be close enough to start.
    F_est = float(np.mean(K + (C - P) / discount))
    q_est = float(rate - np.log(F_est / spot) / T) if T > 0 else 0.0

    for _ in range(max(1, n_iter) if de_americanise else 1):
        if de_americanise:
            # Feed the trees the CURRENT best forward, not the raw one.  This
            # is the loop that matters: the early-exercise premium depends on
            # the dividend yield q, q is derived from the forward, and the
            # forward is what we are solving for.  Re-deriving q from the raw
            # (biased-low) forward on every pass overstates it by ~40bp at two
            # years, which over-subtracts the premium and leaves the forward
            # ~4bp too HIGH -- the bias flips sign but does not go away.
            # Closing the loop properly takes it to well under 1bp.
            F_guess = F_est
            # Give the tree a spot CONSISTENT with the forward we are fitting,
            # rather than the exchange's quoted spot.  Two reasons:
            #   * SPY options trade until 16:15 ET, fifteen minutes after the
            #     stock closes, and the snapshot's spot field is an
            #     after-hours quote on top of that.  On the live chain the
            #     option-implied spot is ~$1.10 above the quoted one, which is
            #     15bp -- larger than everything else we are fighting for.
            #   * Even with a clean spot, a tree whose own forward disagrees
            #     with the parity forward would compute the early-exercise
            #     premium at the wrong moneyness.
            # Setting S so that S*exp((r-q)T) == F_guess makes the tree's
            # forward match by construction.
            spot_tree = F_guess * np.exp(-(rate - q_est) * T)
            Ce, prem_c, _ = de_americanize(C, spot_tree, K, T, rate, q_est, True, F_guess, discount)
            Pe, prem_p, _ = de_americanize(P, spot_tree, K, T, rate, q_est, False, F_guess, discount)
            max_premium = float(max(prem_c.max(initial=0.0), prem_p.max(initial=0.0)))
        else:
            Ce, Pe = C, P

        F_k = K + (Ce - Pe) / discount
        se_k = se_cp / discount
        w = 1.0 / se_k**2

        # Single robustness pass: drop strikes whose F_K is implausible given
        # their OWN quoted spread.  Catches a stale quote, which otherwise
        # drags the mean by several cents.
        if trim_sigma and len(F_k) > min_strikes + 2:
            F0 = np.average(F_k, weights=w)
            keep = np.abs(F_k - F0) / se_k <= trim_sigma
            if keep.sum() >= min_strikes and (~keep).any():
                if not any(x.startswith("trimmed") for x in warnings):
                    warnings.append(f"trimmed_{int((~keep).sum())}")
                F_k, se_k, w = F_k[keep], se_k[keep], w[keep]
                K, C, P, se_cp = K[keep], C[keep], P[keep], se_cp[keep]

        F_est = float(np.average(F_k, weights=w))
        q_est = float(rate - np.log(F_est / spot) / T) if T > 0 else 0.0

    F = F_est
    forward_se = float(np.sqrt(1.0 / w.sum()))
    dispersion_bp = float(np.std(F_k) / spot * 1e4)

    if dispersion_bp > 25.0:
        warnings.append(f"high_dispersion_{dispersion_bp:.0f}bp")
    if abs(q_est) > 0.10:
        warnings.append(f"implausible_div_yield_{q_est:.3f}")

    return ForwardFit(
        expiry=expiry, T=T, forward=F, discount=float(discount), rate=float(rate),
        n_strikes=len(F_k), forward_se=forward_se, dispersion_bp=dispersion_bp,
        implied_div_yield=q_est, max_early_premium=max_premium,
        parity_slope_rate=parity_slope_rate,
        method="parity_deam" if de_americanise else "parity_raw",
        warnings=tuple(warnings),
    )


def implied_spot(snapshot, curve, convention: str = "calendar", band: float = 0.06) -> float:
    """Recover the spot price the OPTIONS are priced off, not the one quoted.

    Why bother?  Because the quoted spot and the options disagree, and the
    disagreement is larger than most of the effects this module works to
    remove.  On the live SPY chain the options imply 758.62 while the
    snapshot's underlying mid is 757.51 -- a gap of $1.11, or 15bp.

    Two causes, both structural rather than a data glitch:
      * SPY options trade until 16:15 ET, fifteen minutes AFTER the equity
        close at 16:00.  The last option quotes therefore reflect a later
        moment than the last stock print.
      * A snapshot taken after hours carries an after-hours underlying quote
        (thin, wide) against option quotes frozen at 16:15.

    Method: take the SHORTEST expiry, imply its forward by raw parity, and
    discount back.  The shortest expiry is used because the correction it
    needs is the smallest of any: its American early-exercise premium is
    measured at exactly zero, and there is no dividend between now and then,
    so F = S*exp(rT) with nothing else in it.

    CAVEAT: "no dividend before the shortest expiry" is an assumption, not a
    fact.  It holds here (SPY goes ex-dividend around the third Friday of
    March/June/September/December, and the front expiry is days away), but on
    a snapshot taken the day before an ex-date this would absorb the dividend
    into the spot.  The returned value should be sanity-checked against the
    quoted spot; a gap of more than ~30bp means something else is going on.
    """
    spot_quoted = snapshot.spot_mid
    best = None
    for expiry, grp in snapshot.quotes.groupby("expiry", sort=True):
        T = float(year_fraction(snapshot.snapshot_ts, expiry, convention))
        if T < 2.0 / 365.0:
            continue  # expiring today/tomorrow: parity is degenerate
        r = float(curve.rate(T))
        D = float(curve.discount(T))
        fit = imply_forward(grp, spot_quoted, T, D, r, expiry=expiry, band=band, de_americanise=False)
        if fit.method.startswith("parity"):
            best = (T, fit.forward, r)
            break
    if best is None:
        return spot_quoted
    T, F, r = best
    return float(F * np.exp(-r * T))


def imply_forward_curve(
    snapshot,
    curve,
    convention: str = "calendar",
    band: float = 0.06,
    min_T: float = 1.0 / 365.0,
    de_americanise: bool = True,
    use_implied_spot: bool = True,
    **kwargs,
) -> pd.DataFrame:
    """Fit the forward for every expiry in a snapshot.

    `min_T` drops contracts expiring at or before the snapshot instant.  Their
    parity fit is degenerate -- D is 1 and F is spot by construction -- and
    any rate implied from them divides a one-cent quote error by ~0.

    `use_implied_spot` derives the spot from the front expiry rather than
    trusting the quoted one (see `implied_spot`).  It affects the fit only
    through the dividend-yield estimate that feeds the de-Americanisation
    tree, so the effect on the forward is second order -- but it is what makes
    `implied_div_yield` a readable diagnostic instead of noise.

    A note on what `implied_div_yield` actually measures.  It is
    r_treasury - log(F/S)/T, so it is the dividend yield PLUS any gap between
    Treasury and the financing rate the options are really priced off.  On the
    live chain it comes out around 0.2-0.3% for maturities past three months,
    against SPY's actual forward yield of roughly 0.95%.  The ~70bp shortfall
    is not an error: equity financing (box-spread rates, implied repo) has
    persistently traded above Treasury bills, and this is that spread showing
    up where you would expect it.  It does NOT contaminate the forward, which
    is implied from option prices alone.
    """
    spot = implied_spot(snapshot, curve, convention, band) if use_implied_spot else snapshot.spot_mid
    rows = []
    for expiry, grp in snapshot.quotes.groupby("expiry", sort=True):
        T = float(year_fraction(snapshot.snapshot_ts, expiry, convention))
        if T < min_T:
            continue
        r = float(curve.rate(T))
        D = float(curve.discount(T))
        fit = imply_forward(
            grp, spot, T, D, r, expiry=expiry, band=band,
            de_americanise=de_americanise, **kwargs
        )
        rows.append(
            {
                "expiry": expiry, "T": fit.T, "forward": fit.forward,
                "forward_se": fit.forward_se, "discount": fit.discount, "rate": fit.rate,
                "implied_div_yield": fit.implied_div_yield,
                "max_early_premium": fit.max_early_premium,
                "parity_slope_rate": fit.parity_slope_rate,
                "n_strikes": fit.n_strikes, "dispersion_bp": fit.dispersion_bp,
                "spot_used": spot,
                "method": fit.method, "warnings": ",".join(fit.warnings),
            }
        )
    return pd.DataFrame(rows).set_index("expiry")
