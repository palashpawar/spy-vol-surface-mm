"""Inverting option prices to implied volatility.

The core routine is a VECTORISED SAFEGUARDED NEWTON solver.  The design is
driven by what real option chains actually look like rather than by what is
elegant, so it is worth spelling out the failure modes it defends against.

Why not plain Newton?
    Newton's step is  sigma <- sigma - (price(sigma) - target) / vega(sigma).
    For a deep out-of-the-money contract vega underflows to ~0, the step
    explodes, and the iteration leaves any sensible range on the first pass.
    On a real SPY chain a meaningful fraction of the 13k listed contracts are
    far enough out of the money for this to happen.

Why not plain bisection?
    It always works but needs ~50 iterations for 1e-12 accuracy.  We invert
    every contract on every snapshot, so the 5-10x speedup from taking Newton
    steps where they are safe is worth having.

Why not scipy.optimize.brentq?
    It is scalar-only.  Looping it over 13k contracts in Python costs ~100x
    more than one vectorised pass.  `implied_vol_brent` is provided anyway, as
    an independent reference implementation to test the fast path against.

The safeguarded scheme keeps a bracket [lo, hi] that is guaranteed to contain
the root (guaranteed because price is strictly increasing in vol -- see
tests/test_black_scholes.py::test_price_is_monotone_increasing_in_vol), takes
the Newton step when it lands inside the bracket and vega is above a floor,
and bisects otherwise.  It inherits Newton's speed and bisection's
unconditional convergence.

No-arbitrage screening happens BEFORE any iteration.  A price outside
[intrinsic, forward] has no implied vol at all -- not a hard one, none -- and
the honest return value is nan.  Silently clamping such quotes to 0.001 or
5.0 vol would inject fake outliers straight into the surface fit, which is
the sort of bug that produces a beautiful backtest of nothing.
"""

from __future__ import annotations

import numpy as np

from .black_scholes import black_price, black_vega

__all__ = [
    "implied_vol",
    "implied_vol_brent",
    "no_arb_bounds",
    "IVDiagnostics",
]

# Newton is skipped when vega falls below this.  Scaled by the forward inside
# the solver so it is unit-free: 1e-9 of "premium per unit of vol per unit of
# forward" is comfortably below any quote resolution but well above the point
# where the division becomes numerically meaningless.
_VEGA_FLOOR_REL = 1e-9

_MAX_VOL = 6.0   # 600% vol.  Nothing listed on SPY trades above this; if the
                 # solver wants to go higher the quote is broken, not exotic.
_MIN_VOL = 1e-8


class IVDiagnostics:
    """Counts of what happened during a solve, for data-quality monitoring.

    Tracking these is not decoration.  When the fraction of quotes rejected by
    the arbitrage screen jumps, that is nearly always a data problem (a stale
    spot, a mis-parsed expiry, a symbol whose underlying just split) rather
    than a market event, and it is much easier to notice as a counter than as
    a strange-looking surface three steps later.
    """

    __slots__ = ("n", "n_solved", "n_below_intrinsic", "n_above_bound", "n_nonpositive", "n_max_iter", "iterations")

    def __init__(self):
        self.n = 0
        self.n_solved = 0
        self.n_below_intrinsic = 0
        self.n_above_bound = 0
        self.n_nonpositive = 0
        self.n_max_iter = 0
        self.iterations = 0

    def __repr__(self):
        pct = (100.0 * self.n_solved / self.n) if self.n else 0.0
        return (
            f"IVDiagnostics(n={self.n}, solved={self.n_solved} ({pct:.1f}%), "
            f"below_intrinsic={self.n_below_intrinsic}, above_bound={self.n_above_bound}, "
            f"nonpositive={self.n_nonpositive}, hit_max_iter={self.n_max_iter}, "
            f"newton_passes={self.iterations})"
        )

    def as_dict(self) -> dict:
        return {s: getattr(self, s) for s in self.__slots__}


def no_arb_bounds(F, K, is_call=True, df=1.0):
    """The interval a quoted premium must lie in for an implied vol to exist.

    A European option price is increasing in vol, from the zero-vol limit
    (discounted intrinsic) up to the infinite-vol limit:

        call:  df*max(F-K, 0)  <=  C  <=  df*F      (own the forward outright)
        put:   df*max(K-F, 0)  <=  P  <=  df*K      (strike is the most you get)

    Anything outside is an arbitrage, i.e. bad or stale data. Returns
    (lower, upper) broadcast to the input shape.
    """
    F, K, df = np.broadcast_arrays(*(np.asarray(x, dtype=float) for x in (F, K, df)))
    is_call = np.asarray(is_call, dtype=bool)
    lower = df * np.where(is_call, np.maximum(F - K, 0.0), np.maximum(K - F, 0.0))
    upper = df * np.where(is_call, F, K)
    return lower, upper


def _initial_guess(price, F, K, T, df):
    """Seed the iteration.

    Starts from the Brenner-Subrahmanyam at-the-money approximation
        C ~ 0.3989 * F * sigma * sqrt(T)   =>   sigma ~ 2.5066 * (C/F) / sqrt(T)
    which is the mental-arithmetic conversion traders use, then adds a
    correction for moneyness by subtracting the intrinsic before inverting.

    The seed does not need to be good -- the bracket makes convergence
    unconditional -- but a decent one saves roughly half the iterations, and
    for at-the-money contracts (where most of the traded volume and therefore
    most of the signal lives) it is accurate to a couple of vol points.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        fwd_price = price / df
        # Strip intrinsic so the approximation is applied to time value only.
        time_value = np.maximum(fwd_price - np.maximum(F - K, 0.0), 1e-12)
        seed = 2.5066282746 * (time_value / F) / np.sqrt(np.maximum(T, 1e-12))
    return np.clip(np.nan_to_num(seed, nan=0.3, posinf=1.0, neginf=0.01), 0.01, 2.0)


def implied_vol(
    price,
    F,
    K,
    T,
    df=1.0,
    is_call=True,
    tol=1e-10,
    max_iter=100,
    diagnostics: IVDiagnostics | None = None,
    return_vega=False,
):
    """Implied volatility by vectorised safeguarded Newton.

    Parameters
    ----------
    price : observed premium (same discounting convention as `df`)
    F, K, T : forward, strike, years to expiry
    df : discount factor to expiry
    is_call : bool or bool array
    tol : absolute convergence tolerance on the PRICE residual, scaled by the
        forward.  Price tolerance rather than vol tolerance because that is
        what we can actually observe -- and for a low-vega contract, matching
        the price to a tenth of a cent is all the information the quote has.
    diagnostics : optional IVDiagnostics to fill in.
    return_vega : if True, also return vega evaluated AT the solved vol.
        Callers should use this to filter.  Vol precision is vega-limited (see
        the accuracy note below), so a contract with near-zero vega returns a
        vol that reprices correctly but is not a reliable measurement.  Rather
        than bake an arbitrary cutoff into the solver, we hand back the number
        that lets the caller decide -- vsmm.surface weights by it, and the
        relative-value signal screens on it.

    Returns
    -------
    ndarray of implied vols, with nan wherever no arbitrage-free solution
    exists.  Never raises on bad input; bad input becomes nan.

    Accuracy note
    -------------
    The solver returns the vol that reprices the input to `tol` RELATIVE
    precision.  How accurate that vol is depends on vega: where vega is
    healthy (anything near the money) the vol is good to ~1e-9, but in the
    deepest wings the premium itself carries only a few significant digits --
    F*Phi(d1) - K*Phi(d2) is a difference of two tiny numbers -- so the vol
    inherits that limited precision.  This is a property of the quote, not of
    the solver: a contract whose premium is one cent wide simply does not
    pin its vol to four decimal places.  Callers that care should weight by
    vega, which is what vsmm.surface does when fitting.
    """
    price, F, K, T, df = np.broadcast_arrays(
        *(np.asarray(x, dtype=float) for x in (price, F, K, T, df))
    )
    is_call = np.broadcast_to(np.asarray(is_call, dtype=bool), F.shape)

    out = np.full(F.shape, np.nan, dtype=float)
    lower, upper = no_arb_bounds(F, K, is_call, df)

    # Screen before iterating.  `eps` is a one-tick allowance: a quote sitting
    # exactly ON the intrinsic bound is economically a zero-vol option, not an
    # arbitrage, and rejecting it would throw away every deep-ITM contract.
    eps = 1e-12 * np.maximum(F, 1.0)
    finite = np.isfinite(price) & np.isfinite(F) & np.isfinite(K) & (T > 0) & (F > 0) & (K > 0)
    nonpositive = finite & (price <= 0)
    below = finite & (price < lower - eps)
    above = finite & (price > upper - eps)
    solvable = finite & ~nonpositive & ~below & ~above

    if diagnostics is not None:
        diagnostics.n += int(F.size)
        diagnostics.n_nonpositive += int(nonpositive.sum())
        diagnostics.n_below_intrinsic += int(below.sum())
        diagnostics.n_above_bound += int(above.sum())

    if not solvable.any():
        # Early out must honour the return signature.  Easy to forget, and the
        # resulting "returned 1 value instead of 2" only fires on all-rejected
        # inputs -- e.g. a deep OTM weekly whose premium underflows to exactly
        # 0.0 -- which is precisely the edge case a happy-path test misses.
        return (out, np.full(F.shape, np.nan)) if return_vega else out

    # Work on the solvable subset only.  On a real chain this is typically
    # 60-80% of listed contracts, so compacting is a meaningful saving and --
    # more importantly -- keeps nans from contaminating the vectorised
    # arithmetic below.
    idx = np.flatnonzero(solvable)
    p = price.ravel()[idx]
    f = F.ravel()[idx]
    k = K.ravel()[idx]
    t = T.ravel()[idx]
    d = df.ravel()[idx]
    c = is_call.ravel()[idx]

    lo = np.full(idx.size, _MIN_VOL)
    hi = np.full(idx.size, _MAX_VOL)
    x = np.clip(_initial_guess(p, f, k, t, d), lo, hi)

    vega_floor = _VEGA_FLOOR_REL * f
    active = np.ones(idx.size, dtype=bool)

    # Convergence tolerance on the price residual, RELATIVE to the premium
    # being matched -- not absolute.  This distinction is the whole ballgame
    # for wing contracts.  An absolute tolerance of 1e-10*F is 6e-8 on SPY,
    # but a 30-delta-out weekly put can have a total premium of 1e-9, so
    # EVERY vol matches to 6e-8 and the solver "converges" on its own initial
    # guess.  That failure is silent and it lands a fabricated vol in the
    # surface fit.  Scaling by the premium makes the test meaningful at every
    # point on the chain; the floor keeps genuinely-zero premiums from
    # demanding infinite precision.
    price_scale = np.maximum(np.abs(p), 1e-13 * np.maximum(f, 1.0))
    price_tol = tol * price_scale
    n_iter = 0

    for n_iter in range(1, max_iter + 1):
        px = black_price(f, k, t, x, d, c)
        resid = px - p

        converged = np.abs(resid) <= price_tol
        # Second stopping rule: the bracket has collapsed.  For the deepest
        # wings the price function is flat to float64 resolution over a range
        # of vols, so the relative price test above can never be met; once
        # [lo, hi] has pinched to nothing there is no more information to
        # extract and further iterations are wasted.
        collapsed = (hi - lo) <= 1e-13 * np.maximum(x, 1e-2)
        active &= ~(converged | collapsed)
        if not active.any():
            break

        # Tighten the bracket using monotonicity: too expensive => true vol is
        # lower, so this x becomes the new upper bound, and vice versa.
        too_high = resid > 0
        hi = np.where(active & too_high, np.minimum(hi, x), hi)
        lo = np.where(active & ~too_high, np.maximum(lo, x), lo)

        v = black_vega(f, k, t, x, d)
        # Guard the division itself rather than relying on errstate: dividing
        # a finite residual by a denormal vega overflows to inf and warns.
        safe_v = np.where(v > vega_floor, v, 1.0)
        newton = x - resid / safe_v
        # Accept the Newton step only if vega is meaningful AND the step stays
        # strictly inside the current bracket.  Otherwise bisect.  This single
        # condition is what makes the solver unconditionally convergent.
        newton_ok = (v > vega_floor) & np.isfinite(newton) & (newton > lo) & (newton < hi)
        x_new = np.where(newton_ok, newton, 0.5 * (lo + hi))
        x = np.where(active, x_new, x)

    if diagnostics is not None:
        diagnostics.iterations += n_iter
        diagnostics.n_max_iter += int(active.sum())
        diagnostics.n_solved += int(idx.size - active.sum())

    # A contract still active after max_iter did not converge.  Report nan
    # rather than the last iterate: an unconverged vol is not a measurement.
    x = np.where(active, np.nan, x)

    # Vols pinned to the search boundary are not real solutions either -- they
    # mean the bracket never contained the root, which implies the quote is
    # inconsistent with the forward we passed in.
    x = np.where((x <= _MIN_VOL * 10) | (x >= _MAX_VOL * 0.999), np.nan, x)

    flat = out.ravel()
    flat[idx] = x
    result = flat.reshape(F.shape)

    if not return_vega:
        return result

    vega_out = np.full(F.shape, np.nan, dtype=float)
    vflat = vega_out.ravel()
    vflat[idx] = black_vega(f, k, t, x, d)
    return result, vega_out.reshape(F.shape)


def implied_vol_brent(price, F, K, T, df=1.0, is_call=True, tol=1e-12):
    """Scalar reference solver using scipy's Brent method.

    Deliberately slow and deliberately simple.  Its only job is to be an
    independent implementation for the fast path to be tested against -- if
    the two agree to 1e-10 across a randomised sweep, the safeguarded Newton
    logic is almost certainly right.  Not for production use.
    """
    from scipy.optimize import brentq

    lower, upper = no_arb_bounds(F, K, is_call, df)
    if not np.isfinite(price) or price <= 0 or price < lower or price > upper:
        return np.nan

    def objective(s):
        return float(black_price(F, K, T, s, df, is_call)) - float(price)

    if objective(_MIN_VOL) > 0 or objective(_MAX_VOL) < 0:
        return np.nan
    try:
        return float(brentq(objective, _MIN_VOL, _MAX_VOL, xtol=tol, maxiter=200))
    except (ValueError, RuntimeError):
        return np.nan
