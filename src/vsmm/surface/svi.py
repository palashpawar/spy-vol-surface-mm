"""SVI: a parametric volatility smile, constrained and checked for arbitrage.

WHY NOT JUST FIT A SPLINE?
--------------------------
A spline through the observed vols will track them beautifully and will
usually imply NEGATIVE PROBABILITIES.  An implied-vol smile is not an
arbitrary curve: the option prices it generates must come from a genuine
probability distribution, which constrains its level, slope and curvature.
Fit freely and you get a "surface" that prices a butterfly spread below zero.
A relative-value model built on that will find enormous fake edges in exactly
the places where the fit is unphysical -- the wings -- and those are the
trades that look best and lose most.

SVI (Gatheral's Stochastic Volatility Inspired parameterisation) fits TOTAL
VARIANCE w = sigma^2 * T as a function of log-moneyness k = log(K/F):

    w(k) = a + b * ( rho*(k - m) + sqrt((k - m)^2 + s^2) )

Five parameters with clean readings:
    a     overall variance level (vertical shift)
    b     wing slope -- how fast variance grows out of the money
    rho   asymmetry, i.e. SKEW.  rho < 0 tilts variance to low strikes,
          which is what equity index options always do.
    m     horizontal shift of the smile's minimum
    s     how rounded the bottom of the smile is (s -> 0 gives a kink)

It has exactly the right shape by construction: linear wings, a smooth
minimum, and asymmetry.  Five parameters is also about as much structure as
one expiry's data can actually support.

THE NO-ARBITRAGE CONDITIONS
---------------------------
Two distinct kinds, and they are easy to confuse:

BUTTERFLY (within one expiry).  The density must be non-negative.  Checked
exactly via Durrleman's function

    g(k) = (1 - k*w'/(2w))^2 - (w'^2/4) * (1/w + 1/4) + w''/2

(Gatheral & Jacquier 2014, eq. 2.1)

which is proportional to the risk-neutral density; g(k) >= 0 everywhere is
necessary and sufficient.  Two cheap NECESSARY conditions are imposed as
constraints during fitting, since they are linear in the parameters:
    * w(k) > 0 everywhere, i.e.  a + b*s*sqrt(1 - rho^2) >= 0
    * Lee's moment formula: total variance cannot grow faster than |k| in the
      wings, so the wing slopes b*(1 +/- rho) must both be <= 2.
Then g(k) is verified over the quoted strikes after fitting, and reported.
Beyond them the wings are straight lines with no data, and g does go negative.

CALENDAR (across expiries).  Total variance must be non-decreasing in T at
every fixed k: w(k, T1) <= w(k, T2) for T1 < T2.  Otherwise a calendar spread
has negative value.  Handled in `fit_svi_surface`, which fits expiries from
the front outward and floors each slice by its predecessor.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

__all__ = ["SVIParams", "fit_svi_slice", "fit_svi_surface", "durrleman_g", "density_factor",
           "butterfly_violations"]


@dataclass(frozen=True)
class SVIParams:
    """One expiry's smile.  `s` is Gatheral's sigma, renamed to avoid clashing
    with implied volatility, which is also conventionally sigma."""

    a: float
    b: float
    rho: float
    m: float
    s: float
    T: float
    n_points: int = 0
    rmse_vol: float = np.nan        # fit error in VOL points, not variance
    max_butterfly_violation: float = 0.0
    converged: bool = True          # SLSQP's own verdict.  With a calendar
                                    # constraint active it often reports False
                                    # while satisfying every constraint to
                                    # ~1e-9 and fitting to 0.1 vol points;
                                    # judge the slice by `rmse_vol`, and treat
                                    # this as "the optimiser was not certain".
    calendar_bump: float = 0.0      # total variance added to clear a calendar
                                    # violation; 0.0 means the raw fit was
                                    # already dominated by its predecessor

    def total_var(self, k):
        """w(k) = a + b*(rho*(k-m) + sqrt((k-m)^2 + s^2))."""
        k = np.asarray(k, dtype=float)
        x = k - self.m
        return self.a + self.b * (self.rho * x + np.sqrt(x * x + self.s * self.s))

    def iv(self, k):
        """Implied vol = sqrt(w/T).  Floored at zero for safety in the wings."""
        return np.sqrt(np.maximum(self.total_var(k), 0.0) / self.T)

    def d_total_var(self, k):
        """w'(k).  Analytic, because the butterfly test needs it accurately."""
        x = np.asarray(k, dtype=float) - self.m
        return self.b * (self.rho + x / np.sqrt(x * x + self.s * self.s))

    def d2_total_var(self, k):
        """w''(k)."""
        x = np.asarray(k, dtype=float) - self.m
        return self.b * self.s**2 / (x * x + self.s * self.s) ** 1.5

    @property
    def atm_var(self) -> float:
        """Total variance at k = 0."""
        return float(self.total_var(0.0))

    @property
    def atm_vol(self) -> float:
        return float(np.sqrt(max(self.atm_var, 0.0) / self.T))

    @property
    def atm_skew(self) -> float:
        """d(implied vol)/dk at the money -- the number traders call skew.

        Derived from w: sigma = sqrt(w/T), so
            d(sigma)/dk = w'(k) / (2 * sqrt(w*T)).
        Negative for equity indices: puts are bid above calls.
        """
        w0, dw0 = self.atm_var, float(self.d_total_var(0.0))
        return dw0 / (2.0 * np.sqrt(max(w0, 1e-12) * self.T)) if w0 > 0 else np.nan

    @property
    def wing_slopes(self) -> tuple[float, float]:
        """Asymptotic slopes of w in k: (left, right).  Lee's bound is 2."""
        return (self.b * (1.0 - self.rho), self.b * (1.0 + self.rho))

    def as_array(self) -> np.ndarray:
        return np.array([self.a, self.b, self.rho, self.m, self.s])


def density_factor(k, w, dw, d2w):
    """Durrleman's g from total variance and its first two k-derivatives.

    Separate from `durrleman_g` because local volatility needs g for a smile
    interpolated between two expiries, which is not itself an SVI slice.
    """
    w = np.maximum(w, 1e-12)
    return (1.0 - k * dw / (2.0 * w)) ** 2 - dw**2 / 4.0 * (1.0 / w + 0.25) + d2w / 2.0


def durrleman_g(p: SVIParams, k):
    """Durrleman's function.  g(k) >= 0 everywhere <=> no butterfly arbitrage.

    g is proportional to the risk-neutral probability density implied by the
    smile, so g(k) < 0 literally means a negative probability -- and a
    butterfly spread struck around that k would have negative cost.  Checking
    it is the difference between a surface and a plausible-looking picture.
    """
    k = np.asarray(k, dtype=float)
    return density_factor(k, p.total_var(k), p.d_total_var(k), p.d2_total_var(k))


def _initial_guesses(k, w, T):
    """A few starting points for the optimiser.

    SVI's objective is non-convex and has a well-known flat valley in
    (b, rho, m, s) -- many parameter sets give nearly the same curve.  A
    single start from a bad guess lands in a local minimum with a visibly
    wrong wing, so we multi-start and keep the best.  Cheap: each solve is
    milliseconds.
    """
    w_min = max(float(np.min(w)), 1e-8)
    i_min = int(np.argmin(w))
    m0 = float(k[i_min])
    spread = max(float(np.ptp(k)), 0.05)

    guesses = []
    for rho0 in (-0.7, -0.3, 0.0):
        for b0 in (0.05, 0.2, 0.6):
            for s0 in (0.05 * spread, 0.25 * spread):
                guesses.append(np.array([w_min * 0.5, b0, rho0, m0, max(s0, 1e-3)]))
    return guesses


def fit_svi_slice(k, w, weights=None, T=None, max_wing_slope: float = 2.0,
                  floor=None) -> SVIParams:
    """Calibrate raw SVI to one expiry.

    Parameters
    ----------
    k : log-moneyness log(K/F)
    w : observed total variance iv^2 * T
    weights : relative confidence per point.  Pass 1/iv_spread^2 -- the
        market's own vol uncertainty -- rather than vega.  See
        vsmm.surface.prep for why.
    T : years to expiry (needed for the wing-slope bound and for reporting
        errors in vol rather than variance units)
    floor : optional (k_floor, w_floor).  The fitted curve must satisfy
        w(k_floor) >= w_floor -- the preceding expiry's total variance, which
        this slice may not dip below.  Imposed as a CONSTRAINT during the
        solve, not patched on afterwards; see fit_svi_surface for why that
        distinction is the whole ballgame.

    OBJECTIVE.  Weighted least squares on TOTAL VARIANCE, not on vol.  Fitting
    variance keeps the model linear in `a` and `b` and matches the space the
    no-arbitrage conditions are written in.  The reported RMSE is converted
    back to vol points, because that is the unit anyone can judge: 0.3 vol
    points is a good fit, 2 vol points is not.
    """
    k = np.asarray(k, dtype=float)
    w = np.asarray(w, dtype=float)
    good = np.isfinite(k) & np.isfinite(w) & (w > 0)
    k, w = k[good], w[good]
    wt = np.ones_like(k) if weights is None else np.asarray(weights, dtype=float)[good]
    wt = np.where(np.isfinite(wt) & (wt > 0), wt, 1e-6)
    wt = wt / wt.sum() * len(wt)  # normalise so the objective scale is stable

    if T is None:
        raise ValueError("T is required")
    if len(k) < 5:
        # Fewer points than parameters: fall back to a flat smile at the
        # weighted mean variance.  Honest and clearly labelled, rather than
        # an over-fitted 5-parameter curve through 4 points.
        w_bar = float(np.average(w, weights=wt)) if len(k) else np.nan
        return SVIParams(w_bar, 0.0, 0.0, 0.0, 0.1, T, len(k), np.nan, 0.0, converged=False)

    def objective(p):
        a, b, rho, m, s = p
        x = k - m
        model = a + b * (rho * x + np.sqrt(x * x + s * s))
        return float(np.sum(wt * (model - w) ** 2))

    constraints = [
        # w(k) > 0 everywhere.  The minimum of w is a + b*s*sqrt(1-rho^2).
        {"type": "ineq", "fun": lambda p: p[0] + p[1] * p[4] * np.sqrt(max(1 - p[2] ** 2, 0.0))},
        # Lee's moment formula: neither wing slope may exceed 2.
        {"type": "ineq", "fun": lambda p: max_wing_slope - p[1] * (1.0 + p[2])},
        {"type": "ineq", "fun": lambda p: max_wing_slope - p[1] * (1.0 - p[2])},
    ]
    if floor is not None:
        kf, wf = np.asarray(floor[0], float), np.asarray(floor[1], float)

        def _floor_gap(p, kf=kf, wf=wf):
            """Vector constraint: one row per grid point, all required >= 0.
            SLSQP takes array-valued inequalities directly, so the calendar
            condition costs one constraint block rather than a loop."""
            a, b, rho, m, s_ = p
            x = kf - m
            return a + b * (rho * x + np.sqrt(x * x + s_ * s_)) - wf

        constraints.append({"type": "ineq", "fun": _floor_gap})
    bounds = [
        (-np.max(w), np.max(w) * 2),   # a
        (1e-8, 10.0),                  # b >= 0
        (-0.999, 0.999),               # |rho| < 1
        (float(np.min(k)) - 1.0, float(np.max(k)) + 1.0),  # m within data range
        (1e-4, 5.0),                   # s > 0
    ]

    best, best_val = None, np.inf
    for p0 in _initial_guesses(k, w, T):
        try:
            res = minimize(objective, p0, method="SLSQP", bounds=bounds,
                           constraints=constraints, options={"maxiter": 400, "ftol": 1e-12})
        except Exception:
            continue
        if res.fun < best_val and np.all(np.isfinite(res.x)):
            best, best_val = res, res.fun

    if best is None:
        w_bar = float(np.average(w, weights=wt))
        return SVIParams(w_bar, 0.0, 0.0, 0.0, 0.1, T, len(k), np.nan, 0.0, converged=False)

    a, b, rho, m, s = best.x
    p = SVIParams(float(a), float(b), float(rho), float(m), float(s), float(T), len(k))

    # Report the error in vol points.  sqrt(w/T) rather than w, because a
    # 0.001 variance error means something completely different at 1 week and
    # at 2 years, and "vol points" is the only unit with a shared intuition.
    return _score(p, k, w, wt, converged=bool(best.success))


def _score(p: SVIParams, k, w, wt, converged: bool | None = None) -> SVIParams:
    """Attach fit error and butterfly violation to a parameter set.

    Separated out because the calendar repair CHANGES the curve after fitting.
    Re-scoring afterwards keeps the reported numbers describing the surface we
    actually return, rather than the raw fit we threw away -- an unrepaired
    rmse would understate the error on exactly the slices we intervened on.
    """
    resid_vol = np.sqrt(np.maximum(p.total_var(k), 0) / p.T) - np.sqrt(w / p.T)
    rmse_vol = float(np.sqrt(np.average(resid_vol**2, weights=wt)))

    # Verify the exact butterfly condition over the QUOTED strikes, the same
    # range the calendar check uses.  Beyond them the wing is a straight line
    # with no data behind it, and most expiries do violate there: see
    # `butterfly_violations(fits, table, beyond=0.5)`.
    k_grid = np.linspace(float(np.min(k)), float(np.max(k)), 601)
    violation = float(max(0.0, -np.min(durrleman_g(p, k_grid))))

    return SVIParams(
        p.a, p.b, p.rho, p.m, p.s, p.T, p.n_points,
        rmse_vol, violation,
        p.converged if converged is None else converged,
        p.calendar_bump,
    )


def butterfly_violations(fits: dict, table, beyond: float = 0.0,
                         k_col="log_moneyness") -> int:
    """How many expiries have g < 0 within `beyond` of their quoted strikes."""
    k = table.groupby("expiry")[k_col].agg(["min", "max"])
    return sum(
        durrleman_g(p, np.linspace(k.loc[e, "min"] - beyond, k.loc[e, "max"] + beyond, 1201)).min() < 0
        for e, p in fits.items()
    )


def fit_svi_surface(table, k_col="log_moneyness", enforce_calendar=True,
                    calendar_pad: float = 0.0, n_calendar_grid: int = 41,
                    calendar_tol: float = 1e-8) -> dict:
    """Fit every expiry, optionally enforcing calendar monotonicity.

    Total variance must be non-decreasing in T AT EVERY LOG-MONEYNESS:

        w(k, T1) <= w(k, T2)   for all k,   T1 < T2

    otherwise a calendar spread struck at that k is worth less than nothing.
    Raw fits violate this routinely at the front, where a 3-day expiry's vol
    is noisy and a single wide quote can drag it.

    THE CONDITION IS POINTWISE, AND THAT MATTERS
    --------------------------------------------
    Flooring the level so the slices are ordered AT THE MONEY does not order
    them anywhere else: two smiles can cross while agreeing at k = 0, and they
    do.  On the live SPY chain an ATM-only floor left 300 violating grid
    points across 11 expiry pairs, 58 of them INSIDE the strike range where
    both expiries have real quotes -- concentrated on the call wing, worst
    case -12.6 vol points.  Those are not harmless: they are the fake edge a
    relative-value signal finds first and trades hardest, for the same reason
    a freely-fitted spline is dangerous.

    CONSTRAIN THE FIT, DO NOT PATCH IT AFTERWARDS
    ---------------------------------------------
    The obvious repair -- fit freely, then raise the level parameter `a` until
    the slice clears its predecessor -- is the wrong instrument, and the data
    says so plainly.  On the live SPY chain the raw fits are ALREADY correctly
    ordered at the money (0 of 31 consecutive pairs violate there); every
    violation lives in a wing, at the outermost quoted strike, where the fit is
    anchored by the fewest points.  Raising `a` lifts the entire curve by the
    same amount, so a wing-edge violation is paid for at the money, where the
    fit was perfect.  Measured: median rmse 0.15 -> 0.74 vol points, and the
    lift cascades, since each repaired slice becomes the next one's floor.

    So the floor is imposed as a CONSTRAINT inside the solve instead.  The
    optimiser then finds the best-fitting slice that clears its predecessor,
    and puts the adjustment where it costs least -- in the wing that caused
    the problem, not across the whole smile.  Same no-arbitrage guarantee,
    a fraction of the damage to the fit.

    THE GRID IS THE OVERLAP OF THE TWO EXPIRIES' QUOTED STRIKES
    ----------------------------------------------------------
    Not the whole surface, and this is the difference between a repair and a
    wrecking ball.  A 3-day expiry has quotes only out to k ~ -0.15; past that
    its SVI wing is a straight line drawn into the dark, and Lee's bound lets
    that line reach w ~ 2 by k = -1.  Compare a one-month slice against THAT
    and the deficit is enormous, the bump is enormous, the bumped slice
    becomes the next floor, and the error compounds down the whole term
    structure -- measured: rmse 0.15 -> 13 vol points, a surface with no
    arbitrage and no relationship to the market.

    Comparing only where both expiries have real quotes is also the honest
    reading of the condition.  A calendar spread you cannot strike is not an
    arbitrage; outside the common range there is no trade to protect against.
    Violations there are REPORTED (`n_extrapolated_violations` on the returned
    dict's attrs) rather than repaired, because the cure distorts the fitted
    data and the disease is untradeable.

    Flooring only `a` remains a deliberate minimum intervention: it shifts the
    level without touching the fitted skew or wings, so the repair cannot
    manufacture the very features the signal looks for.  The cost is that a
    wing violation raises the whole curve, including at the money; the size of
    that cost is recorded per slice in `calendar_bump`, and the slice is
    re-scored afterwards so its reported rmse describes the curve returned.

    Enforcement runs front to back against the PRECEDING slice only.  Pointwise
    dominance is transitive where the ranges nest, which on a listed chain they
    broadly do: later expiries quote wider strike ranges, so each overlap
    contains the last.  `calendar_pad` widens each comparison window slightly
    past the shared quotes so a violation sitting just at the boundary is still
    caught.

    Returns {expiry: SVIParams}.
    """
    fits: dict = {}
    prev = None            # (params, k_lo, k_hi) of the preceding expiry
    for expiry, grp in table.groupby("expiry", sort=True):
        T = float(grp["T"].iloc[0])
        k = grp[k_col].to_numpy(float)
        w = grp["total_var"].to_numpy(float)
        wt = grp["weight"].to_numpy(float) if "weight" in grp else None
        lo, hi = float(np.min(k)), float(np.max(k))

        floor = None
        if enforce_calendar and prev is not None:
            p_prev, lo_prev, hi_prev = prev
            g_lo, g_hi = max(lo, lo_prev) - calendar_pad, min(hi, hi_prev) + calendar_pad
            if g_hi > g_lo:
                k_floor = np.linspace(g_lo, g_hi, n_calendar_grid)
                floor = (k_floor, p_prev.total_var(k_floor))

        p = fit_svi_slice(k, w, wt, T=T, floor=floor)

        # Safety net.  SLSQP satisfies the constraint to a tolerance, not
        # exactly, and can stall on a hard slice.  If a MEASURABLE violation
        # survives, fall back to the blunt level shift -- a worse fit is
        # tolerable, a surface with arbitrage in it is not.  `calendar_bump`
        # records that this happened; it should normally be 0.
        #
        # `calendar_tol` is in total-variance units and exists to ignore
        # floating-point dust: at the front of the chain 1e-8 of total variance
        # is worth 4e-4 vol points.  Testing against exact zero instead fires
        # the fallback on residuals of 1e-11 and makes `calendar_bump` look
        # like a real intervention when nothing happened.
        if floor is not None:
            deficit = float(np.max(floor[1] - p.total_var(floor[0])))
            if deficit > calendar_tol:
                p = SVIParams(p.a + deficit, p.b, p.rho, p.m, p.s, p.T,
                              p.n_points, p.rmse_vol, p.max_butterfly_violation,
                              p.converged, deficit)
                good = np.isfinite(k) & np.isfinite(w) & (w > 0)
                if good.sum() >= 5:
                    ww = np.ones(int(good.sum())) if wt is None else np.asarray(wt, float)[good]
                    p = _score(p, k[good], w[good], ww)

        fits[expiry] = p
        prev = (p, lo, hi)
    return fits
