"""Tests for the SVI smile and surface fit.

Structure of the argument these tests make, in order:

  1. The fit RECOVERS a known smile.  Generated from parameters we chose, the
     calibration returns the same curve.  This proves the objective and the
     multi-start are doing their job, separately from any question about real
     data.
  2. Durrleman's g really is the butterfly test.  It is checked against the
     risk-neutral density obtained an entirely different way -- finite
     differences of the call prices the smile itself generates.  If these two
     ever disagree in VALUE, one of them is wrong, and the whole no-arbitrage
     claim rests on g.  An earlier version compared only signs, and passed
     with one term of g four times too small.
  3. Arbitrage that is PRESENT is detected.  A clean surface proves nothing if
     the detector cannot fail; a hand-built violating slice is flagged.
  4. The calendar constraint delivers pointwise dominance, and the
     CONSTRAINED fit is materially better than the post-hoc level shift it
     replaced.  This pins the finding that motivated the rewrite.
  5. On the real chain the surface is free of both kinds of arbitrage where
     the strikes actually trade, without the fit degrading.

Throughout, errors are quoted in VOL POINTS, because that is the only unit
with a shared intuition: 0.3 is a good fit, 2 is not.
"""

from __future__ import annotations

import numpy as np
import pytest

from vsmm.pricing.black_scholes import black_price
from vsmm.surface.svi import (
    SVIParams,
    butterfly_violations,
    durrleman_g,
    fit_svi_slice,
    fit_svi_surface,
)

# A realistic equity-index slice: negative rho (puts bid over calls), modest
# wings, six months out.
TRUTH = SVIParams(a=0.012, b=0.085, rho=-0.62, m=0.018, s=0.085, T=0.5)


def _slice_from(p: SVIParams, n=41, k_lo=-0.35, k_hi=0.20):
    k = np.linspace(k_lo, k_hi, n)
    return k, p.total_var(k)


# ---------------------------------------------------------------------------
# 1. Recovery of a known smile
# ---------------------------------------------------------------------------


def test_recovers_known_smile_to_a_hundredth_of_a_vol_point():
    """Noise-free data must be fitted essentially exactly."""
    k, w = _slice_from(TRUTH)
    fit = fit_svi_slice(k, w, T=TRUTH.T)

    assert fit.converged
    assert fit.rmse_vol < 1e-4, f"rmse {fit.rmse_vol*100:.4f} vol points on exact data"
    # Compare CURVES, not parameters.  SVI has a well-known flat valley in
    # (b, rho, m, s) -- distinct parameter sets give the same smile, so a
    # parameter-wise assertion would fail for a fit that is entirely correct.
    assert np.allclose(fit.total_var(k), w, atol=1e-8)


def test_recovers_known_smile_through_realistic_quote_noise():
    """With half a vol point of noise, the fit must stay within that noise.

    This is the honest version of the test above: real quotes are not exact,
    and a calibration that only works on clean data is not a calibration.
    """
    rng = np.random.default_rng(0)
    k, w = _slice_from(TRUTH, n=61)
    vol = np.sqrt(w / TRUTH.T)
    noisy_w = (vol + rng.normal(0, 0.005, vol.shape)) ** 2 * TRUTH.T

    fit = fit_svi_slice(k, noisy_w, T=TRUTH.T)
    err = fit.iv(k) - np.sqrt(w / TRUTH.T)
    # In RMS the fit should sit comfortably INSIDE the noise it was given --
    # that is the whole point of fitting five parameters to sixty points.
    # The worst single point is a tail statistic over 61 draws, so it is
    # allowed to reach the noise level but not to exceed it.
    assert np.sqrt(np.mean(err**2)) < 0.003, f"rmse {np.sqrt(np.mean(err**2))*100:.3f} vol points"
    assert np.abs(err).max() < 0.006, f"worst {np.abs(err).max()*100:.3f} vol points"


def test_atm_skew_sign_and_magnitude_survive_the_fit():
    """rho < 0 must come back as negative ATM skew -- the equity signature."""
    k, w = _slice_from(TRUTH)
    fit = fit_svi_slice(k, w, T=TRUTH.T)
    assert fit.atm_skew < 0
    assert fit.atm_skew == pytest.approx(TRUTH.atm_skew, rel=1e-3)


def test_too_few_points_falls_back_to_a_flat_smile_and_says_so():
    """Four points cannot support five parameters.  The fallback must be
    labelled, not dressed up as a fit."""
    k = np.array([-0.1, -0.05, 0.0, 0.05])
    w = np.array([0.010, 0.009, 0.0085, 0.0088])
    fit = fit_svi_slice(k, w, T=0.5)

    assert not fit.converged
    assert fit.b == 0.0                       # flat
    assert fit.n_points == 4
    assert fit.atm_var == pytest.approx(w.mean(), rel=1e-9)


def test_wing_slopes_respect_lees_bound():
    """Total variance may not grow faster than |k| in the wings."""
    k, w = _slice_from(TRUTH)
    fit = fit_svi_slice(k, w, T=TRUTH.T)
    left, right = fit.wing_slopes
    assert left <= 2.0 + 1e-6 and right <= 2.0 + 1e-6


# ---------------------------------------------------------------------------
# 2. Durrleman's g against an independently computed density
# ---------------------------------------------------------------------------


def _density_by_finite_difference(p: SVIParams, F=750.0, n=4001, k_lo=-0.7, k_hi=0.5):
    """Risk-neutral density from the smile, the Breeden-Litzenberger way.

    Under the forward measure the undiscounted call price is c(K) = E[(F-K)+],
    so d2c/dK2 IS the density of the terminal forward.  Computing it by
    differencing the prices the smile generates uses none of the machinery
    durrleman_g uses -- no w', no w'' -- so agreement between the two is real
    corroboration rather than the same algebra written twice.
    """
    k = np.linspace(k_lo, k_hi, n)
    K = F * np.exp(k)
    c = black_price(F, K, p.T, p.iv(k), 1.0, True)
    d2 = np.gradient(np.gradient(c, K), K)
    return k, d2


def test_durrleman_g_agrees_in_sign_with_the_finite_difference_density():
    k, dens = _density_by_finite_difference(TRUTH)
    g = durrleman_g(TRUTH, k)

    assert g.min() > 0
    # Only where the second difference is resolved.  Deep in the money
    # c(K) -> F - K is linear, so d2c/dK2 is a difference of near-equal
    # numbers and its sign there is round-off, not information.
    resolved = np.abs(dens) > 0.01 * np.abs(dens).max()
    assert dens[resolved].min() > 0
    assert np.sign(dens[resolved]).min() == np.sign(g[resolved]).min()


def test_durrleman_g_gives_the_right_density_not_just_the_right_sign():
    """density(K) = g(k) * exp(-d2^2 / 2) / (K * sqrt(2 pi w))."""
    F = 750.0
    k, dens = _density_by_finite_difference(TRUTH, F=F)
    w = TRUTH.total_var(k)
    d2 = -k / np.sqrt(w) - np.sqrt(w) / 2
    from_g = durrleman_g(TRUTH, k) * np.exp(-(d2**2) / 2) / (F * np.exp(k) * np.sqrt(2 * np.pi * w))

    # np.gradient is one-sided at the grid's ends, so the outer points of a
    # second difference mean nothing.  Everywhere else this agrees to ~1e-5.
    resolved = dens > 0.01 * dens.max()
    resolved[[0, 1, -2, -1]] = False
    assert np.allclose(from_g[resolved], dens[resolved], rtol=1e-3)


def _butterfly_cost(p: SVIParams, F=750.0, h_rel=0.01, k_lo=-0.4, k_hi=0.3, n=281):
    """Cost of the butterfly c(K-h) - 2c(K) + c(K+h) at each strike.

    This is the TRADE, not a derivative of it: buy the wings, sell two bodies.
    Its cost is what you actually pay, and it can never be negative for a real
    distribution, because the payoff never is.  Pricing the real spread rather
    than finite-differencing on a fine grid also sidesteps the round-off that
    swamps d2c/dK2 deep in the money, where c(K) -> F - K is nearly linear and
    the second difference is all noise.

    A finite-width butterfly integrates the density over the window, so it is
    NOT a pointwise test and will not track g point for point.  What it can do
    is establish the consequence: g >= 0 everywhere means no butterfly on the
    board is free money, and g < 0 means one is.
    """
    k = np.linspace(k_lo, k_hi, n)
    h = h_rel * F
    cost = np.empty(n)
    for i, kc in enumerate(k):
        strikes = F * np.exp(kc) + np.array([-h, 0.0, h])
        c = black_price(F, strikes, p.T, p.iv(np.log(strikes / F)), 1.0, True)
        cost[i] = c[0] - 2 * c[1] + c[2]
    return k, cost


def test_arbitrage_free_smile_prices_every_butterfly_at_positive_cost():
    """The economic content of g >= 0: no free money anywhere on the board."""
    k, cost = _butterfly_cost(TRUTH)
    assert durrleman_g(TRUTH, k).min() > 0
    assert cost.min() > 0, f"butterfly costing {cost.min():.5f} on an arbitrage-free smile"


def test_violating_smile_really_does_offer_a_butterfly_for_free():
    """The converse, and the reason any of this matters.

    g < 0 is not a technicality about densities: it means a spread you can
    actually put on has negative cost.  Asserting the dollar consequence keeps
    the no-arbitrage machinery tied to something that would show up on a
    blotter.
    """
    bad = SVIParams(a=0.002, b=0.55, rho=-0.88, m=0.02, s=0.012, T=0.5)
    k, cost = _butterfly_cost(bad)
    assert durrleman_g(bad, k).min() < 0, "violating slice should be caught by g"
    assert cost.min() < 0, "and should hand out a butterfly for negative cost"


# ---------------------------------------------------------------------------
# 3. Arbitrage that is present is detected
# ---------------------------------------------------------------------------


def test_butterfly_violation_is_reported_by_the_fit():
    """Fit data generated by an arbitrageable smile; the violation must be
    reported rather than quietly fitted."""
    bad = SVIParams(a=0.002, b=0.55, rho=-0.88, m=0.02, s=0.012, T=0.5)
    k, w = _slice_from(bad, n=61)
    fit = fit_svi_slice(k, w, T=bad.T)
    assert fit.max_butterfly_violation > 0


def test_clean_fit_reports_no_butterfly_violation():
    """The detector must also stay quiet when there is nothing to report."""
    k, w = _slice_from(TRUTH)
    assert fit_svi_slice(k, w, T=TRUTH.T).max_butterfly_violation == 0.0


# ---------------------------------------------------------------------------
# 4. The calendar constraint
# ---------------------------------------------------------------------------


def _two_crossing_slices():
    """A pair that is correctly ordered at the money and crosses in a wing.

    This is the case the old ATM-only floor was blind to, and it is not
    contrived: on the live SPY chain the raw fits are ordered at the money in
    all 31 consecutive pairs, and every violation found was in a wing.
    """
    front = SVIParams(a=0.0100, b=0.060, rho=-0.55, m=0.0, s=0.060, T=0.25)
    back = SVIParams(a=0.0125, b=0.028, rho=-0.55, m=0.0, s=0.060, T=0.50)
    return front, back


def test_the_crossing_pair_really_does_cross_away_from_the_money():
    """Guard for the fixture itself: if this stops being true the calendar
    tests below would pass vacuously."""
    front, back = _two_crossing_slices()
    assert back.atm_var > front.atm_var, "ordered at the money"
    k = np.linspace(-0.35, 0.20, 201)
    assert (back.total_var(k) - front.total_var(k)).min() < 0, "but crosses in a wing"


def test_floor_constraint_delivers_pointwise_dominance():
    front, back = _two_crossing_slices()
    k = np.linspace(-0.35, 0.20, 41)
    w_back = back.total_var(k)

    free = fit_svi_slice(k, w_back, T=back.T)
    assert (free.total_var(k) - front.total_var(k)).min() < 0, "unconstrained fit violates"

    floored = fit_svi_slice(k, w_back, T=back.T, floor=(k, front.total_var(k)))
    gap = floored.total_var(k) - front.total_var(k)
    assert gap.min() > -1e-8, f"constraint not satisfied, worst gap {gap.min():.2e}"


def test_constraining_the_fit_beats_shifting_it_afterwards():
    """The finding that motivated the rewrite.

    Both repairs remove the arbitrage.  The post-hoc level shift moves the
    WHOLE curve to fix a wing, so it pays for the repair at the money, where
    the fit was already right.  The constrained solve puts the adjustment
    where the violation is.  Asserting the ordering pins that, and would catch
    a future 'simplification' back to the level shift.
    """
    front, back = _two_crossing_slices()
    k = np.linspace(-0.35, 0.20, 41)
    w_back = back.total_var(k)

    free = fit_svi_slice(k, w_back, T=back.T)
    deficit = float(np.max(front.total_var(k) - free.total_var(k)))
    bumped = SVIParams(free.a + deficit, free.b, free.rho, free.m, free.s, free.T)
    constrained = fit_svi_slice(k, w_back, T=back.T, floor=(k, front.total_var(k)))

    truth_vol = np.sqrt(w_back / back.T)
    err_bumped = np.sqrt(np.mean((bumped.iv(k) - truth_vol) ** 2))
    err_constrained = np.sqrt(np.mean((constrained.iv(k) - truth_vol) ** 2))

    assert err_constrained < err_bumped, (
        f"constrained {err_constrained*100:.3f} vp vs bumped {err_bumped*100:.3f} vp"
    )
    # And the damage at the money -- the point the level shift cannot avoid
    # hurting -- should be far smaller.
    atm_err_bumped = abs(bumped.atm_vol - back.atm_vol)
    atm_err_constrained = abs(constrained.atm_vol - back.atm_vol)
    assert atm_err_constrained < atm_err_bumped


def test_disabling_calendar_enforcement_leaves_the_fit_alone(iv_table):
    """enforce_calendar=False must be a genuine escape hatch, not a no-op."""
    free = fit_svi_surface(iv_table, enforce_calendar=False)
    held = fit_svi_surface(iv_table, enforce_calendar=True)
    assert any(
        not np.allclose(free[e].as_array(), held[e].as_array()) for e in free
    ), "enforcement changed nothing; the test data no longer exercises it"


# ---------------------------------------------------------------------------
# 5. The real chain
# ---------------------------------------------------------------------------


def test_no_calendar_arbitrage_where_both_expiries_have_quotes(iv_table):
    """The regression test for the bug this module was rewritten to fix.

    Checked only between strikes BOTH expiries quote.  Outside that range
    there is no calendar spread to put on, so a crossing there is not an
    arbitrage -- and repairing it costs real fit; see fit_svi_surface.
    """
    fits = fit_svi_surface(iv_table)
    expiries = sorted(fits)
    ranges = iv_table.groupby("expiry")["log_moneyness"].agg(["min", "max"])

    worst = 0.0
    for a, b in zip(expiries, expiries[1:]):
        lo = max(ranges.loc[a, "min"], ranges.loc[b, "min"])
        hi = min(ranges.loc[a, "max"], ranges.loc[b, "max"])
        if hi <= lo:
            continue
        k = np.linspace(lo, hi, 401)
        worst = min(worst, float((fits[b].total_var(k) - fits[a].total_var(k)).min()))

    # 1e-8 of total variance is worth well under a thousandth of a vol point.
    assert worst > -1e-8, f"calendar arbitrage of {worst:.2e} in total variance"


def test_no_butterfly_arbitrage_on_the_real_surface(iv_table):
    fits = fit_svi_surface(iv_table)
    offenders = {e: p.max_butterfly_violation for e, p in fits.items()
                 if p.max_butterfly_violation > 0}
    assert not offenders, f"butterfly violations: {offenders}"


def test_violations_do_appear_beyond_the_quoted_strikes(iv_table):
    """The limit of the claim above: the straight-line wings are not
    arbitrage-free, and nothing here should say they are."""
    fits = fit_svi_surface(iv_table)
    assert butterfly_violations(fits, iv_table) == 0
    assert butterfly_violations(fits, iv_table, beyond=0.5) > 0


def test_real_surface_still_fits_the_market_closely(iv_table):
    """No-arbitrage is easy to achieve by fitting nothing.  This is the other
    half of the claim: the constrained surface still tracks the quotes.

    Thresholds are deliberately loose against the measured values (median
    0.13, max 0.33 vol points) -- tight enough to catch the 5x degradation the
    post-hoc level shift caused, loose enough not to fail on a different
    snapshot.
    """
    fits = fit_svi_surface(iv_table)
    rmse = np.array([p.rmse_vol for p in fits.values()])
    assert np.median(rmse) < 0.005, f"median rmse {np.median(rmse)*100:.3f} vol points"
    assert rmse.max() < 0.02, f"worst rmse {rmse.max()*100:.3f} vol points"


def test_skew_is_negative_everywhere_and_flattens_with_maturity(iv_table):
    """Two facts about equity index options that a broken fit tends to lose.

    Skew decays roughly as a power of T; asserting the monotone TREND via a
    regression on logs rather than pair-by-pair keeps this from failing on the
    front few expiries, where three-day quotes are genuinely noisy.
    """
    fits = fit_svi_surface(iv_table)
    T = np.array([p.T for p in fits.values()])
    skew = np.array([p.atm_skew for p in fits.values()])

    assert (skew < 0).all(), "equity index skew must be negative at every maturity"
    slope = np.polyfit(np.log(T), np.log(-skew), 1)[0]
    assert -0.8 < slope < -0.2, f"skew decay exponent {slope:.2f} outside the plausible range"
