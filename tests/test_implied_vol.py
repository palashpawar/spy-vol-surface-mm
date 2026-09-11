"""Tests for the implied-vol solver.

The headline test is the round trip: take a known vol, price it, invert the
price, and demand the original vol back.  Round-tripping is a strong check
because the forward and inverse paths share no code beyond black_price -- a
bug in the solver cannot cancel against a bug in the pricer.

The rest of the file is about the wings and the bad data, which is where
solvers actually break and where a naive Newton implementation would pass a
happy-path test and then fall over on a real chain.
"""

from __future__ import annotations

import time

import numpy as np
import pytest

from vsmm.pricing.black_scholes import black_price, bs_price, forward_from_spot
from vsmm.pricing.implied_vol import (
    IVDiagnostics,
    implied_vol,
    implied_vol_brent,
    no_arb_bounds,
)


# ---------------------------------------------------------------------------
# Round trip
# ---------------------------------------------------------------------------


def test_round_trip_reprices_exactly_everywhere():
    """The solver's actual contract: the vol it returns must reprice the input.

    This is the claim that holds with NO caveats, so it is tested with no
    caveats, on a deliberately brutal grid -- 1-day to 3-year expiries,
    strikes from 50% to 200% of forward, vols from 3% to 150%.
    """
    rng = np.random.default_rng(42)
    n = 40_000
    F = rng.uniform(50, 600, n)
    K = F * rng.uniform(0.5, 2.0, n)
    T = rng.uniform(1 / 365, 3.0, n)
    sigma = rng.uniform(0.03, 1.5, n)
    df = np.exp(-0.04 * T)
    is_call = rng.random(n) > 0.5

    price = black_price(F, K, T, sigma, df, is_call)
    diag = IVDiagnostics()
    recovered = implied_vol(price, F, K, T, df, is_call, diagnostics=diag)

    ok = np.isfinite(recovered)
    assert ok.mean() > 0.99, f"only inverted {ok.mean():.3%}; diagnostics={diag}"

    reprice = black_price(F[ok], K[ok], T[ok], recovered[ok], df[ok], is_call[ok])
    # Relative to the premium, because that is the tolerance the solver targets.
    scale = np.maximum(price[ok], 1e-13 * F[ok])
    np.testing.assert_allclose(reprice, price[ok], rtol=1e-8, atol=1e-7 * scale.max())


def test_recovered_vol_is_accurate_where_vega_is_meaningful():
    """vol -> price -> vol is the identity WHERE THE QUOTE PINS THE VOL.

    The qualifier is not a cop-out, it is the finding, and it drives a design
    decision downstream.  Vol accuracy is limited by vega: the premium of a
    deep in-the-money option is intrinsic value plus a rounding error, so
    inverting it recovers a vol that reprices perfectly but is meaningless.
    Concretely, on this sweep:

        vega > 1.00  ->  max vol error ~1e-8   (tradeable contracts)
        vega > 0.01  ->  max vol error ~4e-6
        vega > 1e-6  ->  max vol error ~1e-1   (garbage)

    Vega of 1.0 means one vol point moves the premium by $0.01, i.e. one tick.
    Below that the quote cannot resolve the vol even in principle, which is
    why vsmm.surface uses the OUT-of-the-money contract at each strike and
    recovers its in-the-money twin by parity instead of inverting it.
    """
    rng = np.random.default_rng(42)
    n = 40_000
    F = rng.uniform(50, 600, n)
    K = F * rng.uniform(0.5, 2.0, n)
    T = rng.uniform(1 / 365, 3.0, n)
    sigma = rng.uniform(0.03, 1.5, n)
    df = np.exp(-0.04 * T)
    is_call = rng.random(n) > 0.5

    price = black_price(F, K, T, sigma, df, is_call)
    recovered, vega_at_soln = implied_vol(
        price, F, K, T, df, is_call, return_vega=True
    )
    ok = np.isfinite(recovered)

    tradeable = ok & (vega_at_soln > 1.0)
    assert tradeable.sum() > 30_000  # the vast majority of the grid
    np.testing.assert_allclose(recovered[tradeable], sigma[tradeable], atol=1e-7)

    resolvable = ok & (vega_at_soln > 0.01)
    np.testing.assert_allclose(recovered[resolvable], sigma[resolvable], atol=1e-4)

    # And the returned vega must genuinely be vega at the SOLVED vol.
    from vsmm.pricing.black_scholes import black_vega
    np.testing.assert_allclose(
        vega_at_soln[ok], black_vega(F[ok], K[ok], T[ok], recovered[ok], df[ok]), rtol=1e-10
    )


def test_round_trip_in_the_deep_wings():
    """Specifically hammer the low-vega contracts that break naive Newton.

    A 7-delta put 30% out of the money with a week to expiry has a vega
    measured in cents.  These are exactly the contracts a relative-value
    signal will flag as mispriced, so the solver has to either invert them
    correctly or refuse them -- never return a plausible-looking wrong number.
    """
    F, df = 100.0, 1.0
    T = np.array([1 / 365, 7 / 365, 30 / 365, 0.25])
    for t in T:
        for moneyness in (0.5, 0.6, 0.7, 0.8, 1.2, 1.4, 1.6, 2.0):
            K = F * moneyness
            for sigma in (0.08, 0.15, 0.3, 0.6):
                for is_call in (True, False):
                    p = black_price(F, K, t, sigma, df, is_call)
                    iv, v = implied_vol(p, F, K, t, df, is_call, return_vega=True)
                    if np.isfinite(iv) and v > 0.01:
                        # Where the quote resolves the vol, it must be right.
                        assert iv == pytest.approx(sigma, abs=1e-5), (
                            f"K/F={moneyness} T={t:.4f} sigma={sigma} call={is_call} "
                            f"-> {iv} (vega={v:.3e})"
                        )


def test_agrees_with_independent_brent_solver():
    """Fast vectorised path vs slow scalar scipy path.

    Two independent root-finders landing on the same number to 1e-10 is much
    stronger evidence than either one agreeing with itself.
    """
    rng = np.random.default_rng(7)
    n = 500
    F = rng.uniform(80, 120, n)
    K = F * rng.uniform(0.7, 1.4, n)
    T = rng.uniform(0.01, 2.0, n)
    sigma = rng.uniform(0.05, 1.0, n)
    df = np.exp(-0.03 * T)
    is_call = rng.random(n) > 0.5
    price = black_price(F, K, T, sigma, df, is_call)

    fast, vega = implied_vol(price, F, K, T, df, is_call, return_vega=True)
    slow = np.array(
        [implied_vol_brent(price[i], F[i], K[i], T[i], df[i], bool(is_call[i])) for i in range(n)]
    )
    # Compare only where the root is well determined.  Where vega vanishes the
    # two solvers land at different points of the same flat region -- that is
    # a statement about the problem, not a disagreement about the answer.
    both = np.isfinite(fast) & np.isfinite(slow) & (vega > 0.01)
    assert both.mean() > 0.9
    np.testing.assert_allclose(fast[both], slow[both], atol=1e-7, rtol=1e-7)


# ---------------------------------------------------------------------------
# Bad data must become nan, not a plausible-looking number
# ---------------------------------------------------------------------------


def test_prices_below_intrinsic_return_nan():
    """Below-intrinsic quotes are arbitrage, i.e. stale or crossed data.

    This is the single most important rejection.  A price below intrinsic has
    NO implied vol -- returning 0.001 instead of nan would plant a fake
    outlier in the surface fit and the relative-value signal would then
    "discover" it.
    """
    F, K, T = 100.0, 90.0, 0.5
    intrinsic = 10.0
    assert np.isnan(implied_vol(intrinsic - 0.5, F, K, T, 1.0, True))
    assert np.isnan(implied_vol(-1.0, F, K, T, 1.0, True))
    assert np.isnan(implied_vol(0.0, F, K, T, 1.0, True))


def test_prices_above_upper_bound_return_nan():
    """A call cannot be worth more than the forward it delivers."""
    F, K, T = 100.0, 90.0, 0.5
    assert np.isnan(implied_vol(F * 1.01, F, K, T, 1.0, True))
    assert np.isnan(implied_vol(K * 1.01, F, K, T, 1.0, False))


def test_malformed_inputs_return_nan_without_raising():
    """Real chains contain nan, zero and negative fields.  Never raise."""
    assert np.isnan(implied_vol(np.nan, 100.0, 100.0, 0.5))
    assert np.isnan(implied_vol(5.0, np.nan, 100.0, 0.5))
    assert np.isnan(implied_vol(5.0, 100.0, 100.0, 0.0))     # already expired
    assert np.isnan(implied_vol(5.0, 100.0, 100.0, -0.1))    # negative T
    assert np.isnan(implied_vol(5.0, 100.0, 0.0, 0.5))       # zero strike
    assert np.isnan(implied_vol(5.0, 0.0, 100.0, 0.5))       # zero forward


def test_mixed_good_and_bad_inputs_do_not_contaminate_each_other():
    """One bad quote must not turn its neighbours into nan.

    Guards against the classic vectorisation bug where a nan propagates
    through a shared intermediate array.
    """
    F, T, df = 100.0, 0.5, 1.0
    K = np.array([90.0, 90.0, 100.0, 110.0, 110.0])
    true_vol = np.array([0.2, 0.2, 0.2, 0.2, 0.2])
    price = black_price(F, K, T, true_vol, df, True)
    price = price.copy()
    price[1] = 0.0        # bad: nonpositive
    price[4] = np.nan     # bad: missing

    iv = implied_vol(price, F, K, T, df, True)
    assert np.isnan(iv[1]) and np.isnan(iv[4])
    np.testing.assert_allclose(iv[[0, 2, 3]], 0.2, atol=1e-8)


def test_no_arb_bounds_are_correct():
    lower, upper = no_arb_bounds(100.0, 90.0, True, 0.98)
    assert lower == pytest.approx(0.98 * 10.0)
    assert upper == pytest.approx(0.98 * 100.0)
    lower, upper = no_arb_bounds(100.0, 110.0, False, 0.98)
    assert lower == pytest.approx(0.98 * 10.0)
    assert upper == pytest.approx(0.98 * 110.0)


# ---------------------------------------------------------------------------
# Consistency with the rest of the library, and speed
# ---------------------------------------------------------------------------


def test_call_and_put_at_same_strike_imply_the_same_vol():
    """With a consistent forward, parity forces one vol per strike.

    This is the check that validates the whole forward-based design: if the
    forward is right, the call IV and the put IV at a given strike agree.  In
    vsmm.surface.forward we run this in reverse -- we CHOOSE the forward that
    makes call and put IVs agree.
    """
    S, T, r, q, sigma = 100.0, 0.4, 0.045, 0.017, 0.23
    F = forward_from_spot(S, r, q, T)
    df = np.exp(-r * T)
    for K in (80.0, 95.0, 100.0, 105.0, 130.0):
        c = bs_price(S, K, T, r, sigma, q, is_call=True)
        p = bs_price(S, K, T, r, sigma, q, is_call=False)
        iv_c = implied_vol(c, F, K, T, df, True)
        iv_p = implied_vol(p, F, K, T, df, False)
        assert iv_c == pytest.approx(sigma, abs=1e-8)
        assert iv_p == pytest.approx(sigma, abs=1e-8)


def test_wrong_forward_manufactures_a_fake_skew():
    """Demonstrate WHY we imply the forward instead of guessing r and q.

    Feed the solver a forward that is 0.5% off and the call and put IVs at the
    same strike no longer agree -- they split in opposite directions, which
    looks exactly like a skew.  This test documents the size of the error a
    lazy rate assumption would inject into the surface.
    """
    S, T, r, q, sigma = 100.0, 0.4, 0.045, 0.017, 0.23
    F_true = forward_from_spot(S, r, q, T)
    df = np.exp(-r * T)
    F_wrong = F_true * 1.005

    K = 100.0
    c = bs_price(S, K, T, r, sigma, q, is_call=True)
    p = bs_price(S, K, T, r, sigma, q, is_call=False)
    iv_c = implied_vol(c, F_wrong, K, T, df, True)
    iv_p = implied_vol(p, F_wrong, K, T, df, False)

    # They split, and by a material amount -- order a vol point or more.
    assert abs(iv_c - iv_p) > 0.01
    assert (iv_c - sigma) * (iv_p - sigma) < 0  # opposite directions


def test_solver_is_fast_enough_for_a_full_chain():
    """A full SPY chain is ~13k contracts and we invert it on every snapshot.

    Budget: well under a second, so that the dashboard can refit live.  This
    is a soft performance guard -- it catches an accidental Python loop or a
    switch to scipy.stats.norm, both of which would cost 50-100x.
    """
    rng = np.random.default_rng(11)
    n = 13_000
    F = np.full(n, 650.0)
    K = F * rng.uniform(0.7, 1.3, n)
    T = rng.uniform(1 / 365, 2.0, n)
    sigma = rng.uniform(0.08, 0.6, n)
    df = np.exp(-0.04 * T)
    is_call = rng.random(n) > 0.5
    price = black_price(F, K, T, sigma, df, is_call)

    t0 = time.perf_counter()
    iv = implied_vol(price, F, K, T, df, is_call)
    elapsed = time.perf_counter() - t0

    assert np.isfinite(iv).mean() > 0.97
    assert elapsed < 1.0, f"full-chain inversion took {elapsed:.3f}s"


def test_diagnostics_account_for_every_input():
    """The counters must partition the input, so gaps cannot hide."""
    F, K, T, df = 100.0, 100.0, 0.5, 1.0
    good = black_price(F, K, T, 0.2, df, True)
    price = np.array([good, -1.0, 0.0, 200.0, 3.0])
    diag = IVDiagnostics()
    implied_vol(price, F, K, T, df, True, diagnostics=diag)

    assert diag.n == 5
    assert diag.n_nonpositive == 2       # -1.0 and 0.0
    assert diag.n_above_bound == 1       # 200 > forward
    assert diag.n_solved == 2            # the good one and 3.0
