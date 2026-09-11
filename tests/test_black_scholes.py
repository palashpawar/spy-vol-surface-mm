"""Correctness tests for the analytic pricer.

The strategy here is to never test a formula against itself.  Each test
below pins the code against something external to it:

  1. published reference values (Hull, 9th ed.)
  2. put-call parity, which must hold as an identity regardless of the model
  3. arbitrage bounds, which must hold for any sane price
  4. finite differences, which check the Greeks against the price function
  5. limiting cases where the answer is known exactly without any model

If all five pass, the odds of a sign error or a misplaced factor surviving
are very low.
"""

from __future__ import annotations

import numpy as np
import pytest

from vsmm.pricing.black_scholes import (
    bs_price,
    bs_greeks,
    black_price,
    black_vega,
    forward_from_spot,
)


# ---------------------------------------------------------------------------
# 1. Reference values
# ---------------------------------------------------------------------------


def test_hull_textbook_value():
    """Hull, Options Futures and Other Derivatives, 9th ed., Ch.15 worked example.

    S=42, K=40, r=10%, sigma=20%, T=0.5 -> call 4.76, put 0.81
    """
    call = bs_price(42.0, 40.0, 0.5, 0.10, 0.20, is_call=True)
    put = bs_price(42.0, 40.0, 0.5, 0.10, 0.20, is_call=False)
    assert call == pytest.approx(4.759, abs=1e-3)
    assert put == pytest.approx(0.808, abs=1e-3)


def test_atm_forward_approximation():
    """For an at-the-money-FORWARD option, price ~ 0.3989 * F * sigma * sqrt(T).

    This follows from Phi(x) ~ 0.5 + phi(0)x for small x and is the
    approximation traders use to convert premium to vol in their head.  It
    should be accurate to well under a percent for short-dated options.
    """
    F, T, sigma = 100.0, 0.08, 0.18
    exact = black_price(F, F, T, sigma, df=1.0, is_call=True)
    approx = 0.39894228 * F * sigma * np.sqrt(T)
    assert exact == pytest.approx(approx, rel=2e-3)


# ---------------------------------------------------------------------------
# 2. Put-call parity
# ---------------------------------------------------------------------------


def test_put_call_parity_holds_everywhere():
    """C - P = df*(F - K) must hold exactly, for every input, by construction.

    Parity is a no-arbitrage identity: it does not depend on Black-Scholes
    being the right model.  If it fails, the code is wrong -- there is no
    "but the model assumes..." defence available.
    """
    rng = np.random.default_rng(0)
    n = 5000
    S = rng.uniform(20, 500, n)
    K = S * rng.uniform(0.5, 1.8, n)
    T = rng.uniform(1 / 365, 3.0, n)
    r = rng.uniform(-0.01, 0.08, n)
    q = rng.uniform(0.0, 0.05, n)
    sigma = rng.uniform(0.02, 1.5, n)

    call = bs_price(S, K, T, r, sigma, q, is_call=True)
    put = bs_price(S, K, T, r, sigma, q, is_call=False)
    F = forward_from_spot(S, r, q, T)
    df = np.exp(-r * T)

    np.testing.assert_allclose(call - put, df * (F - K), rtol=1e-11, atol=1e-9)


# ---------------------------------------------------------------------------
# 3. Arbitrage bounds and monotonicity
# ---------------------------------------------------------------------------


def test_prices_respect_arbitrage_bounds():
    """A call must sit between its intrinsic value and the forward itself.

    max(F-K, 0)*df <= C <= F*df.  Violating the lower bound is free money;
    violating the upper bound means the option costs more than the stock.
    """
    rng = np.random.default_rng(1)
    n = 5000
    F = rng.uniform(20, 500, n)
    K = F * rng.uniform(0.3, 3.0, n)
    T = rng.uniform(1 / 365, 3.0, n)
    sigma = rng.uniform(0.02, 2.0, n)
    df = np.exp(-0.04 * T)

    call = black_price(F, K, T, sigma, df, is_call=True)
    put = black_price(F, K, T, sigma, df, is_call=False)

    assert np.all(call >= df * np.maximum(F - K, 0.0) - 1e-10)
    assert np.all(call <= df * F + 1e-10)
    assert np.all(put >= df * np.maximum(K - F, 0.0) - 1e-10)
    assert np.all(put <= df * K + 1e-10)


def test_price_is_monotone_increasing_in_vol():
    """Higher vol -> higher price, always.

    This is the property the implied-vol solver depends on: monotonicity is
    what makes the inversion well-posed and lets us bracket the root.

    Note the two-tier assertion.  Non-decreasing must hold EVERYWHERE.
    Strictly increasing can only be checked where vega is above the float64
    noise floor: a 1%-vol option 40 points in the money is worth intrinsic
    plus about 1e-300, which is not representable, so consecutive prices come
    back bit-identical.  That is a property of the arithmetic, not a bug -- but
    it is exactly why the IV solver needs a vega floor rather than pure Newton.
    """
    vols = np.linspace(0.01, 3.0, 400)
    for K in (60.0, 100.0, 160.0):
        prices = black_price(100.0, K, 0.5, vols, 1.0, is_call=True)
        assert np.all(np.diff(prices) >= 0), f"price decreased in vol at K={K}"

        vega = black_vega(100.0, K, 0.5, vols)
        resolvable = vega > 1e-8
        assert np.all(np.diff(prices)[resolvable[:-1]] > 0)
        assert resolvable.sum() > 300  # sanity: most of the range IS resolvable


# ---------------------------------------------------------------------------
# 4. Greeks vs finite differences
# ---------------------------------------------------------------------------


def _fd(f, x, h):
    """Central difference: (f(x+h) - f(x-h)) / 2h."""
    return (f(x + h) - f(x - h)) / (2.0 * h)


@pytest.mark.parametrize("is_call", [True, False])
@pytest.mark.parametrize("K", [80.0, 100.0, 125.0])
def test_greeks_match_finite_differences(K, is_call):
    """Every first- and second-order Greek, checked numerically.

    This is the single most valuable test in the file.  The analytic Greeks
    and the price function are written independently, so agreement to 6+
    digits means both are almost certainly right.  A sign error, a missing
    exp(-qT), or a factor of 2 in gamma all die here.
    """
    S, T, r, sigma, q = 100.0, 0.75, 0.04, 0.25, 0.015
    g = bs_greeks(S, K, T, r, sigma, q, is_call=is_call)

    price_of_S = lambda s: bs_price(s, K, T, r, sigma, q, is_call=is_call)
    price_of_vol = lambda v: bs_price(S, K, T, r, v, q, is_call=is_call)
    price_of_r = lambda rr: bs_price(S, K, T, rr, sigma, q, is_call=is_call)
    # Theta is d/dt, i.e. MINUS d/dT: as calendar time moves forward, time to
    # expiry shrinks.  This sign flip is a classic bug.
    price_of_T = lambda t: bs_price(S, K, t, r, sigma, q, is_call=is_call)

    assert g.delta == pytest.approx(_fd(price_of_S, S, 1e-4), rel=1e-6)
    assert g.vega == pytest.approx(_fd(price_of_vol, sigma, 1e-5), rel=1e-6)
    assert g.rho == pytest.approx(_fd(price_of_r, r, 1e-6), rel=1e-5)
    assert g.theta == pytest.approx(-_fd(price_of_T, T, 1e-5), rel=1e-5)

    # gamma = second derivative in spot
    h = 1e-3
    gamma_fd = (price_of_S(S + h) - 2 * price_of_S(S) + price_of_S(S - h)) / h**2
    assert g.gamma == pytest.approx(gamma_fd, rel=1e-4)

    # volga = second derivative in vol
    hv = 1e-4
    volga_fd = (price_of_vol(sigma + hv) - 2 * price_of_vol(sigma) + price_of_vol(sigma - hv)) / hv**2
    assert g.volga == pytest.approx(volga_fd, rel=1e-3)

    # vanna = cross derivative d2/dS dsigma, computed as d(delta)/dsigma
    delta_of_vol = lambda v: bs_greeks(S, K, T, r, v, q, is_call=is_call).delta
    assert g.vanna == pytest.approx(_fd(delta_of_vol, sigma, 1e-5), rel=1e-5)


def test_vega_is_identical_for_calls_and_puts():
    """Follows from parity: C - P is vol-independent, so dC/dsigma = dP/dsigma.

    Same argument applies to gamma and theta's optionality term.  Any Greek
    that differs between a call and a put at the same strike must be traceable
    to the df*(F-K) parity term -- delta and rho are, vega and gamma are not.
    """
    S, K, T, r, sigma, q = 100.0, 110.0, 0.5, 0.03, 0.3, 0.01
    c = bs_greeks(S, K, T, r, sigma, q, is_call=True)
    p = bs_greeks(S, K, T, r, sigma, q, is_call=False)
    assert c.vega == pytest.approx(p.vega, rel=1e-12)
    assert c.gamma == pytest.approx(p.gamma, rel=1e-12)

    # The standalone solver-facing vega must agree with the full Greeks object
    # once both are expressed on the same forward and discount factor.
    F = forward_from_spot(S, r, q, T)
    assert black_vega(F, K, T, sigma, np.exp(-r * T)) == pytest.approx(c.vega, rel=1e-12)

    # delta and rho DO differ, and by exactly the parity amount
    assert c.delta - p.delta == pytest.approx(np.exp(-q * T), rel=1e-12)


def test_forward_theta_matches_finite_difference_at_fixed_forward():
    """Pin the fixed-forward theta separately from the fixed-spot one.

    Both numbers are legitimate; they answer different questions.  This test
    exists so that a future refactor cannot silently swap one for the other --
    which would look fine in a smoke test but corrupt P&L attribution, where
    theta and delta*carry must not double-count.
    """
    from vsmm.pricing.black_scholes import black_greeks

    F, K, T, sigma, r = 105.0, 100.0, 0.75, 0.25, 0.04
    g = black_greeks(F, K, T, sigma, np.exp(-r * T), is_call=True)

    def price_of_T(t):
        # F held CONSTANT while T varies -- note df must still move with T
        return black_price(F, K, t, sigma, np.exp(-r * t), True)

    assert g.theta == pytest.approx(-_fd(price_of_T, T, 1e-5), rel=1e-5)


def test_spot_and_forward_theta_differ_by_the_carry_term():
    """The gap between the two theta conventions should be ~ (r-q)*S*delta.

    Demonstrates the two numbers are related by a known, explainable amount
    rather than one of them simply being wrong.
    """
    from vsmm.pricing.black_scholes import black_greeks

    S, K, T, r, sigma, q = 100.0, 100.0, 0.75, 0.04, 0.25, 0.015
    F = forward_from_spot(S, r, q, T)
    spot_theta = bs_greeks(S, K, T, r, sigma, q, is_call=True).theta
    g_fwd = black_greeks(F, K, T, sigma, np.exp(-r * T), is_call=True, spot=S)

    gap = g_fwd.theta - spot_theta
    assert gap == pytest.approx((r - q) * S * g_fwd.delta, rel=0.02)


# ---------------------------------------------------------------------------
# 5. Limiting cases where the answer needs no model
# ---------------------------------------------------------------------------


def test_zero_vol_gives_discounted_intrinsic():
    """With no uncertainty the option is a forward contract on the payoff."""
    assert black_price(100.0, 90.0, 1.0, 0.0, 0.95, True) == pytest.approx(0.95 * 10.0)
    assert black_price(100.0, 110.0, 1.0, 0.0, 0.95, True) == pytest.approx(0.0)
    assert black_price(100.0, 110.0, 1.0, 0.0, 0.95, False) == pytest.approx(0.95 * 10.0)


def test_expired_option_gives_intrinsic_not_nan():
    """Chains contain expiring contracts; they must not produce nan."""
    p = black_price(100.0, 95.0, 0.0, 0.3, 1.0, True)
    assert np.isfinite(p) and p == pytest.approx(5.0)
    g = bs_greeks(100.0, 95.0, 0.0, 0.03, 0.3, 0.0, is_call=True)
    assert np.isfinite(g.price) and np.isfinite(g.delta)
    assert g.delta == pytest.approx(1.0)  # in the money at expiry
    assert g.gamma == 0.0 and g.vega == 0.0


def test_infinite_vol_limit():
    """As vol -> inf a call approaches the forward and a put approaches the strike.

    Intuition: with unbounded vol the stock either goes to zero or to infinity,
    so a call is worth the whole forward and a put is worth the whole strike.
    """
    call = black_price(100.0, 100.0, 1.0, 60.0, 1.0, True)
    put = black_price(100.0, 100.0, 1.0, 60.0, 1.0, False)
    assert call == pytest.approx(100.0, rel=1e-6)
    assert put == pytest.approx(100.0, rel=1e-6)


def test_deep_out_of_the_money_is_zero_not_nan():
    """Extreme strikes underflow the CDF; they must floor at 0 cleanly."""
    p = black_price(100.0, 100000.0, 0.01, 0.15, 1.0, True)
    assert np.isfinite(p) and 0.0 <= p < 1e-12


def test_vectorisation_matches_scalar_loop():
    """The vectorised path and the scalar path must agree exactly."""
    rng = np.random.default_rng(2)
    n = 200
    S = rng.uniform(50, 150, n)
    K = rng.uniform(50, 150, n)
    T = rng.uniform(0.01, 2.0, n)
    sigma = rng.uniform(0.05, 0.9, n)
    is_call = rng.random(n) > 0.5

    vec = bs_price(S, K, T, 0.04, sigma, 0.01, is_call=is_call)
    loop = np.array(
        [bs_price(S[i], K[i], T[i], 0.04, sigma[i], 0.01, is_call=bool(is_call[i])) for i in range(n)]
    )
    np.testing.assert_allclose(vec, loop, rtol=1e-13)


def test_forward_and_spot_parameterisations_agree():
    """The two APIs are the same model; they must produce the same number."""
    S, K, T, r, q, sigma = 123.0, 130.0, 0.6, 0.045, 0.018, 0.22
    F = forward_from_spot(S, r, q, T)
    assert black_price(F, K, T, sigma, np.exp(-r * T), True) == pytest.approx(
        bs_price(S, K, T, r, sigma, q, is_call=True), rel=1e-13
    )
