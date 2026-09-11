"""Tests for the tree and Monte Carlo pricers.

Three independent methods now price the same contract: closed form, lattice,
and simulation.  They share no numerical machinery, so agreement between them
is strong evidence all three are right.  Where they SHOULD disagree (American
vs European) the tests pin the sign and rough size of the gap, because
"American is worth more" is a testable economic statement, not a vibe.
"""

from __future__ import annotations

import numpy as np
import pytest

from vsmm.pricing.binomial import (
    binomial_greeks,
    binomial_price,
    early_exercise_premium,
)
from vsmm.pricing.black_scholes import bs_greeks, bs_price
from vsmm.pricing.monte_carlo import (
    geometric_asian_price,
    mc_american_lsm,
    mc_asian,
    mc_european,
)

# A single realistic contract used across the file: roughly a 3-month
# at-the-money SPY option at plausible rates.
BASE = dict(S=100.0, K=100.0, T=0.25, r=0.045, sigma=0.20, q=0.015)


# ---------------------------------------------------------------------------
# Trees converge to the closed form
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("is_call", [True, False])
@pytest.mark.parametrize("K", [85.0, 100.0, 115.0])
def test_lr_tree_matches_black_scholes_for_european(K, is_call):
    """Leisen-Reimer with 201 steps should be within a hundredth of a cent.

    This is the accuracy claim that justifies using few steps.  If it fails,
    the lattice parameters are wrong -- most likely the martingale condition
    p*u + (1-p)*d = exp((r-q)dt).
    """
    args = {**BASE, "K": K}
    tree = binomial_price(**args, is_call=is_call, n_steps=201, american=False, method="lr")
    exact = float(bs_price(args["S"], K, args["T"], args["r"], args["sigma"], args["q"], is_call=is_call))
    assert tree == pytest.approx(exact, abs=1e-4)


def test_convergence_rates_are_first_and_second_order():
    """Pin the ORDER of convergence, not an arbitrary tolerance.

    Theory says CRR is O(1/n) and Leisen-Reimer is O(1/n^2).  So doubling the
    step count should shrink the CRR error by ~2x and the LR error by ~4x.
    Testing the rate is far more informative than testing a magnitude: it
    catches a lattice that is accidentally first-order (e.g. LR with an even
    n, which puts the strike back between nodes) even when the absolute error
    still looks small.
    """
    exact = float(bs_price(100.0, 100.0, 1.0, 0.05, 0.25, 0.0, is_call=True))
    ns = [51, 101, 201, 401, 801]

    crr_err = np.array(
        [abs(binomial_price(100.0, 100.0, 1.0, 0.05, 0.25, 0.0, True, n, False, "crr") - exact) for n in ns]
    )
    lr_err = np.array(
        [abs(binomial_price(100.0, 100.0, 1.0, 0.05, 0.25, 0.0, True, n, False, "lr") - exact) for n in ns]
    )

    crr_rate = crr_err[:-1] / crr_err[1:]
    lr_rate = lr_err[:-1] / lr_err[1:]
    assert np.all((crr_rate > 1.8) & (crr_rate < 2.2)), f"CRR not O(1/n): {crr_rate}"
    assert np.all((lr_rate > 3.6) & (lr_rate < 4.3)), f"LR not O(1/n^2): {lr_rate}"

    # Consequence: LR at 51 steps beats CRR at 801.
    assert lr_err[0] < crr_err[-1]
    assert lr_err[-1] < crr_err[-1] / 1000.0


def test_crr_error_oscillates_in_n_while_lr_does_not():
    """The CRR sawtooth, demonstrated rather than asserted.

    Increment n by one and the CRR error FLIPS SIGN, because the strike's
    position relative to the nearest terminal node jumps.  Over n = 60..80 the
    signed error alternates +0.035, -0.043, +0.034, -0.041, ...  This is why
    "just use more steps" does not fix CRR: at any given n you could be on
    either branch, and averaging adjacent n is a real technique people use to
    patch it.

    Leisen-Reimer places the strike ON a node by construction, so its error is
    monotone and single-signed -- which is what lets us trust a 201-step tree.
    """
    exact = float(bs_price(100.0, 110.0, 1.0, 0.05, 0.25, 0.0, is_call=True))
    crr = np.array(
        [binomial_price(100.0, 110.0, 1.0, 0.05, 0.25, 0.0, True, n, False, "crr") - exact
         for n in range(60, 81)]
    )
    # Signed error changes sign on almost every step.
    sign_flips = int((np.sign(crr[:-1]) != np.sign(crr[1:])).sum())
    assert sign_flips >= 15, f"expected a sawtooth, got {sign_flips} flips"

    lr = np.array(
        [binomial_price(100.0, 110.0, 1.0, 0.05, 0.25, 0.0, True, n, False, "lr") - exact
         for n in range(61, 82, 2)]
    )
    assert np.all(np.sign(lr) == np.sign(lr[0]))          # never changes sign
    assert np.all(np.diff(np.abs(lr)) < 0)                 # strictly improving


def test_tree_delta_and_gamma_match_analytic():
    """Lattice Greeks come from the tree's own geometry; check against BSM.

    Tolerances are loose compared with the finite-difference tests on the
    analytic Greeks, because these ARE finite differences -- over the lattice
    spacing, which at 501 steps is about 0.5% of spot.
    """
    g_tree = binomial_greeks(**BASE, is_call=True, n_steps=501, american=False, method="lr")
    g_exact = bs_greeks(BASE["S"], BASE["K"], BASE["T"], BASE["r"], BASE["sigma"], BASE["q"], is_call=True)

    assert g_tree.price == pytest.approx(float(g_exact.price), abs=1e-4)
    assert g_tree.delta == pytest.approx(float(g_exact.delta), abs=2e-3)
    assert g_tree.gamma == pytest.approx(float(g_exact.gamma), rel=5e-2)
    assert g_tree.vega == pytest.approx(float(g_exact.vega), rel=1e-3)
    assert g_tree.theta == pytest.approx(float(g_exact.theta), rel=2e-2)
    assert g_tree.rho == pytest.approx(float(g_exact.rho), rel=1e-2)


def test_crr_rejects_a_mis_specified_lattice():
    """Too few steps at very high vol gives a risk-neutral p outside (0,1).

    That lattice is not a valid measure and would return an arbitrageable
    price.  Raising is the right behaviour -- a silently wrong price is worse
    than a crash.
    """
    # A high financing rate with low vol and few steps makes the drift outrun
    # the lattice: exp((r-q)*dt) > exp(sigma*sqrt(dt)) = u, so the risk-neutral
    # up-probability exceeds 1.  Economically that lattice says the asset grows
    # faster than its best case, which is an arbitrage.
    with pytest.raises(ValueError, match="risk-neutral"):
        binomial_price(100.0, 100.0, 4.0, 1.0, 0.05, 0.0, True, n_steps=3, method="crr")


# ---------------------------------------------------------------------------
# American exercise: the economics must come out right
# ---------------------------------------------------------------------------


def test_american_call_on_non_dividend_payer_is_never_exercised_early():
    """With q = 0 the early-exercise premium on a call is exactly zero.

    Intuition: exercising early throws away time value AND pays the strike
    sooner than necessary, losing the interest on it.  Never optimal.  If this
    test shows a positive premium, the tree's exercise test is firing when it
    should not.
    """
    prem = early_exercise_premium(100.0, 90.0, 1.0, 0.05, 0.25, q=0.0, is_call=True, n_steps=501)
    assert prem == pytest.approx(0.0, abs=1e-9)


def test_american_put_always_has_positive_early_exercise_premium():
    """Exercising a put early converts it to cash that earns interest.

    That interest on the strike is worth something whenever r > 0, so the
    premium is strictly positive, and it should GROW with moneyness, rates,
    and time.
    """
    prem_atm = early_exercise_premium(100.0, 100.0, 1.0, 0.05, 0.25, q=0.0, is_call=False)
    prem_itm = early_exercise_premium(100.0, 120.0, 1.0, 0.05, 0.25, q=0.0, is_call=False)
    prem_lowrate = early_exercise_premium(100.0, 100.0, 1.0, 0.001, 0.25, q=0.0, is_call=False)

    assert prem_atm > 0
    assert prem_itm > prem_atm          # deeper in the money -> more to gain
    assert prem_lowrate < prem_atm      # less interest to capture


def test_american_dividend_call_can_be_exercised_early():
    """With a large dividend yield the call premium turns positive.

    You exercise to capture the dividend you would otherwise miss.  This is
    the one case where an American call has real early-exercise value, and it
    is exactly the situation SPY's quarterly dividends create for deep ITM
    calls.
    """
    prem = early_exercise_premium(100.0, 70.0, 1.0, 0.05, 0.20, q=0.08, is_call=True, n_steps=501)
    assert prem > 0.01


def test_american_price_bounds():
    """American >= European >= intrinsic, always."""
    for is_call in (True, False):
        eur = binomial_price(**BASE, is_call=is_call, n_steps=301, american=False)
        amer = binomial_price(**BASE, is_call=is_call, n_steps=301, american=True)
        intrinsic = max(BASE["S"] - BASE["K"], 0.0) if is_call else max(BASE["K"] - BASE["S"], 0.0)
        assert amer >= eur - 1e-10
        assert eur >= intrinsic - 1e-10


# ---------------------------------------------------------------------------
# Monte Carlo
# ---------------------------------------------------------------------------


def test_mc_european_price_is_within_its_own_error_bars():
    """Is the truth inside the stated error bars?

    Checking |mc - exact| < some_hand_picked_tolerance is a weak test -- you
    can always choose a tolerance that passes.  Measuring the miss in units of
    the estimator's OWN standard error tests the price and the error bar
    together: a correct price with an understated error bar fails, as it
    should.

    Deliberately 3 sigma, not 2.  A single 95% interval misses 5% of the time
    BY DESIGN, so asserting on one is inherently flaky -- it would fail one
    run in twenty for no reason and teach everyone to ignore the suite.  The
    rigorous coverage claim belongs in test_mc_calibration_over_many_seeds
    below, which checks the 95% rate across 40 independent runs; this test
    just catches gross breakage on one.
    """
    exact = float(bs_price(**BASE, is_call=True))
    res = mc_european(**BASE, is_call=True, n_paths=400_000, seed=1)
    z_score = abs(res.price - exact) / res.stderr
    assert z_score < 3.0, f"price {res.price:.5f} is {z_score:.1f} sigma from {exact:.5f}"
    # And the error bar should be tight enough to be useful at this path count:
    # under a cent on a $4.34 option, i.e. better than the tick size.
    assert res.stderr < 0.006


def test_mc_calibration_over_many_seeds():
    """Across 40 independent runs, ~95% of CIs should contain the truth.

    This is a test of the ESTIMATOR, not of one estimate.  If the standard
    error were wrong by a factor of two, coverage would collapse and this
    would catch it where a single-run test never would.
    """
    exact = float(bs_price(**BASE, is_call=True))
    hits = 0
    n_runs = 40
    for seed in range(n_runs):
        res = mc_european(**BASE, is_call=True, n_paths=40_000, seed=seed)
        lo, hi = res.ci95
        hits += int(lo <= exact <= hi)
    # Slack for 40 draws from Binomial(40, 0.95): P(hits <= 33) is about 1.3%,
    # so 34 is a threshold that a correct estimator passes essentially always
    # while a 1.5x-understated error bar (which is what the naive
    # std/sqrt(n) formula gives with antithetic sampling) fails reliably.
    assert hits >= 34, f"only {hits}/{n_runs} CIs covered the true price"


def test_control_variate_actually_reduces_variance():
    """Claiming variance reduction is cheap; measuring it is the point.

    For an at-the-money option most of the payoff's variance IS the terminal
    spot's variance, so regressing it out should cut the variance several-fold.
    """
    with_cv = mc_european(**BASE, is_call=True, n_paths=200_000, control_variate=True, seed=3)
    without = mc_european(**BASE, is_call=True, n_paths=200_000, control_variate=False, seed=3)
    assert with_cv.variance_reduction > 3.0
    assert with_cv.stderr < without.stderr / 1.7


def test_antithetic_reduces_variance_on_its_own():
    """Same random numbers, mirrored: lower variance for a monotone payoff.

    Holds only when NO control variate is active -- see the next test.
    """
    anti = mc_european(**BASE, is_call=True, n_paths=100_000, antithetic=True, control_variate=False, seed=5)
    plain = mc_european(**BASE, is_call=True, n_paths=100_000, antithetic=False, control_variate=False, seed=5)
    assert anti.stderr < plain.stderr


def test_antithetic_and_control_variate_conflict():
    """Pin the finding that drives the default: the two techniques FIGHT.

    Antithetic sampling only cancels the ODD (antisymmetric in Z) part of the
    payoff.  A control variate on S_T removes precisely that part, leaving the
    EVEN part -- and an even function of Z is perfectly positively correlated
    between Z and -Z, so the antithetic pair reinforces instead of cancelling.

    Measured over independent runs rather than trusting one seed, because the
    effect is a variance claim and a single run cannot support it.
    """
    def spread(antithetic, control_variate, n_runs=120):
        prices = np.array([
            mc_european(**BASE, is_call=True, n_paths=20_000, antithetic=antithetic,
                        control_variate=control_variate, seed=s).price
            for s in range(n_runs)
        ])
        return prices.std(ddof=1)

    cv_only = spread(False, True)
    both = spread(True, True)
    naive = spread(False, False)

    # The control variate helps a lot on its own...
    assert cv_only < naive / 1.8
    # ...and adding antithetic on top makes it measurably WORSE.
    assert both > cv_only * 1.10, f"cv_only={cv_only:.5f} both={both:.5f}"


def test_pathwise_delta_matches_analytic():
    """Pathwise differentiation, checked against the closed-form delta.

    Pathwise deltas are much less noisy than bump-and-revalue because the same
    random draws are reused exactly.  The check is again against the estimator's
    own error bar.
    """
    exact = float(bs_greeks(**BASE, is_call=True).delta)
    res = mc_european(**BASE, is_call=True, n_paths=400_000, seed=9)
    assert abs(res.delta - exact) < 3.0 * res.delta_stderr
    assert res.delta_stderr < 0.002


def test_likelihood_ratio_gamma_is_unbiased_but_noisy():
    """LR gamma should land near the analytic value, with visibly worse noise.

    Documents the tradeoff: pathwise cannot do gamma (it would differentiate
    an indicator into a Dirac), LR can, but you pay for it in variance.  A
    loose tolerance here is honest, not sloppy.
    """
    exact = float(bs_greeks(**BASE, is_call=True).gamma)
    res = mc_european(**BASE, is_call=True, n_paths=2_000_000, seed=13)
    assert res.gamma == pytest.approx(exact, rel=0.05)


def test_ito_correction_is_present():
    """E[S_T] must equal the forward.  Catches a dropped -sigma^2/2 term.

    A missing Ito correction is the single most common simulation bug and it
    is invisible in a price comparison at low vol.  Testing the MEAN of the
    simulated terminal spot catches it immediately and unambiguously.
    """
    from vsmm.pricing.monte_carlo import _terminal_spot

    S, T, r, q, sigma = 100.0, 1.0, 0.05, 0.02, 0.60  # high vol magnifies the error
    rng = np.random.default_rng(0)
    S_T, _ = _terminal_spot(S, T, r, q, sigma, 2_000_000, rng, antithetic=True)
    forward = S * np.exp((r - q) * T)
    # Without the correction the mean would be high by exp(sigma^2 T/2) = 1.20
    assert S_T.mean() == pytest.approx(forward, rel=5e-4)


# ---------------------------------------------------------------------------
# Longstaff-Schwartz
# ---------------------------------------------------------------------------


def test_lsm_american_put_matches_the_tree():
    """LSM should agree with a converged lattice to a cent or two.

    LSM is slightly LOW-biased by construction: the regression gives an
    imperfect exercise rule, and a suboptimal rule is worth less than the
    optimal one.  The test allows that bias in one direction only, which is a
    stronger statement than a symmetric tolerance.
    """
    args = dict(S=100.0, K=105.0, T=1.0, r=0.05, sigma=0.25, q=0.0)
    tree = binomial_price(**args, is_call=False, n_steps=2001, american=True, method="lr")
    lsm = mc_american_lsm(**args, is_call=False, n_paths=200_000, n_steps=50, degree=3, seed=21)

    assert lsm.price < tree + 3 * lsm.stderr          # never materially above
    assert lsm.price > tree - 0.10                     # and close from below
    assert lsm.price > binomial_price(**args, is_call=False, n_steps=201, american=False)


def test_lsm_matches_european_when_early_exercise_is_worthless():
    """A zero-rate, zero-dividend American CALL is just a European call.

    Good LSM sanity check: the algorithm has to decide never to exercise, on
    its own, from the regression.  If it exercises spuriously the price comes
    out BELOW the European value, which is impossible for an American option
    and so is an unambiguous bug signal.
    """
    args = dict(S=100.0, K=100.0, T=1.0, r=0.0, sigma=0.25, q=0.0)
    euro = float(bs_price(**args, is_call=True))
    lsm = mc_american_lsm(**args, is_call=True, n_paths=200_000, n_steps=40, seed=31)
    assert lsm.price > euro - 3 * lsm.stderr - 0.02
    assert lsm.price < euro + 3 * lsm.stderr + 0.02


# ---------------------------------------------------------------------------
# Asian: the case with no closed form
# ---------------------------------------------------------------------------


def test_geometric_asian_closed_form_matches_its_own_simulation():
    """Validate the control variate's analytic mean before trusting it.

    If the closed form is wrong, the control variate BIASES the arithmetic
    Asian price rather than just failing to help -- a silent error.  So it
    gets its own test against a direct simulation of the geometric payoff.
    """
    S, K, T, r, sigma, q, n_steps = 100.0, 100.0, 1.0, 0.04, 0.25, 0.0, 25
    analytic = geometric_asian_price(S, K, T, r, sigma, q, True, n_steps)

    rng = np.random.default_rng(77)
    n = 500_000
    dt = T / n_steps
    z = rng.standard_normal((n // 2, n_steps))
    z = np.concatenate([z, -z], axis=0)
    logp = np.log(S) + np.cumsum((r - q - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * z, axis=1)
    geo = np.exp(logp.mean(axis=1))
    payoff = np.exp(-r * T) * np.maximum(geo - K, 0.0)
    se = payoff.std(ddof=1) / np.sqrt(payoff.size)

    assert abs(analytic - payoff.mean()) < 3.5 * se


def test_asian_control_variate_gives_a_large_variance_reduction():
    """The geometric control should cut the standard error by >10x.

    This is the strongest control variate in the library and the reason the
    technique is worth knowing: arithmetic and geometric averages of the SAME
    path are ~99.9% correlated.
    """
    res = mc_asian(100.0, 100.0, 1.0, 0.04, 0.25, 0.0, True, n_paths=100_000, n_steps=25, seed=101)
    assert res.variance_reduction > 10.0
    # An arithmetic Asian is worth less than the corresponding vanilla,
    # because averaging reduces the effective volatility.
    vanilla = float(bs_price(100.0, 100.0, 1.0, 0.04, 0.25, 0.0, is_call=True))
    assert res.price < vanilla
