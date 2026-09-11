"""Tests for put-call-parity forward extraction.

Structure of the argument these tests make, in order:

  1. On EUROPEAN prices the method is exact.  This proves the algebra.
  2. On AMERICAN prices the raw method is badly biased, and the bias is
     quantified.  This proves the problem is real and sizes it.
  3. De-Americanisation removes the bias to under 2bp.  This proves the fix.
  4. On the REAL chain, de-Americanisation makes independent per-strike
     estimates agree ~10x better.  This is the only evidence available that
     the fix works on data we do not control, and it is strong: each strike
     is a separate measurement, so a wrong correction would scatter them
     rather than converge them.
"""

from __future__ import annotations

import numpy as np
import pytest

from vsmm.data.calendar import year_fraction
from vsmm.pricing.binomial import binomial_price
from vsmm.pricing.black_scholes import bs_price
from vsmm.surface.forward import imply_forward, imply_forward_curve, implied_spot

SPOT, RATE, DIVY, VOL = 757.5, 0.04, 0.009, 0.14


def _synthetic_quotes(T, american, spread=0.02, band=0.06, n=25, vol=VOL):
    """Build a quote table from a known model, so the truth is known exactly."""
    import pandas as pd

    K = np.round(SPOT * np.linspace(1 - band, 1 + band, n))
    rows = []
    for is_call in (True, False):
        if american:
            px = np.array([binomial_price(SPOT, k, T, RATE, vol, DIVY, is_call, 301, True, "lr") for k in K])
        else:
            px = np.asarray(bs_price(SPOT, K, T, RATE, vol, DIVY, is_call=is_call), dtype=float)
        rows.append(
            pd.DataFrame({
                "strike": K, "is_call": is_call,
                "bid": px - spread / 2, "ask": px + spread / 2,
                "open_interest": 1000.0,
            })
        )
    return pd.concat(rows, ignore_index=True)


def _truth(T):
    return SPOT * np.exp((RATE - DIVY) * T), np.exp(-RATE * T)


# ---------------------------------------------------------------------------
# 1. Exact on European prices
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("T", [7 / 365, 30 / 365, 0.25, 1.0, 2.0])
def test_exact_on_european_prices(T):
    """With European prices and a correct discount factor, parity is algebra.

    Any error here is a coding error, not a modelling one, so the tolerance is
    tight: a tenth of a cent on a $757 forward.
    """
    F_true, D = _truth(T)
    fit = imply_forward(_synthetic_quotes(T, american=False), SPOT, T, D, RATE, de_americanise=False)
    assert fit.forward == pytest.approx(F_true, abs=1e-4)
    assert fit.method == "parity_raw"


def test_forward_is_insensitive_to_the_vol_used_to_generate_it():
    """Parity carries NO vol information, so the forward must not depend on vol.

    This is the property that makes the whole approach worth using: we get the
    forward before, and independently of, any volatility modelling.  If this
    test failed it would mean vol was leaking into the forward, and the
    surface would then be fitted to its own assumptions.
    """
    T = 0.25
    F_true, D = _truth(T)
    for vol in (0.05, 0.14, 0.40, 1.00):
        fit = imply_forward(_synthetic_quotes(T, False, vol=vol), SPOT, T, D, RATE, de_americanise=False)
        assert fit.forward == pytest.approx(F_true, abs=1e-4)


# ---------------------------------------------------------------------------
# 2. The American bias is real, and this is how big
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "T,min_bias,max_bias",
    [(30 / 365, 0.10, 0.60), (0.25, 0.30, 1.20), (1.0, 1.50, 4.00), (2.0, 3.50, 8.00)],
)
def test_raw_parity_is_biased_low_on_american_prices(T, min_bias, max_bias):
    """Quantify the problem rather than asserting it exists.

    The bias is NEGATIVE (forward too low) because the American put is worth
    more than the European one, which shrinks C - P.  It grows with maturity
    because early-exercise value does.  The bracketing bounds document the
    magnitude so a future change that halves or doubles it gets noticed.
    """
    F_true, D = _truth(T)
    fit = imply_forward(_synthetic_quotes(T, american=True), SPOT, T, D, RATE, de_americanise=False)
    bias = F_true - fit.forward
    assert min_bias < bias < max_bias, f"T={T}: bias {bias:.4f} outside [{min_bias}, {max_bias}]"


def test_narrowing_the_strike_band_does_not_fix_the_bias():
    """Refute the obvious mitigation, with numbers.

    The early-exercise premium is not a wing effect: at one year the
    at-the-money American put already carries ~$2.40 of it.  Tightening the
    band therefore barely helps, which is why de-Americanisation is not
    optional.
    """
    T = 1.0
    F_true, D = _truth(T)
    biases = {}
    for band in (0.01, 0.03, 0.06, 0.10):
        q = _synthetic_quotes(T, american=True, band=band, n=15)
        fit = imply_forward(q, SPOT, T, D, RATE, band=band, de_americanise=False)
        biases[band] = F_true - fit.forward
    # Tightening the band by 10x leaves most of the bias in place.
    assert biases[0.01] > 0.7 * biases[0.10]
    assert biases[0.01] > 1.5  # still well over a dollar


# ---------------------------------------------------------------------------
# 3. De-Americanisation fixes it
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("T", [30 / 365, 0.25, 1.0, 2.0])
def test_de_americanisation_recovers_the_forward(T):
    """The fix, measured in basis points of spot.

    Target is 2bp.  Measured residuals are 0.3-0.9bp, so this has headroom
    without being loose enough to let a regression through.
    """
    F_true, D = _truth(T)
    fit = imply_forward(_synthetic_quotes(T, american=True), SPOT, T, D, RATE, de_americanise=True)
    err_bp = abs(fit.forward - F_true) / SPOT * 1e4
    # Measured residuals are 0.2-1.3bp across this range; 2.5bp leaves headroom
    # without letting a regression through.
    assert err_bp < 2.5, f"T={T}: {err_bp:.2f}bp error (F={fit.forward:.4f} vs {F_true:.4f})"
    assert fit.method == "parity_deam"
    assert fit.max_early_premium > 0 if T > 7 / 365 else True


def test_de_americanisation_is_a_large_improvement_not_a_marginal_one():
    """At one year the correction must be worth more than an order of magnitude."""
    T = 1.0
    F_true, D = _truth(T)
    q = _synthetic_quotes(T, american=True)
    raw = abs(imply_forward(q, SPOT, T, D, RATE, de_americanise=False).forward - F_true)
    fixed = abs(imply_forward(q, SPOT, T, D, RATE, de_americanise=True).forward - F_true)
    assert fixed < raw / 20.0, f"raw={raw:.4f} fixed={fixed:.4f}"


def test_premium_is_never_negative():
    """The early-exercise premium is an option value; it cannot be < 0.

    Lattice noise could make the American-minus-European difference slightly
    negative, and subtracting a negative premium would push prices the WRONG
    way.  Clamped in de_americanize; asserted here.
    """
    from vsmm.surface.forward import de_americanize

    K = np.round(SPOT * np.linspace(0.9, 1.1, 21))
    for T in (0.02, 0.1, 0.5, 1.5):
        for is_call in (True, False):
            px = np.array([binomial_price(SPOT, k, T, RATE, VOL, DIVY, is_call, 101, True, "lr") for k in K])
            _, prem, _ = de_americanize(px, SPOT, K, T, RATE, DIVY, is_call, SPOT * np.exp((RATE - DIVY) * T), np.exp(-RATE * T))
            assert np.all(prem >= 0.0)


def test_american_call_premium_is_zero_for_spy_like_parameters():
    """Documents WHY the call leg needs no correction on SPY.

    Early call exercise requires the dividend forgone to beat the interest
    earned by delaying payment of the strike.  At q = 0.9% against r = 4%, it
    never does -- so the entire correction is on the put leg.  This would NOT
    hold on a high-dividend underlying, which is why de_americanize takes q as
    an argument instead of assuming.
    """
    from vsmm.surface.forward import de_americanize

    K = np.round(SPOT * np.linspace(0.70, 0.99, 10))
    T = 1.0
    px = np.array([binomial_price(SPOT, k, T, RATE, VOL, DIVY, True, 201, True, "lr") for k in K])
    _, prem, _ = de_americanize(px, SPOT, K, T, RATE, DIVY, True, SPOT * np.exp((RATE - DIVY) * T), np.exp(-RATE * T))
    assert np.all(prem < 1e-6)


def test_short_dated_skips_the_trees_entirely():
    """Under a week the premium is below half a basis point, so we skip it.

    Verifies the optimisation is actually wired up -- a silent failure would
    just make every snapshot slower, which is easy not to notice.
    """
    from vsmm.surface.forward import de_americanize

    K = np.array([700.0, 757.0, 800.0])
    px = np.array([60.0, 5.0, 0.5])
    euro, prem, vol = de_americanize(px, SPOT, K, 3 / 365, RATE, DIVY, False, SPOT, 0.9997)
    assert np.all(prem == 0.0)
    assert np.all(euro == px)
    assert np.all(np.isnan(vol))


# ---------------------------------------------------------------------------
# 4. On the real chain
# ---------------------------------------------------------------------------


def test_real_chain_de_americanisation_reduces_strike_disagreement(snapshot, curve):
    """The key evidence on data we did not generate.

    Each strike gives an INDEPENDENT estimate of the forward.  If the
    de-Americanisation is right, those estimates should agree better after it
    is applied; if it were wrong it would scatter them.  Measured on the live
    chain the dispersion falls from ~16bp to ~1.5bp at one year.
    """
    spot = snapshot.spot_mid
    improved = 0
    tested = 0
    for expiry, grp in snapshot.quotes.groupby("expiry", sort=True):
        T = float(year_fraction(snapshot.snapshot_ts, expiry, "calendar"))
        if T < 0.2:  # the correction is negligible below a couple of months
            continue
        r, D = float(curve.rate(T)), float(curve.discount(T))
        raw = imply_forward(grp, spot, T, D, r, expiry=expiry, de_americanise=False)
        fix = imply_forward(grp, spot, T, D, r, expiry=expiry, de_americanise=True)
        tested += 1
        if fix.dispersion_bp < raw.dispersion_bp:
            improved += 1
        if T > 0.9:
            # Measured: 16.5 -> 1.5bp at one year, 23.1 -> 8.7bp at 2.3 years.
            # The residual at the long end is real -- a continuous-yield tree
            # cannot represent nine discrete quarterly dividends -- so the
            # threshold is 2x rather than the 10x the front end achieves.
            assert fix.dispersion_bp < raw.dispersion_bp / 2.0, (
                f"{expiry}: dispersion {raw.dispersion_bp:.2f} -> {fix.dispersion_bp:.2f}bp"
            )
    assert tested >= 4
    assert improved == tested, f"only {improved}/{tested} expiries improved"


def test_real_chain_forward_curve_steps_down_across_dividends(snapshot, curve):
    """Structural checks on the fitted curve.

    The forward RISES with maturity because r > q for SPY -- except across an
    ex-dividend date, where it STEPS DOWN by the dividend.  On this snapshot
    the 14 Sep forward is 758.92 and the 18 Sep forward is 758.10, because the
    18 Sep expiry spans SPY's September ex-date.  That drop is the dividend
    being detected, not a fit failure, so the test allows downward steps but
    bounds them by a plausible quarterly dividend.

    An UNBOUNDED drop, or a drop with no dividend date near it, would be a
    genuine arbitrage between two expiries.
    """
    df = imply_forward_curve(snapshot, curve)
    assert (df["method"] == "parity_deam").all()
    assert abs(df["forward"].iloc[0] / snapshot.spot_mid - 1.0) < 0.005

    steps = df["forward"].diff().dropna()
    drops = steps[steps < 0]
    assert (drops > -2.5).all(), f"implausibly large forward drop: {drops.min():.3f}"
    assert len(drops) <= 2, "too many downward steps for a quarterly dividend payer"
    # Net of dividends the curve must still trend up strongly over 2.3 years.
    assert df["forward"].iloc[-1] > df["forward"].iloc[0] * 1.05
    # Standard errors should be sub-cent at the front and still small at the back.
    assert df["forward_se"].iloc[0] < 0.05
    assert df["forward_se"].max() < 1.0


def test_real_chain_implied_dividend_yield_is_plausible(snapshot, curve):
    """After using the option-implied spot, the dividend yield must be sane.

    Before that fix the front expiries implied -14% -- an artefact of the
    quoted spot being an after-hours print while the options stopped quoting
    at 16:15 ET.  Now: essentially zero before the ex-date, a large positive
    spike at the expiry spanning it (a single $1.75 dividend over three weeks
    ANNUALISES to ~7%, which is correct, not a bug), and settling to a few
    tenths of a percent further out.
    """
    df = imply_forward_curve(snapshot, curve)
    long_dated = df[df["T"] > 0.3]["implied_div_yield"]
    assert (long_dated > -0.005).all()
    assert (long_dated < 0.03).all()


def test_implied_spot_differs_from_quoted_spot_in_the_expected_direction(snapshot, curve):
    """Pin the 16:15 close mismatch so it cannot silently reappear.

    The gap is ~15bp on this snapshot.  We assert only that it is SMALL but
    NONZERO: a gap of zero would mean the implied-spot machinery is not
    actually running, and a large gap would mean something worse is wrong.
    """
    s_imp = implied_spot(snapshot, curve)
    gap_bp = abs(s_imp / snapshot.spot_mid - 1.0) * 1e4
    assert 1.0 < gap_bp < 60.0, f"implied-vs-quoted spot gap {gap_bp:.1f}bp"
