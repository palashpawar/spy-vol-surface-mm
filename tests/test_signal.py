"""Tests for the relative-value signal.

Structure of the argument these tests make, in order:

  1. The arithmetic and the SIGN convention are right.  Rich means the market
     is above the surface, and the number is in vol.
  2. The detrending does the job it is there for -- BOTH halves of it.  A
     smooth model bias must be removed, and a single out-of-line contract must
     survive.  A detrender that fails the first flags the model as edge; one
     that fails the second erases the only edge there was.
  3. Costs are charged before anything is called an opportunity.
  4. The runs statistic distinguishes independent residuals from correlated
     ones, which is the whole basis of the model-versus-mispricing claim.
  5. On the real chain, the honest conclusion holds: the residual is dominated
     by the model and almost nothing survives the spread.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from vsmm.signal.relative_value import (
    SignalConfig,
    compute_signal,
    diagnose_signal,
    signal_stability,
)
from vsmm.surface.svi import SVIParams, fit_svi_surface

TRUTH = SVIParams(a=0.012, b=0.085, rho=-0.62, m=0.018, s=0.085, T=0.5)


def _synthetic(iv_offsets=None, n=41, iv_spread=0.004, oi=500.0, vega=50.0):
    """A one-expiry table sitting exactly on TRUTH, plus optional offsets.

    Building the table to match the surface EXACTLY means any residual the
    signal reports is one we put there, so the tests measure the module rather
    than the fit quality.
    """
    k = np.linspace(-0.30, 0.20, n)
    iv = TRUTH.iv(k)
    if iv_offsets is not None:
        iv = iv + iv_offsets
    return pd.DataFrame({
        "expiry": pd.Timestamp("2027-03-19").date(),
        "T": TRUTH.T,
        "strike": 750.0 * np.exp(k),
        "log_moneyness": k,
        "iv": iv,
        "iv_spread": iv_spread,
        "vega": vega,
        "open_interest": oi,
        "volume": 100.0,
    })


def _fits():
    return {pd.Timestamp("2027-03-19").date(): TRUTH}


# ---------------------------------------------------------------------------
# 1. Arithmetic and sign
# ---------------------------------------------------------------------------


def test_a_contract_on_the_surface_has_no_signal():
    sig = compute_signal(_synthetic(), _fits())
    assert np.allclose(sig["residual_vol"], 0.0, atol=1e-12)
    assert np.allclose(sig["idio_vol"], 0.0, atol=1e-12)
    assert not sig["tradeable"].any()


def test_rich_is_positive_and_cheap_is_negative():
    """Sign convention, pinned.  Getting this backwards inverts every trade
    the downstream simulator would put on, and nothing else would complain."""
    off = np.zeros(41)
    off[10] = +0.05      # market 5 vol points ABOVE the surface: rich
    off[30] = -0.05      # below: cheap
    sig = compute_signal(_synthetic(off), _fits()).sort_values("log_moneyness").reset_index(drop=True)
    assert sig.loc[10, "idio_vol"] > 0
    assert sig.loc[30, "idio_vol"] < 0


def test_residual_is_in_vol_not_vol_points():
    """A 5-vol-point offset must read as 0.05, not 5.  Unit slips here are
    silent and make every threshold in SignalConfig wrong by 100x."""
    off = np.zeros(41)
    off[20] = 0.05
    sig = compute_signal(_synthetic(off), _fits()).sort_values("log_moneyness").reset_index(drop=True)
    assert sig.loc[20, "residual_vol"] == pytest.approx(0.05, rel=1e-9)


# ---------------------------------------------------------------------------
# 2. Detrending: both halves
# ---------------------------------------------------------------------------


def test_a_smooth_model_bias_is_not_reported_as_edge():
    """The failure mode this module exists to prevent.

    A bias that every strike in a neighbourhood shares is the parameterisation
    falling short, not a row of mispriced contracts.  Trading it means taking
    a standing position in whatever shape SVI cannot bend to.
    """
    k = np.linspace(-0.30, 0.20, 41)
    bias = 0.01 * np.cos(k * 8)          # smooth, 1 vol point, across all strikes
    sig = compute_signal(_synthetic(bias), _fits())

    assert sig["residual_vol"].abs().max() > 0.008, "the bias should be in the residual"
    assert sig["idio_vol"].abs().max() < 0.003, "but should not survive detrending"
    assert not sig["tradeable"].any()


def test_a_single_out_of_line_contract_does_survive_detrending():
    """The other half.  A detrender that also removes genuine single-contract
    disagreement has erased the signal instead of cleaning it."""
    off = np.zeros(41)
    off[20] = 0.03
    sig = compute_signal(_synthetic(off), _fits()).sort_values("log_moneyness").reset_index(drop=True)

    assert sig.loc[20, "idio_vol"] > 0.02, "a lone outlier must survive"
    others = sig.drop(index=20)["idio_vol"].abs()
    assert others.max() < 0.01, "and must not smear onto its neighbours"


def test_the_median_baseline_resists_a_single_outlier():
    """Why the local baseline is a median and not a mean.

    A rolling MEAN is dragged by the outlier it is supposed to measure
    against, so a large disagreement partly cancels itself and the signal
    shrinks exactly where it matters most.
    """
    off = np.zeros(41)
    off[20] = 0.10       # very large, to make the difference visible
    sig = compute_signal(_synthetic(off), _fits()).sort_values("log_moneyness").reset_index(drop=True)
    recovered = sig.loc[20, "idio_vol"]
    assert recovered > 0.09, f"median baseline gave back only {recovered:.4f} of 0.10"


# ---------------------------------------------------------------------------
# 3. Costs
# ---------------------------------------------------------------------------


def test_edge_smaller_than_the_half_spread_is_not_an_opportunity():
    off = np.zeros(41)
    off[20] = 0.004                                  # 0.4 vol points of "edge"
    sig = compute_signal(_synthetic(off, iv_spread=0.02), _fits())   # 2 points wide
    assert (sig["edge_after_cost"] == 0).all()
    assert not sig["tradeable"].any()


def test_edge_larger_than_the_half_spread_survives_net_of_cost():
    off = np.zeros(41)
    off[20] = 0.05
    sig = compute_signal(_synthetic(off, iv_spread=0.02), _fits())
    survivor = sig.loc[sig["edge_after_cost"].abs() > 0]
    assert len(survivor) == 1
    # 0.05 of edge less half of a 0.02 spread = 0.04
    assert float(survivor["edge_after_cost"].iloc[0]) == pytest.approx(0.04, abs=1e-6)


def test_z_measures_the_residual_against_what_the_quote_pins_down():
    """Same edge, wider quote, smaller z.  A contract quoted three vol points
    wide has not told you its vol to better than three vol points."""
    off = np.zeros(41)
    off[20] = 0.02
    tight = compute_signal(_synthetic(off, iv_spread=0.002), _fits())["z"].abs().max()
    wide = compute_signal(_synthetic(off, iv_spread=0.030), _fits())["z"].abs().max()
    assert tight > wide * 5


def test_illiquid_contracts_are_not_tradeable_however_large_the_edge():
    off = np.zeros(41)
    off[20] = 0.08
    sig = compute_signal(_synthetic(off, oi=0.0), _fits())
    assert sig["edge_after_cost"].abs().max() > 0, "the edge is there"
    assert not sig["tradeable"].any(), "but it cannot be exited, so it is not tradeable"


# ---------------------------------------------------------------------------
# 4. The runs statistic
# ---------------------------------------------------------------------------


def test_independent_residuals_give_a_run_length_near_two():
    rng = np.random.default_rng(2)
    sig = compute_signal(_synthetic(rng.normal(0, 0.01, 41)), _fits())
    d = diagnose_signal(sig)
    assert 1.5 < d.run_length_observed < 3.0, d.run_length_observed


def test_correlated_residuals_give_a_much_longer_run_length():
    """The statistic has to separate the two cases, or the claim that the
    real chain's residuals are model error rests on nothing."""
    k = np.linspace(-0.30, 0.20, 41)
    sig = compute_signal(_synthetic(0.01 * np.cos(k * 6)), _fits())
    d = diagnose_signal(sig)
    assert d.run_length_observed > 6.0, d.run_length_observed


# ---------------------------------------------------------------------------
# 5. The real chain
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def real_signal(iv_table):
    return compute_signal(iv_table, fit_svi_surface(iv_table))


def test_the_residual_on_the_real_chain_is_mostly_the_model(real_signal):
    """The central finding of this stage.

    If most of the residual variance is shared with neighbouring strikes, then
    most of what a naive rich/cheap screen would flag is SVI's shape error.
    Measured on the full chain: 96%.
    """
    share = real_signal["local_bias"].var() / real_signal["residual_vol"].var()
    assert share > 0.5, f"local component is only {share:.1%} of residual variance"


def test_real_residuals_run_far_longer_than_chance(real_signal):
    d = diagnose_signal(real_signal)
    assert d.run_length_observed > 3 * d.run_length_if_independent


def test_almost_no_apparent_edge_survives_the_spread(real_signal):
    """Pinned as a RANGE, not a point.  The claim is that survival is a few
    percent, not that it is exactly 2.8% -- that number belongs to one
    snapshot and will move with the next one."""
    d = diagnose_signal(real_signal)
    assert d.n_with_raw_edge > 100, "nothing to attrit means the test proves nothing"
    assert d.survival_rate < 0.25, f"{d.survival_rate:.1%} survived, expected a few percent"


def test_tradeable_set_is_small_and_liquid(real_signal):
    d = diagnose_signal(real_signal)
    assert d.n_tradeable < 0.01 * d.n_contracts
    tradeable = real_signal[real_signal["tradeable"]]
    if len(tradeable):
        assert (tradeable["open_interest"] >= SignalConfig().min_open_interest).all()
        assert (tradeable["vega"] >= SignalConfig().min_vega).all()


def test_the_signal_survives_a_different_weighting_of_the_fit(iv_table):
    """Robustness.  A rich/cheap call that flips when the surface is fitted
    with equal weights instead of inverse-variance weights was measuring an
    upstream choice, not the contract.
    """
    fits_a = fit_svi_surface(iv_table)
    uniform = iv_table.copy()
    uniform["weight"] = 1.0
    fits_b = fit_svi_surface(uniform)

    m = signal_stability(iv_table, fits_a, fits_b)
    assert m["z_a"].corr(m["z_b"]) > 0.8, "the score is not stable across fits"
    strong = m[(m["z_a"].abs() > 2) | (m["z_b"].abs() > 2)]
    if len(strong) >= 5:
        assert strong["same_sign"].mean() > 0.8, "strong calls flip sign under a refit"


def test_signal_is_identical_when_both_fits_are_the_same(iv_table):
    """Guard on the comparison machinery itself."""
    fits = fit_svi_surface(iv_table)
    m = signal_stability(iv_table, fits, fits)
    assert m["same_sign"].all()
    assert np.allclose(m["z_a"], m["z_b"])
