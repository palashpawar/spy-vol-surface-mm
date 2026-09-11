"""Tests for turning a raw chain into a fittable IV table.

Structure of the argument these tests make, in order:

  1. The ACCOUNTING is complete.  Every quote that enters is either kept or
     counted at exactly one gate.  This is the test that makes the other
     diagnostics trustworthy: a filter that drops rows without counting them
     can hide a thousand quotes without moving any number anyone watches.
  2. The right LEG is chosen.  Out-of-the-money everywhere, which is where the
     vega and the liquidity are.
  3. The derived columns are internally CONSISTENT -- total variance, weights,
     and the de-Americanisation applied identically to bid, mid and ask.
  4. The far-wing cap is measured against a FIXED yardstick.  This is the
     regression test for a filter that used each quote's own vol and therefore
     never bit; see the module docstring.
  5. Call and put IVs agree on the real chain, which is the sharpest available
     check that the forward underneath all of this is right.
"""

from __future__ import annotations

import numpy as np
import pytest

from vsmm.surface.prep import (
    PrepConfig,
    call_put_iv_consistency,
    prepare_iv_table,
)

# ---------------------------------------------------------------------------
# 1. Every quote is accounted for
# ---------------------------------------------------------------------------


def test_every_raw_quote_is_either_kept_or_counted_at_exactly_one_gate(iv_diagnostics):
    d = iv_diagnostics
    accounted = (
        d.n_dropped_expiry_window
        + d.n_dropped_one_sided
        + d.n_dropped_itm_twin
        + d.n_dropped_wide_spread
        + d.n_dropped_iv_failed
        + d.n_dropped_low_vega
        + d.n_dropped_far_wing
        + d.n_kept
    )
    assert accounted == d.n_raw, f"{d.n_raw - accounted} quotes vanished without being counted"


def test_the_in_the_money_twin_is_about_half_the_chain(iv_diagnostics):
    """Sanity on the largest single category.  Every strike has a call and a
    put, so removing the in-the-money leg should cost close to half of what
    survives the two-sided gate -- not a handful, and not everything."""
    d = iv_diagnostics
    after_one_sided = d.n_raw - d.n_dropped_expiry_window - d.n_dropped_one_sided
    assert 0.45 < d.n_dropped_itm_twin / after_one_sided < 0.55


def test_retention_is_plausible(iv_diagnostics):
    """A third of a chain surviving is normal; 5% or 95% means a gate broke."""
    assert 0.20 < iv_diagnostics.retention < 0.60


# ---------------------------------------------------------------------------
# 2. The out-of-the-money leg
# ---------------------------------------------------------------------------


def test_only_the_out_of_the_money_leg_is_kept(iv_table):
    """Below the forward, puts.  Above it, calls.  No exceptions."""
    below = iv_table[iv_table.strike < iv_table.forward]
    above = iv_table[iv_table.strike > iv_table.forward]
    assert not below.is_call.any(), f"{int(below.is_call.sum())} calls kept below the forward"
    assert above.is_call.all(), f"{int((~above.is_call).sum())} puts kept above the forward"


def test_each_strike_appears_at_most_once_per_expiry(iv_table):
    """The point of taking one leg is one IV per strike."""
    dupes = iv_table.duplicated(subset=["expiry", "strike"]).sum()
    assert dupes == 0, f"{dupes} duplicated (expiry, strike) rows"


def test_no_one_sided_markets_survive(iv_table):
    assert (iv_table.bid > 0).all()
    assert (iv_table.ask > iv_table.bid).all()


# ---------------------------------------------------------------------------
# 3. Internal consistency of the derived columns
# ---------------------------------------------------------------------------


def test_total_variance_matches_iv_and_time(iv_table):
    assert np.allclose(iv_table.total_var, iv_table.iv**2 * iv_table["T"])


def test_weight_is_the_inverse_square_of_the_iv_spread(iv_table):
    """The weighting rule stated in the module docstring, pinned."""
    expected = 1.0 / np.maximum(iv_table.iv_spread, 1e-3) ** 2
    assert np.allclose(iv_table.weight, expected)


def test_bid_ask_vols_bracket_the_mid_vol(iv_table):
    """Price is monotone in vol, so inverting a higher price must give a
    higher vol.  If this fails the solver is not converging, or the
    de-Americanisation is being applied unevenly across the three prices."""
    ok = np.isfinite(iv_table.iv_bid) & np.isfinite(iv_table.iv_ask)
    sub = iv_table[ok]
    assert (sub.iv_bid <= sub.iv + 1e-9).all()
    assert (sub.iv <= sub.iv_ask + 1e-9).all()


def test_de_americanisation_is_a_single_premium_per_contract(iv_table):
    """mid_euro must be exactly mid minus the reported early-exercise premium.

    The module applies ONE premium to bid, mid and ask deliberately: early
    exercise is a property of the contract, not of which side of the market
    you look at.  Computing it separately per price would inject spurious
    width into iv_spread, which is the fitting weight -- so a break here
    would quietly corrupt every fit downstream.
    """
    assert np.allclose(iv_table.mid_euro, iv_table["mid"] - iv_table.early_premium)


def test_early_premium_is_non_negative_and_larger_for_puts(iv_table):
    """An American option is never worth less than its European twin, and on a
    positive-rate, low-dividend name the put carries far more of the premium."""
    assert (iv_table.early_premium >= -1e-9).all()
    puts = iv_table[~iv_table.is_call].early_premium.mean()
    calls = iv_table[iv_table.is_call].early_premium.mean()
    assert puts > calls


def test_disabling_de_americanisation_zeroes_the_premium(snapshot, curve):
    table, _ = prepare_iv_table(snapshot, curve, PrepConfig(de_americanise=False))
    assert (table.early_premium == 0).all()
    assert np.allclose(table.mid_euro, table["mid"])


def test_vega_floor_is_respected(iv_table):
    assert (iv_table.vega >= PrepConfig().min_vega).all()


# ---------------------------------------------------------------------------
# 4. The far-wing cap, measured against a fixed yardstick
# ---------------------------------------------------------------------------


def _atm_iv_per_expiry(table):
    """Each expiry's IV at the strike closest to the forward."""
    nearest = table.assign(_d=table.log_moneyness.abs()).sort_values("_d")
    return nearest.groupby("expiry").iv.first()


def test_far_wing_cap_binds_against_the_at_the_money_vol(iv_table):
    """The regression test for the filter that never bit.

    Measuring each strike's distance with its OWN implied vol makes the
    yardstick stretch exactly where you are trying to measure -- wing vol is
    what is inflated out there.  On the live chain that version reported a
    maximum of 3.35 sigma while the same strikes sat 18 ATM-sigmas out, and
    22% of the table was quotes with $5 of vega that had not traded all day.
    """
    cap = PrepConfig().max_std_moneyness
    atm = _atm_iv_per_expiry(iv_table)
    std = iv_table.log_moneyness / (iv_table.expiry.map(atm) * np.sqrt(iv_table["T"]))
    assert std.abs().max() <= cap + 0.1, (
        f"kept a strike {std.abs().max():.1f} ATM-sigmas out against a cap of {cap}"
    )


def test_stored_std_moneyness_is_the_atm_referenced_one(iv_table):
    """The column must be the quantity the filter used, not a different one.

    Downstream code reads `std_moneyness` to decide what is 'near the money';
    if the column and the filter disagreed, a caller could reasonably select
    on it and get a set the filter never vetted.
    """
    atm = _atm_iv_per_expiry(iv_table)
    expected = iv_table.log_moneyness / (iv_table.expiry.map(atm) * np.sqrt(iv_table["T"]))
    # Loose: the filter interpolates ATM vol at k=0, this takes the nearest
    # quote, so they differ slightly on coarse front-month grids.
    assert np.corrcoef(iv_table.std_moneyness, expected)[0, 1] > 0.999


def test_tightening_the_cap_keeps_strictly_fewer_quotes(snapshot, curve):
    """The knob has to do something, monotonically."""
    wide, _ = prepare_iv_table(snapshot, curve, PrepConfig(max_std_moneyness=4.0))
    tight, _ = prepare_iv_table(snapshot, curve, PrepConfig(max_std_moneyness=2.0))
    assert len(tight) < len(wide)
    atm = _atm_iv_per_expiry(tight)
    std = tight.log_moneyness / (tight.expiry.map(atm) * np.sqrt(tight["T"]))
    assert std.abs().max() <= 2.1


def test_surviving_quotes_are_ones_that_actually_trade(iv_table):
    """The economic point of the filter, rather than its arithmetic.

    The wings the cap removes are contracts with a few dollars of vega that
    mostly did not trade.  What is left should be meaningfully better on both
    counts -- otherwise the filter is only cosmetic.
    """
    assert iv_table.vega.median() > 20
    assert (iv_table.volume == 0).mean() < 0.45


# ---------------------------------------------------------------------------
# 5. Call and put must agree -- the check on the forward
# ---------------------------------------------------------------------------


def _comparable(cons, vega_min=25.0, k_max=0.08):
    """Strikes where BOTH legs genuinely price volatility.

    The vega floor has to be this high.  Filtering on vega > 1 lets through
    strikes 90% out of the money whose in-the-money leg is almost pure
    intrinsic -- its "implied vol" is whatever number reprices it, and on the
    fixture those rows carry gaps of 6 vol points that say nothing about the
    forward.  Vega is computed AT the inflated wing vol, which is what makes a
    low floor so much weaker than it looks.
    """
    d = cons.dropna(subset=["iv_diff"])
    return d[(d.vega_call > vega_min) & (d.vega_put > vega_min)
             & (d.log_moneyness.abs() < k_max)]


def test_call_and_put_ivs_agree_near_the_money(snapshot, curve):
    """The sharpest available check on the forward.

    Put-call parity says that with the correct forward both legs of a strike
    imply the same vol.  Get the forward wrong and calls and puts move in
    OPPOSITE directions, so the median gap over a band straddling the forward
    shifts away from zero.  Measured on the fixture: -0.0013 vol points.
    """
    d = _comparable(call_put_iv_consistency(snapshot, curve))
    assert len(d) > 100, "too few comparable strikes to conclude anything"
    assert abs(d.iv_diff.median()) < 0.0005, (
        f"median call-put IV gap {d.iv_diff.median()*100:+.4f} vol points"
    )


def test_the_leg_the_surface_actually_uses_is_clean(snapshot, curve):
    """Below the forward, the PUT is out of the money -- and that is the leg
    prepare_iv_table keeps there.  It must be unbiased, because it is what the
    surface is built from.
    """
    d = _comparable(call_put_iv_consistency(snapshot, curve))
    below = d[d.log_moneyness < 0]
    assert abs(below.iv_diff.median()) < 0.002, (
        f"OTM-put side biased by {below.iv_diff.median()*100:+.3f} vol points"
    )


def test_residual_gap_is_one_sided_and_therefore_not_a_forward_error(snapshot, curve):
    """Pins the DIAGNOSIS, not just the symptom, and documents a known limit.

    There is a residual gap above the forward -- around -0.5 vol points on the
    fixture -- and it would be easy to misread as a broken forward.  It is
    not, and the sign structure is what distinguishes the two:

      * a wrong forward is ANTISYMMETRIC: the gap tilts one way below the
        forward and the other way above it;
      * a residual in the early-exercise correction is ONE-SIDED.

    Here the below-forward side is clean (~+0.03) while the above-forward side
    is negative.  Above the forward the put is IN the money, which is exactly
    where the de-Americanisation works hardest, and iv_put coming out too high
    means its early-exercise premium is slightly under-subtracted.

    This does not reach the surface: prepare_iv_table keeps only the
    out-of-the-money leg, so the in-the-money put above the forward is
    discarded before anything is fitted.  The gap lives in this diagnostic
    alone.  Asserting the asymmetry keeps that reasoning honest -- if the
    below-forward side ever degrades too, the cause is no longer early
    exercise and this test should fail.
    """
    d = _comparable(call_put_iv_consistency(snapshot, curve))
    below = d[d.log_moneyness < 0].iv_diff.median()
    above = d[d.log_moneyness > 0].iv_diff.median()

    assert above < below, "the gap should be concentrated on the in-the-money-put side"
    # Measured ratio on the fixture is 0.13.  The threshold is set at 0.4 --
    # loose enough not to be knife-edge on a different snapshot, tight enough
    # that a genuinely antisymmetric pattern (ratio near 1, opposite signs)
    # fails it.
    assert abs(below) < 0.4 * abs(above), (
        f"gap is no longer one-sided (below {below*100:+.3f}, above {above*100:+.3f} vol "
        f"points) -- that pattern is a forward error, not early exercise"
    )


# ---------------------------------------------------------------------------
# Shape and hygiene
# ---------------------------------------------------------------------------


def test_table_is_sorted_and_finite(iv_table):
    assert iv_table["T"].is_monotonic_increasing
    for col in ("iv", "total_var", "vega", "weight", "log_moneyness", "forward"):
        assert np.isfinite(iv_table[col]).all(), f"non-finite values in {col}"


def test_ivs_are_inside_the_configured_bounds(iv_table):
    cfg = PrepConfig()
    assert (iv_table.iv > cfg.min_iv).all()
    assert (iv_table.iv < cfg.max_iv).all()


def test_expiry_window_is_respected(iv_table):
    cfg = PrepConfig()
    assert iv_table["T"].min() >= cfg.min_T
    assert iv_table["T"].max() <= cfg.max_T


def test_empty_chain_returns_an_empty_table_not_an_exception(snapshot, curve):
    """A window that admits nothing must degrade cleanly -- this runs in a
    pipeline, and a crash on a quiet day is worse than an empty frame."""
    table, diag = prepare_iv_table(snapshot, curve, PrepConfig(min_T=10.0, max_T=20.0))
    assert table.empty
    assert diag.n_kept == 0
    assert diag.n_dropped_expiry_window == diag.n_raw
