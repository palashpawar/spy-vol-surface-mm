"""Tests for local volatility and the autocallable note.

The simulation and the PDE share a payoff written by the same person, so
their agreement cannot catch a misread term.  So every check here
but the par test compares against something neither method produced: a closed
form, the option prices the local vol was built from, or the source table.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import multivariate_normal, norm

from vsmm.pricing import (
    Autocallable,
    black_price,
    fair_coupon,
    implied_vol,
    mc_autocallable,
    pde_autocallable,
    reprice_vanillas,
)
from vsmm.surface.local_vol import local_variance, log_curves
from vsmm.surface.svi import fit_svi_surface

VOL = 0.2


def flat(k, t):
    return np.full(np.shape(k), VOL**2)


def fwd(t):
    return 0.03 * t


def df(t):
    return -0.045 * t


@pytest.fixture(scope="module")
def market(iv_table):
    fits = fit_svi_surface(iv_table)
    return fits, local_variance(fits), *log_curves(iv_table)


def _two_date_value(note):
    """Exact value under flat vol, from the joint normal law of the two dates."""
    t = np.array(note.times)
    sd, rho = VOL * np.sqrt(t), np.sqrt(t[0] / t[1])

    def h(level, i, shift=0.0):  # P(S_i < level) = N(h); shift=sd[i] prices S itself
        return (np.log(level) - fwd(t[i])) / sd[i] + sd[i] / 2 - shift

    def both(a, b):
        return multivariate_normal([0, 0], [[1, rho], [rho, 1]]).cdf([a, b])

    ac, cb, pb, c = note.autocall, note.coupon_barrier, note.principal_barrier, note.coupon
    first = c * norm.sf(h(cb, 0)) + norm.sf(h(ac, 0))
    alive = norm.cdf(h(ac, 0))
    last = (c * (alive - both(h(ac, 0), h(cb, 1)))
            + (alive - both(h(ac, 0), h(pb, 1)))
            + np.exp(fwd(t[1])) * both(h(ac, 0, sd[0]), h(pb, 1, sd[1])))
    return np.exp(df(t[0])) * first + np.exp(df(t[1])) * last


@pytest.mark.parametrize("autocall", [1.0, 1.1, np.inf])
def test_both_methods_match_the_exact_two_date_note(autocall):
    """autocall=inf never calls, leaving a strip of digital options."""
    note = Autocallable((0.5, 1.5), 0.04, autocall, coupon_barrier=0.8, principal_barrier=0.7)
    exact = _two_date_value(note)
    assert pde_autocallable(note, flat, fwd, df) == pytest.approx(exact, abs=1e-4)
    # Flat vol makes each step exact, so a few steps are enough.
    mc = mc_autocallable(note, flat, fwd, df, steps_per_year=2, seed=11)
    assert abs(mc.price - exact) < 3 * mc.stderr


def test_pde_is_smooth_after_a_jump_close_to_today():
    """Days before a payoff date the jump at each barrier has not blurred yet,
    and Crank-Nicolson without its implicit first steps is 2 bp off."""
    note = Autocallable((0.02, 0.04), 0.02)
    exact = _two_date_value(note)
    assert pde_autocallable(note, flat, fwd, df, n_x=3201) == pytest.approx(exact, abs=1e-4)


@pytest.mark.parametrize("times", [(), (0.0, 1.0), (1.0, 0.5), (0.5, 1.0, 1.0), (0.5, float("nan"))])
def test_dates_out_of_order_are_refused(times):
    with pytest.raises(ValueError, match="positive and ascending"):
        Autocallable(times, 0.02)


def test_curves_match_the_table_they_came_from(market, iv_table):
    """The other tests put the same curves on both sides, so an error in them
    would cancel."""
    *_, log_fwd, log_df = market
    assert log_fwd(0.0) == log_df(0.0) == 0.0
    for _, row in iv_table.groupby("expiry").first().iterrows():
        assert row["spot"] * np.exp(log_fwd(row["T"])) == pytest.approx(row["forward"], rel=1e-12)
        assert np.exp(log_df(row["T"])) == pytest.approx(row["discount"], rel=1e-12)


def test_a_note_called_at_once_pays_one_discounted_coupon():
    note = Autocallable((0.25, 0.5, 0.75), 0.02, autocall=1e-9, coupon_barrier=1e-9)
    exact = np.exp(df(0.25)) * 1.02
    assert pde_autocallable(note, flat, fwd, df) == pytest.approx(exact, abs=1e-9)
    assert mc_autocallable(note, flat, fwd, df, n_paths=2_000).price == pytest.approx(exact, abs=1e-12)


def test_local_vol_gives_back_the_option_prices_it_came_from(market):
    fits, var, *_ = market
    m = np.array([0.8, 0.9, 1.0, 1.1, 1.2])
    for p in fits.values():
        if p.T < 0.25:
            continue
        got = [implied_vol(v, 1.0, K, p.T, 1.0, K >= 1) for v, K in zip(reprice_vanillas(var, p.T, m), m)]
        worst = np.abs(np.array(got) - p.iv(np.log(m))).max()
        assert worst < 0.0025, f"{worst*100:.2f} vol points at T={p.T:.2f}"


def test_downside_barrier_is_worth_what_the_smile_says(market):
    """One date and no autocall is a digital plus a put, so the vanilla smile
    prices it with no model.  Local vol has to agree AT THE BARRIER."""
    fits, var, log_fwd, log_df = market
    p = list(fits.values())[-1]
    F, D, h = np.exp(log_fwd(p.T)), np.exp(log_df(p.T)), 1e-4

    def put(K):  # per 1 of forward
        return float(black_price(1.0, K, p.T, float(p.iv(np.log(K))), 1.0, False))

    K = 0.7 / F
    digital = (put(K + h) - put(K - h)) / (2 * h)
    exact = D * (1 - F * put(K) - 0.3 * digital)
    note = Autocallable((p.T,), 0.0)
    assert pde_autocallable(note, var, log_fwd, log_df) == pytest.approx(exact, abs=5e-4)


def test_simulation_prices_the_pde_fair_coupon_at_par(market):
    """The whole note under local vol.  The PDE solves for the coupon; the
    simulation, which never saw it, has to return 1."""
    _, var, log_fwd, log_df = market
    note = Autocallable(tuple(np.arange(1, 9) / 4), 0.0)
    c = fair_coupon(note, var, log_fwd, log_df)
    mc = mc_autocallable(Autocallable(note.times, c), var, log_fwd, log_df, n_paths=200_000, seed=7)
    assert 0.01 < c < 0.05
    assert mc.stderr < 5e-4
    assert abs(mc.price - 1) < 3 * mc.stderr


def test_nothing_is_extrapolated_past_the_last_expiry(market):
    fits, var, log_fwd, log_df = market
    late = max(p.T for p in fits.values()) + 0.1
    for read in (lambda: var(np.zeros(3), late), lambda: log_fwd(late), lambda: log_df(late)):
        with pytest.raises(ValueError, match="outside the"):
            read()
