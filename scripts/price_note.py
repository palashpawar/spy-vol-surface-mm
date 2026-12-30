"""Price a two-year SPY autocallable note.  Prints every number the README quotes.

Run:  python scripts/price_note.py      (about a minute)

Rebuilds the surface from the committed snapshot and Treasury rates, like
build_figures.py, so a fresh clone gives the same numbers without a network.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
from build_figures import AS_OF, DEFAULT_RAW  # also puts src/ on the path

from vsmm.data.cboe import load_chain_json
from vsmm.data.rates import load_treasury_curve
from vsmm.pricing import (
    Autocallable,
    fair_coupon,
    implied_vol,
    mc_autocallable,
    pde_autocallable,
    reprice_vanillas,
)
from vsmm.surface.local_vol import local_variance, log_curves
from vsmm.surface.prep import prepare_iv_table
from vsmm.surface.svi import fit_svi_surface

NOTE = Autocallable(times=tuple(np.arange(1, 9) / 4), coupon=0.02)


def strikes(table, low, high):
    return table["log_moneyness"].between(np.log(low), np.log(high))


def quote_errors(var, T, quotes):
    """|vol implied by the local vol price - quoted vol|, one per contract."""
    K = np.exp(quotes["log_moneyness"].to_numpy())
    got = [float(implied_vol(v, 1.0, k, T, 1.0, k >= 1)) for v, k in zip(reprice_vanillas(var, T, K), K)]
    return (quotes["iv"] - got).abs()


def main() -> None:
    table, _ = prepare_iv_table(load_chain_json(DEFAULT_RAW), load_treasury_curve(AS_OF))
    fits = fit_svi_surface(table)
    var = local_variance(fits)
    log_fwd, log_df = log_curves(table)

    m = np.array([0.7, 0.8, 0.9, 1.0, 1.1, 1.2])
    late = [p for p in fits.values() if p.T >= 0.25]
    err = [abs(float(implied_vol(v, 1.0, K, p.T, 1.0, K >= 1)) - float(p.iv(np.log(K))))
           for p in late for v, K in zip(reprice_vanillas(var, p.T, m), m)]
    print(f"local vol against the fitted smile, {len(late)} expiries from 3 months, 70-120% of forward: "
          f"worst {max(err)*100:.2f}, median {np.median(err)*100:.3f} vol points")
    for name, quotes in (("from 3 months, 70-120%", table[(table["T"] >= 0.25) & strikes(table, 0.7, 1.2)]),
                         ("under 3 months, 95-105%", table[(table["T"] < 0.25) & strikes(table, 0.95, 1.05)])):
        miss = pd.concat([quote_errors(var, T, q) for T, q in quotes.groupby("T")])
        print(f"  against {len(miss):,} real quotes {name}: worst {miss.max()*100:.2f}, "
              f"median {miss.median()*100:.2f} vol points")

    pde = pde_autocallable(NOTE, var, log_fwd, log_df)
    mc = mc_autocallable(NOTE, var, log_fwd, log_df, seed=7)
    print(f"2% quarterly coupon, per $1,000: PDE {1000*pde:.2f}, simulation {1000*mc.price:.2f} "
          f"+/- {1000*mc.stderr:.2f} ({(mc.price - pde)/mc.stderr:+.1f} standard errors)")

    def annual(v=var, curve=log_df):
        return 400 * fair_coupon(NOTE, v, log_fwd, curve)

    c = annual()
    par = mc_autocallable(replace(NOTE, coupon=c / 400), var, log_fwd, log_df, seed=8)
    print(f"fair coupon {c:.2f}% a year; the simulation prices it at "
          f"{1000*par.price:.2f} +/- {1000*par.stderr:.2f}")

    # What one flat vol would say, read off the surface at two years.
    slices = list(fits.values())
    T = NOTE.times[-1]

    def vol(K):
        k = np.log(K) - log_fwd(T)
        return float(np.sqrt(np.interp(T, [p.T for p in slices], [p.total_var(k) for p in slices]) / T))

    for name, s in (("at the money", vol(1.0)), ("at the 70% barrier", vol(0.7))):
        print(f"  with one flat vol {name} ({s:.1%}): {annual(lambda k, t, s=s: np.full(np.shape(k), s*s)):.2f}%")

    print("sensitivity of the fair coupon:")
    for bp in (-25, 25):
        print(f"  discounting {bp:+d} bp: {annual(curve=lambda t, bp=bp: log_df(t) - bp / 1e4 * t):.2f}%")
    for label, kw in (("keep every expiry", dict(min_gap=0.0)), ("flat past 4 deviations", dict(n_sd=4.0)),
                      ("flat past 8 deviations", dict(n_sd=8.0))):
        print(f"  {label}: {annual(local_variance(fits, **kw)):.2f}%")


if __name__ == "__main__":
    main()
