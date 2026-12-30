"""Local volatility from the fitted surface, for payoffs that depend on the path.

One implied vol per strike prices one option.  A note that can end early and
also has a downside barrier depends on several strikes and dates at once, so
it needs a single process that agrees with ALL the option prices.  Local
volatility is the simplest one: sigma depends on level and time, and Dupire's
formula reads it off the surface.  In log-moneyness k = log(K/F):

    sigma^2(k, t) = (dw/dt) / g(k, t)

with w the total variance and g Durrleman's function (see `svi`).  Where g is
wrong, every local vol is wrong, which is how an error in it was found.

Two choices are assumptions, not data:

  * Between expiries, w is linear in time.  Two listings a few days apart make
    dw/dt a small difference of two noisy fits, so an expiry within `min_gap`
    years of the previous LISTED one is skipped.
  * Beyond the strikes that trade, SVI's straight-line wings allow g < 0 and
    crossing expiries.  k is held flat past `n_sd` at-the-money standard
    deviations and sigma is kept between 1% and 300%.
"""

from __future__ import annotations

import numpy as np

from .svi import density_factor

__all__ = ["local_variance", "log_curves"]

_VAR_MIN, _VAR_MAX = 0.01**2, 3.0**2


def local_variance(fits: dict, min_gap: float = 0.03, n_sd: float = 6.0):
    """Return sigma^2 as a function of (k, t), for an array k and a scalar t."""
    p = list(fits.values())
    p = [q for i, q in enumerate(p) if i == 0 or q.T - p[i - 1].T > min_gap]
    T = np.array([q.T for q in p])

    def var(k, t):
        if not 0 <= t <= T[-1]:
            raise ValueError(f"t={t:.3f} is outside the fitted expiries (0 to {T[-1]:.3f})")
        j = min(int(np.searchsorted(T, t, side="right")), len(p) - 1)
        far = p[j]
        edge = n_sd * np.sqrt(far.atm_var)
        k = np.clip(np.asarray(k, dtype=float), -edge, edge)
        if j == 0:  # before the first expiry, variance accrues evenly from zero
            a, near = t / far.T, lambda name: 0.0
            dw_dt = far.total_var(k) / far.T
        else:
            a, near = (t - T[j - 1]) / (far.T - T[j - 1]), lambda name: getattr(p[j - 1], name)(k)
            dw_dt = (far.total_var(k) - near("total_var")) / (far.T - T[j - 1])
        w, dw, d2w = ((1 - a) * near(m) + a * getattr(far, m)(k)
                      for m in ("total_var", "d_total_var", "d2_total_var"))
        g = density_factor(k, w, dw, d2w)
        # g <= 0 is a negative density: no local vol exists there, so use the cap.
        return np.clip(np.where(g > 1e-4, dw_dt / np.maximum(g, 1e-4), _VAR_MAX), _VAR_MIN, _VAR_MAX)

    return var


def log_curves(table):
    """log(forward/spot) and log(discount) as functions of a scalar time.

    Linear between the listed expiries, from the same forwards and discount
    factors the surface was fitted with.  Past the last one there is no data.
    """
    by = table.groupby("expiry")[["T", "forward", "discount", "spot"]].first()
    t = np.r_[0.0, by["T"]]

    def curve(at_expiries):
        y = np.r_[0.0, at_expiries]

        def at(u):
            if not 0 <= u <= t[-1]:
                raise ValueError(f"t={u:.3f} is outside the listed expiries (0 to {t[-1]:.3f})")
            return np.interp(u, t, y)

        return at

    return curve(np.log(by["forward"] / by["spot"])), curve(np.log(by["discount"]))
