"""An autocallable note, priced two ways under local volatility.

The payoff, per 1 of face, on each observation date t_i with S measured
against its starting level:

    1. S >= coupon_barrier          pays the coupon (no memory of missed ones)
    2. S >= autocall, not last date pays 1 and the note ends.  Rule 1 still
                                    decides that date's coupon.
    3. last date                    pays 1 if S >= principal_barrier, else S

Barriers are looked at on observation dates only, never in between.

Two methods because neither checks itself.  The simulation reads the payoff
forward along each path; the PDE applies it backward from maturity.  They
share the local vol, the two curves and this reading of the terms, so the tests
also hold both against exact values.

Prices leave out the issuer's own credit risk and all fees, so a "fair" coupon
here is a model value, not what a bank would offer.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy.linalg import solve_banded

from .monte_carlo import MCResult, _mean_stderr

__all__ = ["Autocallable", "mc_autocallable", "pde_autocallable", "fair_coupon", "reprice_vanillas"]

# shortcut: one fixed grid for log(S/F).  Within 1 bp of exact while vol * sqrt(T)
# is under 0.7 (35% vol for 4 years); widen it before pricing anything wilder.
_X_RANGE = (-2.2, 1.3)


@dataclass(frozen=True)
class Autocallable:
    """Terms of the note.  Levels are fractions of the starting index level."""

    times: tuple[float, ...]        # observation dates in years, ascending
    coupon: float                   # per observation date, e.g. 0.02
    autocall: float = 1.0
    coupon_barrier: float = 0.7
    principal_barrier: float = 0.7

    def __post_init__(self):
        dates = (0.0, *self.times)
        if len(dates) == 1 or not all(a < b for a, b in zip(dates, dates[1:])):
            raise ValueError(f"observation dates must be positive and ascending, got {self.times}")


def mc_autocallable(note: Autocallable, local_var, log_fwd, log_df,
                    n_paths=200_000, steps_per_year=252, seed=None) -> MCResult:
    """Simulate x = log(S/F) in small steps and pay the note along each path."""
    rng = np.random.default_rng(seed)
    half = n_paths // 2
    x = np.zeros(2 * half)
    alive = np.ones(2 * half, dtype=bool)
    value = np.zeros(2 * half)
    grid = np.linspace(*_X_RANGE, 1401)

    t = 0.0
    for T in note.times:
        m = max(1, int(np.ceil((T - t) * steps_per_year)))
        dt = (T - t) / m
        for i in range(m):
            v = np.interp(x, grid, local_var(grid, t + dt * (i + 0.5)))
            z = rng.standard_normal(half)
            x += -0.5 * v * dt + np.sqrt(v * dt) * np.concatenate([z, -z])
        t = T
        s, df = np.exp(x + log_fwd(T)), np.exp(log_df(T))
        value += df * note.coupon * (alive & (s >= note.coupon_barrier))
        if T == note.times[-1]:
            value += df * alive * np.where(s >= note.principal_barrier, 1.0, s)
        else:
            called = alive & (s >= note.autocall)
            value += df * called
            alive &= ~called

    price, stderr = _mean_stderr(value, half)
    return MCResult(price, stderr, n_paths=2 * half)


def _diffuse_back(V, x, local_var, T, t0, steps_per_year):
    """Carry values on the grid x from T back to t0: V_t + v/2 (V_xx - V_x) = 0.

    Crank-Nicolson, after four fully implicit steps.  Every observation date
    puts a jump in V, and plain Crank-Nicolson rings for a long time after one.
    """
    h = x[1] - x[0]
    m = max(20, int(np.ceil((T - t0) * steps_per_year)))
    dt = (T - t0) / m
    for j in range(m):
        v = local_var(x, T - dt * (j + 0.5))
        lo, mid, hi = 0.5 * v * (1 / h**2 + 0.5 / h), -v / h**2, 0.5 * v * (1 / h**2 - 0.5 / h)
        theta = 1.0 if j < 4 else 0.5
        # Band storage for solve_banded.  The two edge rows stay the identity.
        A = np.zeros((3, x.size))
        A[1] = 1.0
        A[1, 1:-1] -= theta * dt * mid[1:-1]
        A[2, :-2] = -theta * dt * lo[1:-1]
        A[0, 2:] = -theta * dt * hi[1:-1]
        rhs = V.copy()
        c = [(1 - theta) * dt * b[1:-1].reshape(-1, *[1] * (V.ndim - 1)) for b in (lo, mid, hi)]
        rhs[1:-1] += c[0] * V[:-2] + c[1] * V[1:-1] + c[2] * V[2:]
        V = solve_banded((1, 1), A, rhs)
    return V


def pde_autocallable(note: Autocallable, local_var, log_fwd, log_df,
                     n_x=1601, steps_per_year=252) -> float:
    """Work backward from maturity, applying the terms on each observation date."""
    x = np.linspace(*_X_RANGE, n_x)

    def at_or_above(level, T):
        # The share of each grid cell above the level, not 0 or 1.  Otherwise
        # the price jumps as the barrier passes from one grid point to the next.
        return np.clip((x - np.log(level) + log_fwd(T)) / (x[1] - x[0]) + 0.5, 0.0, 1.0)

    V = np.zeros(n_x)
    dates = (0.0, *note.times)
    for t0, T in zip(dates[-2::-1], dates[:0:-1]):
        df = np.exp(log_df(T))
        if T == note.times[-1]:
            safe = at_or_above(note.principal_barrier, T)
            V = df * (safe + (1 - safe) * np.exp(x + log_fwd(T)))
        else:
            called = at_or_above(note.autocall, T)
            V = called * df + (1 - called) * V
        V = V + df * note.coupon * at_or_above(note.coupon_barrier, T)
        V = _diffuse_back(V, x, local_var, T, t0, steps_per_year)
    return float(np.interp(0.0, x, V))


def fair_coupon(note: Autocallable, local_var, log_fwd, log_df, **kw) -> float:
    """The coupon per observation date that makes the note worth exactly 1.

    The value is linear in the coupon, so two prices give the answer.
    """
    without, one = (pde_autocallable(replace(note, coupon=c), local_var, log_fwd, log_df, **kw)
                    for c in (0.0, 1.0))
    return (1.0 - without) / (one - without)


def reprice_vanillas(local_var, T, moneyness, n_x=1601, steps_per_year=252):
    """Undiscounted out-of-the-money option prices per 1 of forward, by the PDE.

    The check on any local vol: it was built from these prices, so it has to
    give them back.  `moneyness` is K/F; calls at or above 1, puts below.
    """
    x = np.linspace(*_X_RANGE, n_x)
    K = np.asarray(moneyness, dtype=float)
    S = np.exp(x)[:, None]
    V = np.maximum(np.where(K >= 1, S - K, K - S), 0.0)
    V = _diffuse_back(V, x, local_var, T, 0.0, steps_per_year)
    return np.array([np.interp(0.0, x, V[:, i]) for i in range(K.size)])
