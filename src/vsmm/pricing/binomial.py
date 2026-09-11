"""Binomial trees: European and American, CRR and Leisen-Reimer.

Why a tree at all, when we have a closed form?  Because SPY options are
AMERICAN.  Black-Scholes cannot answer "is it worth exercising early?", and a
tree answers it natively: at every node you compare the intrinsic value
against the continuation value and take the larger.

Two lattices are implemented and the difference between them is the
interesting part.

Cox-Ross-Rubinstein (CRR)
    The textbook lattice: u = exp(sigma*sqrt(dt)), d = 1/u.  Converges to
    Black-Scholes at O(1/n), but it OSCILLATES as n grows -- 501 steps can be
    less accurate than 499.  The cause is that the strike generally falls
    between two terminal nodes, and how far between it falls changes
    erratically with n.  Anyone who has plotted CRR error against n has seen
    the sawtooth.

Leisen-Reimer (LR)
    Chooses u and d via the Peizer-Pratt inversion of the normal CDF so that
    the strike sits exactly ON a node.  The oscillation disappears and
    convergence becomes smooth and O(1/n^2).  In practice LR with 51 steps
    beats CRR with 5000.  That ~100x saving is what makes it feasible to
    reprice a full American chain inside a simulation loop.

Both are scalar-in, scalar-out.  Vectorising a tree across contracts is
possible but the memory layout gets ugly and the real answer for a full chain
is to use LR with few steps, or an analytic American approximation.  See
`binomial_chain` for a convenience loop.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .black_scholes import Greeks

__all__ = [
    "binomial_price",
    "binomial_greeks",
    "binomial_chain",
    "early_exercise_premium",
    "TreeResult",
]


@dataclass(frozen=True)
class TreeResult:
    price: float
    delta: float
    gamma: float
    early_exercise_premium: float
    n_steps: int
    method: str


def _peizer_pratt(z, n):
    """Peizer-Pratt inversion: a closed-form approximation to the inverse of
    the binomial CDF, used by Leisen-Reimer to place a node on the strike.

    This returns the up-probability p such that the n-step binomial
    distribution has the same "location" as the normal variable z.  n must be
    ODD for the strike to land on a node rather than between two.
    """
    a = n + 1.0 / 3.0 + 0.1 / (n + 1.0)
    inner = 1.0 - np.exp(-((z / a) ** 2) * (n + 1.0 / 6.0))
    return 0.5 + np.sign(z) * 0.5 * np.sqrt(np.clip(inner, 0.0, 1.0))


def _lattice_params(S, K, T, r, sigma, q, n, method):
    """Return (u, d, p, disc) for the requested lattice.

    `p` is the RISK-NEUTRAL up-probability, not a real-world one.  It is
    pinned by requiring the discounted asset price to be a martingale on the
    tree: p*u + (1-p)*d = exp((r-q)*dt).  That one equation is the entire
    content of risk-neutral pricing, and it is why no expected return
    assumption ever appears.
    """
    dt = T / n
    growth = np.exp((r - q) * dt)
    disc = np.exp(-r * dt)

    if method == "crr":
        u = np.exp(sigma * np.sqrt(dt))
        d = 1.0 / u
        p = (growth - d) / (u - d)
        return u, d, p, disc

    if method == "lr":
        if n % 2 == 0:
            raise ValueError("Leisen-Reimer requires an odd number of steps")
        total_vol = sigma * np.sqrt(T)
        d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / total_vol
        d2 = d1 - total_vol
        p = _peizer_pratt(d2, n)
        p_bar = _peizer_pratt(d1, n)
        # u and d follow from requiring the martingale condition AND that the
        # tree reproduce the two Peizer-Pratt probabilities.
        u = growth * p_bar / p
        d = (growth - p * u) / (1.0 - p)
        return u, d, p, disc

    raise ValueError(f"unknown method {method!r}; use 'crr' or 'lr'")


def binomial_price(
    S, K, T, r, sigma, q=0.0, is_call=True, n_steps=501, american=False, method="lr"
) -> float:
    """Price a single option on a binomial lattice.

    Parameters
    ----------
    n_steps : number of time steps.  Must be odd for method='lr'.  501 LR
        steps is accurate to well under a cent on a typical SPY contract; CRR
        needs tens of thousands for the same.
    american : if True, test for early exercise at every node.
    method : 'lr' (default, Leisen-Reimer) or 'crr'.

    Returns the price as a float.
    """
    return _backward_induction(S, K, T, r, sigma, q, is_call, n_steps, american, method)[0]


def _backward_induction(S, K, T, r, sigma, q, is_call, n, american, method, want_greeks=False):
    """Roll the tree back to today.  Returns (price, delta, gamma).

    The loop is vectorised ACROSS NODES at each time step (numpy slices), so
    the only Python-level loop is over time.  That keeps a 501-step tree at
    roughly a millisecond.
    """
    S = float(S); K = float(K); T = float(T); r = float(r); sigma = float(sigma); q = float(q)
    n = int(n)

    if T <= 0 or sigma <= 0:
        intrinsic = max(S - K, 0.0) if is_call else max(K - S, 0.0)
        return intrinsic, (1.0 if intrinsic > 0 else 0.0), 0.0

    u, d, p, disc = _lattice_params(S, K, T, r, sigma, q, n, method)
    if not (0.0 < p < 1.0):
        # Negative probabilities mean the lattice is mis-specified for these
        # inputs -- almost always too few steps for a very high vol, where
        # exp(sigma*sqrt(dt)) outruns the drift.  Failing loudly beats
        # returning a number that is quietly an arbitrage.
        raise ValueError(
            f"lattice produced risk-neutral p={p:.4f} outside (0,1); "
            f"increase n_steps (got {n}) or check inputs"
        )

    # Terminal asset prices.  j counts up-moves, so S_j = S*u^j*d^(n-j).
    j = np.arange(n + 1)
    S_term = S * u**j * d ** (n - j)
    values = np.maximum(S_term - K, 0.0) if is_call else np.maximum(K - S_term, 0.0)

    # Cache the node values one and two steps from the root, which is where
    # tree Greeks come from.  Free: we pass through those levels anyway.
    v_at_1 = v_at_2 = None
    s_at_1 = s_at_2 = None

    for i in range(n - 1, -1, -1):
        values = disc * (p * values[1:] + (1.0 - p) * values[:-1])
        if american or i <= 2:
            j_i = np.arange(i + 1)
            S_i = S * u**j_i * d ** (i - j_i)
            if american:
                exercise = np.maximum(S_i - K, 0.0) if is_call else np.maximum(K - S_i, 0.0)
                values = np.maximum(values, exercise)
            if i == 2:
                v_at_2, s_at_2 = values.copy(), S_i
            elif i == 1:
                v_at_1, s_at_1 = values.copy(), S_i

    price = float(values[0])

    if not want_greeks:
        return price, np.nan, np.nan

    # Delta from the two step-1 nodes: the tree's own finite difference, taken
    # over the actual lattice spacing rather than an arbitrary bump.
    delta = float((v_at_1[1] - v_at_1[0]) / (s_at_1[1] - s_at_1[0]))

    # Gamma from the three step-2 nodes: two one-sided deltas, differenced.
    # Using the tree's own geometry avoids the classic problem of choosing a
    # bump size for a function that is only piecewise smooth (the exercise
    # boundary makes an American payoff kinked).
    d_up = (v_at_2[2] - v_at_2[1]) / (s_at_2[2] - s_at_2[1])
    d_dn = (v_at_2[1] - v_at_2[0]) / (s_at_2[1] - s_at_2[0])
    gamma = float((d_up - d_dn) / (0.5 * (s_at_2[2] - s_at_2[0])))

    return price, delta, gamma


def binomial_greeks(
    S, K, T, r, sigma, q=0.0, is_call=True, n_steps=501, american=False, method="lr"
) -> Greeks:
    """Greeks from a tree.

    delta and gamma come out of the lattice geometry for free.  vega, theta
    and rho are done by central finite differences on repriced trees, which
    costs 6 extra tree builds -- acceptable because we only ever do this for
    American contracts where no closed form exists.

    IMPORTANT: the finite-difference bumps have to be large enough that the
    tree's own discretisation error does not dominate.  A 1e-6 vol bump on a
    501-step tree is pure noise, because the tree price itself is only
    accurate to ~1e-6.  The bumps below (1 vol point, 1 day, 10bp) are the
    sizes a risk system actually reports anyway.
    """
    price, delta, gamma = _backward_induction(
        S, K, T, r, sigma, q, is_call, n_steps, american, method, want_greeks=True
    )

    def px(**kw):
        args = dict(S=S, K=K, T=T, r=r, sigma=sigma, q=q)
        args.update(kw)
        return binomial_price(
            args["S"], args["K"], args["T"], args["r"], args["sigma"], args["q"],
            is_call, n_steps, american, method,
        )

    h_vol = 0.01
    vega = (px(sigma=sigma + h_vol) - px(sigma=sigma - h_vol)) / (2 * h_vol)

    # One-sided in T: a central difference would need T+dt, and "more time to
    # expiry than the contract has" is fine mathematically but the bump size
    # then interacts with dt = T/n, changing the lattice under you.
    # One day forward in calendar time is one day LESS to expiry.  h_T is in
    # YEARS, so this difference quotient is already dV/dt per year -- matching
    # the Greeks dataclass convention.  Do not rescale by 365 here; that is
    # what `Greeks.theta_per_day` is for.
    h_T = 1.0 / 365.0
    theta = (px(T=max(T - h_T, 1e-8)) - price) / h_T

    h_r = 0.001
    rho = (px(r=r + h_r) - px(r=r - h_r)) / (2 * h_r)

    return Greeks(
        price=np.float64(price),
        delta=np.float64(delta),
        gamma=np.float64(gamma),
        vega=np.float64(vega),
        theta=np.float64(theta),
        rho=np.float64(rho),
        vanna=np.float64(np.nan),  # not worth 4 more trees; use the analytic one
        volga=np.float64(np.nan),
    )


def binomial_chain(S, K, T, r, sigma, q=0.0, is_call=True, n_steps=201, american=True, method="lr"):
    """Price an array of contracts by looping.  Convenience, not performance.

    A Python loop over contracts is fine at 201 LR steps (~0.3ms each, so a
    13k chain is a few seconds), but it is NOT fine inside a market-making
    simulation that reprices on every event.  For that, the simulator marks
    with the analytic European price plus a cached early-exercise adjustment;
    see vsmm.mm.simulator for why that approximation is safe there.
    """
    K = np.atleast_1d(np.asarray(K, dtype=float))
    T = np.atleast_1d(np.asarray(T, dtype=float))
    sigma = np.atleast_1d(np.asarray(sigma, dtype=float))
    is_call = np.atleast_1d(np.asarray(is_call, dtype=bool))
    K, T, sigma, is_call = np.broadcast_arrays(K, T, sigma, is_call)

    out = np.empty(K.shape, dtype=float)
    flat = out.ravel()
    for i, (k, t, s, c) in enumerate(
        zip(K.ravel(), T.ravel(), sigma.ravel(), is_call.ravel())
    ):
        if not (np.isfinite(k) and np.isfinite(t) and np.isfinite(s)) or t <= 0 or s <= 0:
            flat[i] = np.nan
            continue
        flat[i] = binomial_price(S, k, t, r, s, q, bool(c), n_steps, american, method)
    return out


def early_exercise_premium(
    S, K, T, r, sigma, q=0.0, is_call=True, n_steps=501, method="lr"
) -> float:
    """How much the American right to exercise early is worth, in dollars.

    Computed as (American tree) - (European tree), NOT (American tree) -
    (Black-Scholes).  Differencing two trees with identical discretisation
    makes the lattice error cancel to first order, so what survives is the
    genuine early-exercise value rather than a mix of that and numerical
    noise.  On a 1-month SPY option the premium is fractions of a cent for
    calls and a cent or two for in-the-money puts.

    Economics worth being able to recite:
      * An American CALL on a non-dividend-paying asset is never exercised
        early, so the premium is exactly zero.  With dividends (q > 0) it can
        pay to exercise just before an ex-date to capture the dividend.
      * An American PUT always carries positive premium, dividends or not.
        Exercising early converts the position into cash that earns interest,
        and that interest on the strike is worth something whenever r > 0.
    """
    american = binomial_price(S, K, T, r, sigma, q, is_call, n_steps, True, method)
    european = binomial_price(S, K, T, r, sigma, q, is_call, n_steps, False, method)
    return american - european
