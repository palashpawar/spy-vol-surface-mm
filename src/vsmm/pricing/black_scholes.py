"""Black-Scholes / Black-76 pricing and Greeks, written from scratch.

Two parameterisations live here and it is worth being clear about why.

`black_price` / `black_greeks` take the FORWARD F and a discount factor D.
This is the Black-76 form and it is what the rest of the library uses
internally, because for an ETF like SPY the two inputs a spot-based formula
needs -- the financing rate r and the dividend yield q -- are both
unobservable, while the forward is recoverable from put-call parity across
strikes (see vsmm.surface.forward).  Guessing r and q introduces an error
that shows up as a fake skew; imply the forward and it goes away.

`bs_price` / `bs_greeks` take spot S with a continuous yield q.  They are
here because that is the textbook form, they are what gets written on a
whiteboard in an interview, and they are handy for unit tests where the
inputs are known exactly.  The two agree when F = S*exp((r - q)T).

Everything is vectorised over numpy arrays.  Scalars work and come back as
numpy scalars.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
from scipy.special import ndtr  # standard normal CDF; ~5x faster than scipy.stats.norm.cdf

__all__ = [
    "Greeks",
    "norm_cdf",
    "norm_pdf",
    "black_price",
    "black_vega",
    "black_greeks",
    "bs_price",
    "bs_greeks",
    "forward_from_spot",
]

# Below this total volatility (sigma * sqrt(T)) the option is treated as
# expired/deterministic and we return the intrinsic value.  1e-10 in total vol
# terms is far tighter than any real quote and keeps us away from 0/0.
_MIN_TOTAL_VOL = 1e-10


def norm_cdf(x):
    """Standard normal CDF."""
    return ndtr(x)


def norm_pdf(x):
    """Standard normal PDF, written out rather than imported for speed."""
    x = np.asarray(x, dtype=float)
    return np.exp(-0.5 * x * x) / np.sqrt(2.0 * np.pi)


@dataclass(frozen=True)
class Greeks:
    """Price and risk sensitivities of a single option (or an array of them).

    Units are deliberately explicit because mixing them up is the most common
    source of a wrong hedge:

    price  : premium in dollars, per 1 unit of underlying
    delta  : d(price)/d(spot)                 -- shares per option
    gamma  : d2(price)/d(spot)2               -- shares per option per $1 of spot
    vega   : d(price)/d(sigma), per 1.00 vol  -- divide by 100 for "per vol point"
    theta  : d(price)/d(t), per YEAR          -- divide by 365 for "per calendar day"
    rho    : d(price)/d(r), per 1.00 rate
    vanna  : d2(price)/d(spot)d(sigma)        -- how delta moves when vol moves
    volga  : d2(price)/d(sigma)2              -- convexity in vol
    """

    price: np.ndarray
    delta: np.ndarray
    gamma: np.ndarray
    vega: np.ndarray
    theta: np.ndarray
    rho: np.ndarray
    vanna: np.ndarray
    volga: np.ndarray

    @property
    def vega_per_point(self):
        """Vega for a 1 vol-point (0.01) move -- the number a trader quotes."""
        return self.vega / 100.0

    @property
    def theta_per_day(self):
        """Theta per calendar day -- the number a trader quotes."""
        return self.theta / 365.0

    def as_dict(self) -> dict:
        return asdict(self)


def forward_from_spot(spot, r, q, T):
    """F = S * exp((r - q) * T).  The bridge between the two parameterisations."""
    return np.asarray(spot, dtype=float) * np.exp((np.asarray(r, dtype=float) - np.asarray(q, dtype=float)) * np.asarray(T, dtype=float))


def _d1_d2(F, K, total_vol):
    """d1, d2 in forward terms.

    d1 = ln(F/K)/v + v/2,  d2 = d1 - v,  where v = sigma*sqrt(T) is TOTAL vol.

    Working in total vol rather than (sigma, T) separately matters: the price
    only ever depends on that product, so carrying it as one variable removes a
    class of bugs (e.g. a T in days rather than years shows up immediately) and
    is better conditioned when T is tiny.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        moneyness = np.log(F / K)
        d1 = moneyness / total_vol + 0.5 * total_vol
        d2 = d1 - total_vol
    return d1, d2


def black_price(F, K, T, sigma, df=1.0, is_call=True):
    """Black-76 price of a European option on a forward.

    C = df * [F*Phi(d1) - K*Phi(d2)]
    P = df * [K*Phi(-d2) - F*Phi(-d1)]

    Parameters
    ----------
    F : forward price of the underlying to expiry T
    K : strike
    T : time to expiry in YEARS
    sigma : annualised volatility, as a decimal (0.20 == 20 vol)
    df : discount factor to expiry, i.e. exp(-r*T).  Defaults to 1 so that the
        function returns an undiscounted (forward) premium, which is the form
        the implied-vol solver works in.
    is_call : bool or bool array

    Degenerate cases (T <= 0, sigma <= 0) return the discounted intrinsic
    value rather than nan, so that expiring/zero-vol options do not poison a
    vectorised chain calculation.
    """
    F, K, T, sigma, df = np.broadcast_arrays(
        *(np.asarray(x, dtype=float) for x in (F, K, T, sigma, df))
    )
    is_call = np.asarray(is_call, dtype=bool)

    total_vol = sigma * np.sqrt(np.maximum(T, 0.0))
    alive = total_vol > _MIN_TOTAL_VOL

    d1, d2 = _d1_d2(F, K, np.where(alive, total_vol, 1.0))

    call = df * (F * norm_cdf(d1) - K * norm_cdf(d2))
    put = df * (K * norm_cdf(-d2) - F * norm_cdf(-d1))
    live = np.where(is_call, call, put)

    intrinsic = df * np.where(is_call, np.maximum(F - K, 0.0), np.maximum(K - F, 0.0))

    return np.where(alive, live, intrinsic)


def black_vega(F, K, T, sigma, df=1.0):
    """d(price)/d(sigma) in forward terms.  Identical for calls and puts.

    vega = df * F * phi(d1) * sqrt(T)

    Kept separate from black_greeks because the implied-vol solver calls it on
    every Newton step and does not want the other seven numbers.
    """
    F, K, T, sigma, df = np.broadcast_arrays(
        *(np.asarray(x, dtype=float) for x in (F, K, T, sigma, df))
    )
    sqrt_T = np.sqrt(np.maximum(T, 0.0))
    total_vol = sigma * sqrt_T
    alive = total_vol > _MIN_TOTAL_VOL
    d1, _ = _d1_d2(F, K, np.where(alive, total_vol, 1.0))
    return np.where(alive, df * F * norm_pdf(d1) * sqrt_T, 0.0)


def black_greeks(F, K, T, sigma, df=1.0, is_call=True, spot=None) -> Greeks:
    """Price and Greeks in forward terms.

    The subtlety here is delta.  In forward terms the natural sensitivity is
    d(price)/dF, but a market maker hedges with SPOT shares, so what they need
    is d(price)/dS = d(price)/dF * dF/dS.  Under deterministic carry
    F = S*exp((r-q)T) so dF/dS = F/S, giving

        spot_delta = forward_delta * F / S

    Pass `spot` to get spot-based delta/gamma/vanna.  Omit it and you get
    forward-based ones (equivalent to assuming S == F, i.e. zero carry).
    Getting this wrong is a real-money error: on a 1-year SPY option with 4%
    carry it misstates the hedge by ~4%.

    THETA CONVENTION: the theta returned here is d(price)/dt at FIXED FORWARD.
    That is the right number when you mark a surface in forward space, because
    your risk system holds F as the state variable.  It is NOT the same as
    theta at fixed spot, because the forward drifts toward spot as T shrinks.
    `bs_greeks` returns the fixed-spot version.  The gap is roughly
    (r - q) * S * delta, which on a 1-year 4%-carry SPY call is order $2 per
    day per contract -- big enough to matter in a P&L attribution.
    """
    F, K, T, sigma, df = np.broadcast_arrays(
        *(np.asarray(x, dtype=float) for x in (F, K, T, sigma, df))
    )
    is_call = np.asarray(is_call, dtype=bool)
    S = F if spot is None else np.broadcast_to(np.asarray(spot, dtype=float), F.shape)

    sqrt_T = np.sqrt(np.maximum(T, 0.0))
    total_vol = sigma * sqrt_T
    alive = total_vol > _MIN_TOTAL_VOL
    safe_tv = np.where(alive, total_vol, 1.0)

    d1, d2 = _d1_d2(F, K, safe_tv)
    pdf_d1 = norm_pdf(d1)
    cdf_d1 = norm_cdf(d1)
    cdf_d2 = norm_cdf(d2)

    price = black_price(F, K, T, sigma, df, is_call)

    # Forward delta, then converted to spot delta via dF/dS = F/S.
    fwd_delta = df * np.where(is_call, cdf_d1, cdf_d1 - 1.0)
    dF_dS = np.divide(F, S, out=np.ones_like(F), where=S > 0)
    delta = fwd_delta * dF_dS

    # gamma = d(delta)/dS.  Chain rule twice through F(S) -> the same F/S factor
    # appears squared.
    with np.errstate(divide="ignore", invalid="ignore"):
        gamma_fwd = df * pdf_d1 / (F * safe_tv)
    gamma = gamma_fwd * dF_dS**2

    vega = df * F * pdf_d1 * sqrt_T

    # Theta AT FIXED FORWARD.  Read the note in the docstring: this is
    # d(price)/dt holding F constant, which is not the same number as theta at
    # fixed SPOT (bs_greeks returns that one).  Derivation: differentiating
    # df(T)*[F*Phi(d1) - K*Phi(d2)] and using the identity F*phi(d1) = K*phi(d2)
    # collapses the two density terms into one, leaving
    #     theta = r*price - df*F*phi(d1)*sigma/(2*sqrt(T))
    # i.e. lose the remaining optionality, gain one day of unwound discounting.
    with np.errstate(divide="ignore", invalid="ignore"):
        decay = -df * F * pdf_d1 * sigma / (2.0 * sqrt_T)
        r_implied = np.where(T > 0, -np.log(np.clip(df, 1e-300, None)) / np.maximum(T, 1e-300), 0.0)
    theta = decay + r_implied * price
    theta = np.where(alive, theta, 0.0)

    rho = -np.asarray(T, dtype=float) * price  # d/dr of df*(...) with df=exp(-rT)

    # Second-order cross Greeks.  vanna tells you how your delta hedge goes
    # stale when vol moves; volga is why a vol position is not linear in vol.
    with np.errstate(divide="ignore", invalid="ignore"):
        vanna_fwd = -df * pdf_d1 * d2 / np.where(sigma > 0, sigma, 1.0)
        volga = vega * d1 * d2 / np.where(sigma > 0, sigma, 1.0)
    vanna = vanna_fwd * dF_dS

    zero = np.zeros_like(price)
    return Greeks(
        price=price,
        delta=np.where(alive, delta, _expiry_delta(F, K, is_call, dF_dS, df)),
        gamma=np.where(alive, gamma, zero),
        vega=np.where(alive, vega, zero),
        theta=theta,
        rho=rho,
        vanna=np.where(alive, vanna, zero),
        volga=np.where(alive, volga, zero),
    )


def _expiry_delta(F, K, is_call, dF_dS, df):
    """Delta at (or past) expiry: 1 if in the money, 0 if out, 0.5 at the strike.

    The 0.5 at-the-strike convention is arbitrary but avoids a discontinuity
    that would otherwise make a hedge blow up exactly at the pin.
    """
    itm_call = np.where(F > K, 1.0, np.where(F < K, 0.0, 0.5))
    itm_put = np.where(F < K, -1.0, np.where(F > K, 0.0, -0.5))
    return df * np.where(is_call, itm_call, itm_put) * dF_dS


# ---------------------------------------------------------------------------
# Spot-parameterised wrappers (the textbook form)
# ---------------------------------------------------------------------------


def bs_price(S, K, T, r, sigma, q=0.0, is_call=True):
    """Textbook Black-Scholes-Merton with continuous dividend yield q.

    C = S*exp(-qT)*Phi(d1) - K*exp(-rT)*Phi(d2)

    Implemented as a thin wrapper over the forward form:  build F from carry,
    build df from r, call Black-76.  Writing it once and reusing it means there
    is exactly one place where d1/d2 can be wrong.
    """
    S, K, T, r, sigma, q = np.broadcast_arrays(
        *(np.asarray(x, dtype=float) for x in (S, K, T, r, sigma, q))
    )
    F = forward_from_spot(S, r, q, T)
    df = np.exp(-r * T)
    return black_price(F, K, T, sigma, df, is_call)


def bs_greeks(S, K, T, r, sigma, q=0.0, is_call=True) -> Greeks:
    """Textbook Black-Scholes-Merton Greeks, spot-parameterised.

    Returns SPOT delta/gamma (i.e. exp(-qT)*Phi(d1) for a call), which is what
    you hedge with, plus theta and rho computed at fixed spot.

    Both theta and rho have to be recomputed rather than passed through from
    the forward form, because r and T each enter the spot formula in two
    places (the drift AND the discounting) and the two contributions partially
    cancel.  Deriving them by chain rule through F(S, r, T) is error-prone, so
    they are written out directly here and pinned by finite differences in
    tests/test_black_scholes.py.
    """
    S, K, T, r, sigma, q = np.broadcast_arrays(
        *(np.asarray(x, dtype=float) for x in (S, K, T, r, sigma, q))
    )
    F = forward_from_spot(S, r, q, T)
    df = np.exp(-r * T)
    g = black_greeks(F, K, T, sigma, df, is_call, spot=S)

    sqrt_T = np.sqrt(np.maximum(T, 0.0))
    total_vol = sigma * sqrt_T
    alive = total_vol > _MIN_TOTAL_VOL
    d1, d2 = _d1_d2(F, K, np.where(alive, total_vol, 1.0))
    is_call_arr = np.asarray(is_call, dtype=bool)

    dq = np.exp(-q * T)  # dividend discount factor

    # rho in the spot parameterisation is NOT -T*price:
    #   rho_call = +K*T*exp(-rT)*Phi(d2),  rho_put = -K*T*exp(-rT)*Phi(-d2)
    rho = np.where(
        is_call_arr,
        K * T * df * norm_cdf(d2),
        -K * T * df * norm_cdf(-d2),
    )
    rho = np.where(alive, rho, 0.0)

    # Theta at fixed spot.  Three economically distinct pieces:
    #   1. -S*dq*phi(d1)*sigma/(2 sqrt(T))  : loss of optionality (always < 0)
    #   2. +/- q*S*dq*Phi(+/-d1)            : dividends you do/don't collect
    #   3. -/+ r*K*df*Phi(+/-d2)            : financing on the strike you owe
    # Long calls almost always have negative theta, but a deep-ITM European
    # PUT can have POSITIVE theta, because piece 3 flips sign and dominates:
    # you are effectively short a bond and get closer to collecting the strike.
    with np.errstate(divide="ignore", invalid="ignore"):
        optionality = -S * dq * norm_pdf(d1) * sigma / (2.0 * sqrt_T)
    theta = np.where(
        is_call_arr,
        optionality + q * S * dq * norm_cdf(d1) - r * K * df * norm_cdf(d2),
        optionality - q * S * dq * norm_cdf(-d1) + r * K * df * norm_cdf(-d2),
    )
    theta = np.where(alive, theta, 0.0)

    return Greeks(
        price=g.price,
        delta=g.delta,
        gamma=g.gamma,
        vega=g.vega,
        theta=theta,
        rho=rho,
        vanna=g.vanna,
        volga=g.volga,
    )
