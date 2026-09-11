"""Monte Carlo pricing, with variance reduction and pathwise Greeks.

For a vanilla European option Monte Carlo is the WRONG tool -- we have a
closed form.  It is here for three reasons that do matter:

  1. It is the only method that generalises.  Path-dependent payoffs,
     stochastic vol, and multi-asset baskets all price the same way.
  2. Its error is a measurable random variable, so every price ships with a
     standard error.  A tree gives you a number with an unknown bias; MC
     gives you a number with a known confidence interval.
  3. Variance reduction is where the craft is, and it is a standard interview
     topic.  Naive MC error falls as 1/sqrt(N) -- 100x the paths for 10x the
     accuracy.  The techniques below beat that constant factor substantially
     for free, which is the difference between a usable estimator and a toy.

Techniques implemented
----------------------
Exact terminal sampling
    For GBM we know the distribution of S_T in closed form, so there is no
    reason to step through time for a European payoff.  One draw per path,
    zero discretisation bias.  Time-stepping is only needed for
    path-dependent payoffs.

Antithetic variates
    Use both Z and -Z.  Because the payoff is monotone in Z, the two
    estimates are negatively correlated, so their average has lower variance
    than two independent draws.  Free: same number of random numbers.

Control variates
    We know E[S_T] = F exactly.  Regress the payoff on the realised S_T and
    subtract the part explained by a quantity whose mean we already know.
    The optimal coefficient is Cov(payoff, S_T)/Var(S_T), estimated from the
    same sample.  For in- and at-the-money options this cuts the standard
    error by 5-20x, because most of the payoff variation IS S_T variation.

Pathwise derivatives
    Differentiate the payoff along each path instead of bumping and
    re-simulating.  dPayoff/dS = 1{S_T > K} * S_T/S for a call.  One
    simulation gives price AND delta, with far less noise than a finite
    difference, because the same random numbers are reused exactly rather
    than approximately.

Longstaff-Schwartz
    American exercise by least-squares regression of continuation value on
    basis functions of the current state.  The subtlety -- and the thing to
    be able to explain -- is that you must regress using only
    IN-THE-MONEY paths and you must compare against the REGRESSED
    continuation value, never the realised future cashflow, or you leak
    future information into the exercise decision and overprice.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = [
    "MCResult",
    "mc_european",
    "mc_american_lsm",
    "mc_asian",
    "geometric_asian_price",
]


@dataclass(frozen=True)
class MCResult:
    """A Monte Carlo price with its uncertainty.

    Always carry the standard error around with the estimate.  A price of
    4.83 +/- 0.02 and a price of 4.83 +/- 0.4 are completely different
    statements, and reporting only the first number is how people convince
    themselves of edges that are inside their own noise.
    """

    price: float
    stderr: float
    delta: float = np.nan
    delta_stderr: float = np.nan
    gamma: float = np.nan
    n_paths: int = 0
    variance_reduction: float = 1.0  # ratio of naive variance to achieved variance

    @property
    def ci95(self) -> tuple[float, float]:
        return (self.price - 1.96 * self.stderr, self.price + 1.96 * self.stderr)

    def __repr__(self):
        return (
            f"MCResult(price={self.price:.5f} +/- {self.stderr:.5f}, "
            f"delta={self.delta:.5f}, n={self.n_paths:,}, "
            f"var_reduction={self.variance_reduction:.1f}x)"
        )


def _mean_stderr(values, half):
    """Mean and standard error, correctly accounting for antithetic pairing.

    THIS IS NOT A DETAIL.  The textbook formula se = std/sqrt(n) assumes the n
    observations are independent.  Antithetic sampling deliberately violates
    that: path i and path i+half are built from Z and -Z, so they are
    dependent by construction.  Feeding all 2m values into std/sqrt(n)
    produces a standard error that is simply wrong, and it is wrong in a way
    that is invisible in any single run -- the price looks fine, only the
    error bar lies.

    Measured on the at-the-money test case in
    tests/test_lattice_and_mc.py, the naive formula gave 80% coverage for a
    nominal 95% interval.  An error bar that is quietly 1.5x too small is
    worse than no error bar at all, because it is what convinces you that a
    difference of two noisy numbers is real.

    The fix is to treat each antithetic PAIR as one independent observation:
    average within the pair, then take the standard error across pairs.  That
    restores independence and automatically credits the variance reduction
    that antithetic sampling actually delivers.

    `half` is the number of pairs; pass 0 when antithetic sampling is off.
    """
    values = np.asarray(values, dtype=float)
    if half > 0 and values.size == 2 * half:
        pair = 0.5 * (values[:half] + values[half:])
        return float(pair.mean()), float(pair.std(ddof=1) / np.sqrt(half))
    return float(values.mean()), float(values.std(ddof=1) / np.sqrt(values.size))


def _terminal_spot(S, T, r, q, sigma, n_paths, rng, antithetic=True):
    """Draw S_T from its exact lognormal distribution.

    S_T = S * exp((r - q - sigma^2/2) T + sigma sqrt(T) Z)

    The -sigma^2/2 in the drift is the Ito correction and it is the most
    commonly dropped term in hand-rolled simulations.  Sanity check that
    catches it instantly: E[S_T] must equal the forward S*exp((r-q)T).  Drop
    the correction and the mean comes out high by exp(sigma^2 T / 2), which at
    20 vol and one year is a 2% pricing error.
    """
    if antithetic:
        half = n_paths // 2
        z_half = rng.standard_normal(half)
        z = np.concatenate([z_half, -z_half])
    else:
        z = rng.standard_normal(n_paths)

    drift = (r - q - 0.5 * sigma**2) * T
    diffusion = sigma * np.sqrt(T) * z
    return S * np.exp(drift + diffusion), z


def mc_european(
    S,
    K,
    T,
    r,
    sigma,
    q=0.0,
    is_call=True,
    n_paths=200_000,
    antithetic=False,
    control_variate=True,
    seed=None,
) -> MCResult:
    """Monte Carlo price of a European option, with delta and gamma.

    Returns an MCResult carrying the standard error and the achieved variance
    reduction relative to naive sampling, so the benefit of the techniques is
    measured rather than asserted.

    Why antithetic defaults to FALSE
    --------------------------------
    This looks wrong -- antithetic sampling is free and always helps, right?
    Not when a control variate on S_T is already in use.  Measured standard
    deviation of the price estimate over 200 independent runs, 20k paths, and
    a 3-month option (see tests::test_antithetic_and_control_variate_conflict):

        strike    naive     antithetic    control    both
        70        0.0745      0.0066       0.00019   0.00022
        100       0.0486      0.0305       0.0213    0.0270
        130       0.0028      0.0028       0.0027    0.0028

    The control variate alone wins at EVERY strike, and adding antithetic to
    it makes things 15-25% worse near the money.

    The reason is worth understanding because it generalises.  Antithetic
    sampling only reduces variance for the part of the payoff that is ODD
    (antisymmetric) in Z -- that is the part where f(Z) and f(-Z) move in
    opposite directions and cancel.  A control variate on S_T removes exactly
    that part, since S_T is monotone in Z.  What remains is the EVEN part: the
    convexity.  An even function of Z is PERFECTLY POSITIVELY correlated
    between Z and -Z, so antithetic pairs stop cancelling and start
    reinforcing.  Empirically the pair correlation goes from about -0.45
    (helping) to about +0.95 (hurting).

    Two variance-reduction techniques are not additive; they can be
    redundant, and they can conflict.  Always measure.
    """
    S, K, T, r, sigma, q = (float(x) for x in (S, K, T, r, sigma, q))
    rng = np.random.default_rng(seed)
    df = np.exp(-r * T)

    S_T, z = _terminal_spot(S, T, r, q, sigma, n_paths, rng, antithetic)
    n = S_T.size
    half = n // 2 if antithetic else 0

    payoff = np.maximum(S_T - K, 0.0) if is_call else np.maximum(K - S_T, 0.0)
    discounted = df * payoff
    # Baseline for the variance-reduction figure, measured on the SAME pairing
    # basis as the final estimator so the ratio is apples to apples.
    _, naive_se = _mean_stderr(discounted, half)

    estimator = discounted
    if control_variate:
        # Control: S_T, whose expectation is the forward and therefore known
        # exactly.  Subtract beta*(S_T - E[S_T]); this has mean zero by
        # construction so the estimator stays unbiased whatever beta is, and
        # the variance-minimising beta is the OLS slope.
        control = S_T
        control_mean = S * np.exp((r - q) * T)
        cov = np.cov(discounted, control, ddof=1)
        beta = cov[0, 1] / cov[1, 1] if cov[1, 1] > 0 else 0.0
        estimator = discounted - beta * (control - control_mean)

    price, stderr = _mean_stderr(estimator, half)

    # Pathwise delta.  Differentiating the discounted payoff along the path:
    #   d/dS [ df * max(S_T - K, 0) ] = df * 1{S_T > K} * dS_T/dS
    # and since S_T is linear in S, dS_T/dS = S_T/S.  Valid because the
    # payoff is Lipschitz and differentiable almost everywhere -- the kink at
    # S_T == K has probability zero.  (This is exactly why the pathwise method
    # FAILS for a digital payoff, which is discontinuous; there you need the
    # likelihood-ratio method instead.)
    indicator = (S_T > K) if is_call else (S_T < K)
    sign = 1.0 if is_call else -1.0
    delta_paths = df * sign * indicator * (S_T / S)
    delta, delta_stderr = _mean_stderr(delta_paths, half)

    # Gamma by the likelihood-ratio method.  The pathwise estimator does not
    # work for gamma: differentiating the indicator gives a Dirac delta.  LR
    # instead differentiates the DENSITY, which is smooth, at the cost of
    # higher variance.
    #   d2/dS2 of the density gives weight (z^2 - z*sigma*sqrt(T) - 1) / (S^2 sigma^2 T)
    sqT = sigma * np.sqrt(T)
    lr_weight = (z**2 - z * sqT - 1.0) / (S**2 * sigma**2 * T)
    gamma, _ = _mean_stderr(discounted * lr_weight, half)

    return MCResult(
        price=price,
        stderr=stderr,
        delta=delta,
        delta_stderr=delta_stderr,
        gamma=gamma,
        n_paths=n,
        # Variance ratio, i.e. how many times more paths naive sampling would
        # need for the same precision.
        variance_reduction=float((naive_se / stderr) ** 2) if stderr > 0 else np.inf,
    )


def mc_american_lsm(
    S,
    K,
    T,
    r,
    sigma,
    q=0.0,
    is_call=False,
    n_paths=100_000,
    n_steps=50,
    degree=3,
    seed=None,
) -> MCResult:
    """American option by Longstaff-Schwartz least-squares Monte Carlo.

    At each exercise date, working backwards:
      1. Find the paths that are currently in the money.  Only these have a
         decision to make, and restricting the regression to them is what
         makes the fit accurate where it matters instead of wasting degrees of
         freedom on deep-OTM paths whose continuation value is ~0.
      2. Regress the DISCOUNTED future cashflow on a polynomial in the
         current spot.  The fitted value is the estimated continuation value.
      3. Exercise where intrinsic > fitted continuation.

    The critical detail is step 3: compare against the FITTED value, not the
    realised future cashflow.  Using the realised cashflow would let each path
    peek at its own future and produce a price biased ABOVE the true American
    value -- a "perfect foresight" bound rather than a price.  This is the
    single most common LSM bug and it is worth being able to state crisply.

    LSM is known to be slightly LOW-biased (the regression is imperfect, so
    the exercise policy is suboptimal, and a suboptimal policy is worth less).
    That direction of bias is the safe one for a market maker: you will not
    overpay for optionality you cannot actually harvest.
    """
    S, K, T, r, sigma, q = (float(x) for x in (S, K, T, r, sigma, q))
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    df_step = np.exp(-r * dt)

    # Simulate the full path grid.  Antithetic in the increments.
    half = n_paths // 2
    z = rng.standard_normal((half, n_steps))
    z = np.concatenate([z, -z], axis=0)
    log_increments = (r - q - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * z
    log_paths = np.log(S) + np.cumsum(log_increments, axis=1)
    paths = np.exp(log_paths)  # shape (n, n_steps), paths[:, -1] is S_T
    n = paths.shape[0]

    intrinsic_of = (lambda x: np.maximum(x - K, 0.0)) if is_call else (lambda x: np.maximum(K - x, 0.0))

    # cashflow[i] = the discounted-to-now value currently assigned to path i.
    cashflow = intrinsic_of(paths[:, -1])

    for t in range(n_steps - 2, -1, -1):
        cashflow *= df_step  # roll the existing cashflow back one step
        spot = paths[:, t]
        intrinsic = intrinsic_of(spot)
        itm = intrinsic > 0
        if itm.sum() < degree + 2:
            continue  # not enough points to fit; nobody exercises here

        # Regress continuation on a polynomial in spot, scaled to keep the
        # Vandermonde matrix well conditioned.  Unscaled powers of a ~650 SPY
        # price produce a condition number around 1e12 at degree 3, which
        # quietly destroys the fit.
        x = spot[itm] / K
        basis = np.vander(x, degree + 1, increasing=True)
        coef, *_ = np.linalg.lstsq(basis, cashflow[itm], rcond=None)
        continuation = basis @ coef

        exercise_now = intrinsic[itm] > continuation
        idx = np.flatnonzero(itm)[exercise_now]
        cashflow[idx] = intrinsic[idx]

    cashflow *= df_step  # final roll from the first exercise date to today
    # Pair-aware standard error: the increments were generated antithetically.
    price, stderr = _mean_stderr(cashflow, half)
    return MCResult(price=price, stderr=stderr, n_paths=n)


def geometric_asian_price(S, K, T, r, sigma, q=0.0, is_call=True, n_steps=50) -> float:
    """Closed-form price of a DISCRETELY-monitored geometric-average Asian.

    Exists because the geometric average of lognormals is itself lognormal:
        log A_g = (1/n) * sum_i log S_{t_i}
    is a sum of normals, hence normal.  With t_i = i*dt and n monitoring dates,

        m = log S + (r - q - sigma^2/2) * dt * (n+1)/2
        v = sigma^2 * dt * (n+1)(2n+1) / (6n)

    The v formula comes from Var[(1/n) sum_i W_{t_i}] = (1/n^2) sum_i sum_j
    min(t_i, t_j); the double sum telescopes to the expression above.  Sanity
    check: at n = 1 it collapses to sigma^2 * T, as it must.

    Then the payoff is a Black-Scholes option on a lognormal with those
    moments, priced directly rather than by mapping to an "adjusted spot",
    which is where sign errors breed.
    """
    n = int(n_steps)
    dt = T / n
    m = np.log(S) + (r - q - 0.5 * sigma**2) * dt * (n + 1) / 2.0
    v = sigma**2 * dt * (n + 1) * (2 * n + 1) / (6.0 * n)
    sd = np.sqrt(v)
    df = np.exp(-r * T)
    lnK = np.log(K)

    if is_call:
        return float(df * (np.exp(m + 0.5 * v) * _ncdf((m + v - lnK) / sd) - K * _ncdf((m - lnK) / sd)))
    return float(df * (K * _ncdf((lnK - m) / sd) - np.exp(m + 0.5 * v) * _ncdf((lnK - m - v) / sd)))


def mc_asian(
    S, K, T, r, sigma, q=0.0, is_call=True, n_paths=100_000, n_steps=50, seed=None
) -> MCResult:
    """Arithmetic-average Asian option -- the case with NO closed form.

    Included to make the point that the Monte Carlo machinery is not
    redundant.  An arithmetic Asian cannot be priced analytically because a
    sum of lognormals is not lognormal, so here simulation is the primary
    method rather than a check on something we already know.

    Uses the GEOMETRIC Asian as a control variate.  This is the textbook
    example of a well-chosen control and it is worth understanding why it
    works so well: the geometric average is ~99.9% correlated with the
    arithmetic average of the same path (they differ only by Jensen's
    inequality on the same numbers), and its price is closed-form.  High
    correlation plus a known mean is exactly the recipe, and it typically cuts
    the standard error by one to two orders of magnitude.
    """
    S, K, T, r, sigma, q = (float(x) for x in (S, K, T, r, sigma, q))
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    df = np.exp(-r * T)

    half = n_paths // 2
    z = rng.standard_normal((half, n_steps))
    z = np.concatenate([z, -z], axis=0)
    paths = np.exp(
        np.log(S) + np.cumsum((r - q - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * z, axis=1)
    )
    n = paths.shape[0]

    arith = paths.mean(axis=1)
    # Geometric mean via logs, not via prod(), which underflows for 50 factors
    # of ~650: 650**50 overflows float64 long before you take the root.
    geo = np.exp(np.log(paths).mean(axis=1))

    pay_a = np.maximum(arith - K, 0.0) if is_call else np.maximum(K - arith, 0.0)
    pay_g = np.maximum(geo - K, 0.0) if is_call else np.maximum(K - geo, 0.0)

    disc_a = df * pay_a
    disc_g = df * pay_g
    control_mean = geometric_asian_price(S, K, T, r, sigma, q, is_call, n_steps)
    cov = np.cov(disc_a, disc_g, ddof=1)
    beta = cov[0, 1] / cov[1, 1] if cov[1, 1] > 0 else 0.0
    est = disc_a - beta * (disc_g - control_mean)

    _, naive_se = _mean_stderr(disc_a, half)
    price, stderr = _mean_stderr(est, half)
    return MCResult(
        price=price,
        stderr=stderr,
        n_paths=n,
        variance_reduction=float((naive_se / stderr) ** 2) if stderr > 0 else np.inf,
    )


def _ncdf(x):
    from scipy.special import ndtr
    return ndtr(x)
