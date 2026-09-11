"""Running a book for a session, and taking its P&L apart.

The output that matters is not the total.  A single P&L number from a
simulation whose three most important inputs are assumptions (see
vsmm.mm.market) is a statement about those assumptions.  What survives the
assumptions is the DECOMPOSITION -- which activities make money, which lose
it, and where the boundary between them sits.

THE ATTRIBUTION IS EXACT, BY CONSTRUCTION
-----------------------------------------
Every dollar is assigned, and the pieces are made to add up to the change in
portfolio value rather than merely described as adding up:

    total = spread capture
          + delta P&L        (the book's delta, net of the hedge, times dS)
          + gamma P&L        (half gamma times dS squared -- realised vs implied)
          + skew P&L         (implied vol moved because SPOT moved along the
                              smile -- caused by the underlying, not by vol)
          + vega P&L         (implied vol moved because the LEVEL moved)
          + theta P&L        (decay over the step)
          + residual         (everything the second-order expansion misses:
                              vanna, volga, the skew's own delta, and the fact
                              that a Taylor series is not a repricing)
          - hedging cost

`residual` is reported, never hidden or spread across the other terms.  A
residual that grows is the signal that the book has moved somewhere the
expansion no longer describes, and a reader who cannot see it has no way to
know when to stop trusting the rest.

ADVERSE SELECTION IS MEASURED SEPARATELY, AS A MARKOUT
------------------------------------------------------
It is not one of the additive terms, because it is not a separate pot of
money -- it is a property of WHERE the other terms came from.  The measure
used is the standard one: take each fill, mark it at fair value some number of
minutes later, and see whether the position has moved for or against.  Split
by whether the order was informed, this is the number that decides whether a
spread is wide enough.

A maker whose uninformed markout is positive and whose informed markout is
sharply negative is behaving exactly as the theory says.  If the two are the
same, the flow model is not doing its job and nothing downstream is
meaningful.

Only the DIFFERENCE between the two is a measurement.  The level of both moves
with whichever way the session happened to go -- on a day when vol rises, a
book that is net long marks up on every fill it did, informed or not.  Reading
the level as a result would be reading one draw of a random path.

WHY SKEW IS ITS OWN LINE
------------------------
Because otherwise it hides inside vega and makes the book look like it has a
volatility view it does not have.  The fitted surface is sticky in moneyness:
when spot falls 2%, every strike sits 2% higher in log-moneyness, and on an
equity index -- where the smile slopes down -- implied vols fall with it.
Measured on this chain, a 2.08% drop in spot moved implied vols 1.9 vol points
lower on average with the level factor held perfectly constant.

Booking that as vega P&L is not wrong so much as useless: it attributes to
volatility a loss that was caused by the underlying, and a risk manager
reading it would hedge the wrong thing.  So the step's change in implied vol
is split at the source -- the part from spot moving along a FIXED smile, and
the part from the level factor moving -- and each is charged to the exposure
that actually produced it.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd

from ..pricing.black_scholes import black_greeks, black_price
from .flow import FlowConfig, attach_arrival_rates, sample_step_flow
from .market import MarketConfig, simulate_market_path
from .quoting import QuoteConfig, make_quotes

__all__ = [
    "SimConfig",
    "PnLAttribution",
    "SimResult",
    "build_universe",
    "simulate_session",
    "adverse_selection_breakeven",
]


@dataclass(frozen=True)
class SimConfig:
    market: MarketConfig = field(default_factory=MarketConfig)
    quote: QuoteConfig = field(default_factory=QuoteConfig)
    flow: FlowConfig = field(default_factory=FlowConfig)

    universe_size: int = 200
    min_vega: float = 5.0
    max_T: float = 1.0
    hedge_delta_threshold: float = 200.0    # shares of net delta before hedging
    hedge_cost_bps: float = 0.5             # of notional traded in the underlying
    contract_multiplier: float = 100.0
    markout_steps: int = 30                 # minutes, for the adverse-selection mark
    seed: int | None = 0


@dataclass
class PnLAttribution:
    """Every term in dollars.  `total` is the actual change in portfolio value."""

    spread_capture: float = 0.0
    delta: float = 0.0
    gamma: float = 0.0
    skew: float = 0.0
    vega: float = 0.0
    theta: float = 0.0
    residual: float = 0.0
    hedge_cost: float = 0.0
    total: float = 0.0

    @property
    def explained(self) -> float:
        return (self.spread_capture + self.delta + self.gamma + self.skew
                + self.vega + self.theta + self.residual - self.hedge_cost)

    def __repr__(self):
        return (
            f"PnL(total ${self.total:,.0f} = spread ${self.spread_capture:,.0f} "
            f"+ delta ${self.delta:,.0f} + gamma ${self.gamma:,.0f} "
            f"+ skew ${self.skew:,.0f} + vega ${self.vega:,.0f} + theta ${self.theta:,.0f} "
            f"+ resid ${self.residual:,.0f} - hedge ${self.hedge_cost:,.0f})"
        )


@dataclass
class SimResult:
    attribution: PnLAttribution
    fills: pd.DataFrame
    path: pd.DataFrame
    markout_informed: float = np.nan
    markout_uninformed: float = np.nan
    markout_all: float = np.nan
    n_fills: int = 0
    contracts_traded: float = 0.0

    @property
    def informed_share(self) -> float:
        if self.fills.empty:
            return np.nan
        return float(self.fills["informed"].mean())

    def __repr__(self):
        return (
            f"SimResult({self.n_fills:,} fills, {self.contracts_traded:,.0f} contracts; "
            f"{self.attribution!r}; markout/contract informed "
            f"${self.markout_informed:.3f} uninformed ${self.markout_uninformed:.3f})"
        )


def build_universe(table, config: SimConfig | None = None) -> pd.DataFrame:
    """Pick the contracts the maker quotes.

    A desk does not quote everything on the board.  It quotes what it can hedge
    and what someone might actually trade, and the selection here says so:
    enough vega for a vol view to be expressible, not so long-dated that a
    session's flow is irrelevant, and ranked by observed volume so the book
    concentrates where the real activity is.

    Ranking by volume rather than taking a moneyness band is deliberate.  Real
    option flow is extremely concentrated; a universe chosen by geometry rather
    than by activity would hand the simulated maker a spread of strikes nobody
    trades, and the resulting fill counts would be fiction.
    """
    cfg = config or SimConfig()
    u = table[(table["vega"] >= cfg.min_vega) & (table["T"] <= cfg.max_T)].copy()
    u = u.sort_values("volume", ascending=False).head(cfg.universe_size)
    return u.sort_values(["T", "strike"]).reset_index(drop=True)


def _carry_rates(universe):
    """Recover (r - q) and r for each contract from the fitted forward.

    The table stores the forward and discount at the snapshot instant.  To
    reprice as spot moves and time passes, the carry has to be separated out
    so the forward can be rebuilt at each step rather than held fixed -- a
    forward frozen while spot moves is a delta error that grows all session.
    """
    T0 = universe["T"].to_numpy(float)
    F0 = universe["forward"].to_numpy(float)
    S0 = universe["spot"].to_numpy(float)
    D0 = universe["discount"].to_numpy(float)
    carry = np.log(F0 / S0) / np.maximum(T0, 1e-9)      # r - q
    rate = -np.log(np.maximum(D0, 1e-12)) / np.maximum(T0, 1e-9)
    return carry, rate


def simulate_session(table, fits, config: SimConfig | None = None) -> SimResult:
    """Quote a book for one session and attribute the result."""
    cfg = config or SimConfig()
    rng = np.random.default_rng(cfg.seed)
    mult = cfg.contract_multiplier

    # One seed has to control the WHOLE simulation.  MarketConfig.seed
    # defaults to None, so a caller who sets only SimConfig.seed was getting a
    # fresh random price path on every call: two runs of the same config
    # returned different P&L, which makes every comparison in this module --
    # the breakeven sweep above all -- meaningless.  An explicit market seed
    # still wins, so paired designs can drive the path independently.
    market_cfg = cfg.market
    if market_cfg.seed is None:
        market_cfg = MarketConfig(**{**market_cfg.__dict__, "seed": cfg.seed})

    universe = build_universe(table, cfg)
    if universe.empty:
        return SimResult(PnLAttribution(), pd.DataFrame(), pd.DataFrame())
    universe = attach_arrival_rates(universe, market_cfg.n_steps, cfg.flow)

    K = universe["strike"].to_numpy(float)
    is_call = universe["is_call"].to_numpy(bool)
    T0 = universe["T"].to_numpy(float)
    carry, rate = _carry_rates(universe)
    slices = [fits.get(e) for e in universe["expiry"]]
    spot0 = float(universe["spot"].iloc[0])

    # The prevailing half-width we compete against, in vol, held constant over
    # the session: the market's SPREAD is far more persistent than its level.
    market_half_vol = np.maximum(universe["iv_spread"].to_numpy(float) / 2.0, 1e-5)

    atm_vol = float(table.loc[table["log_moneyness"].abs().idxmin(), "iv"])
    states = simulate_market_path(spot0, atm_vol, market_cfg)

    def mark_at(t_years, spot, vol_factor):
        """Price and greeks for the whole universe at one instant.

        The surface is STICKY IN MONEYNESS: when spot moves, each contract's
        vol is re-read from its fitted slice at the new log-moneyness rather
        than held at its old level.  That is what the fitted surface actually
        says, and it means the skew contributes its own delta -- which lands in
        `residual`, since a delta/gamma/vega expansion has no term for it.
        """
        T = np.maximum(T0 - t_years, 1e-6)
        F = spot * np.exp(carry * T)
        D = np.exp(-rate * T)
        k = np.log(K / F)
        base = np.array([
            (s.iv(kk) if s is not None else np.nan) for s, kk in zip(slices, k)
        ], dtype=float)
        iv = np.maximum(base * np.sqrt(vol_factor), 1e-4)
        g = black_greeks(F, K, T, iv, D, is_call, spot=spot)
        # `base` is the smile's own vol at the new moneyness, BEFORE the level
        # factor is applied.  Returned so the next step's vol change can be
        # split into the part spot caused and the part the level caused.
        return iv, g, (F, T, D), base


    def mark(state):
        return mark_at(state.t_years, state.spot, state.vol_factor)

    pnl = PnLAttribution()
    pos = np.zeros(len(universe))
    cash = 0.0
    shares = 0.0
    fills_log = []
    path_rows = []
    future_marks: dict = {}      # shared with the markout pass; each state's
                                 # prices are computed at most once

    iv_t, g_t, _, _ = mark(states[0])
    w_prev = cash + float(pos @ g_t.price) * mult + shares * states[0].spot

    for step in range(market_cfg.n_steps):
        state, nxt = states[step], states[step + 1]
        iv_t, g_t, (F_t, T_t, D_t), base_t = mark(state)

        # Book vega in dollars per VOL POINT, which is the unit the limit and
        # the skew are written in.
        book_vega_pt = float(pos @ g_t.vega) * mult / 100.0

        bid_iv, ask_iv, half_vol = make_quotes(iv_t, g_t.vega, book_vega_pt,
                                               market_half_vol, pos, cfg.quote)
        bid_px = black_price(F_t, K, T_t, np.nan_to_num(bid_iv, nan=1e-4), D_t, is_call)
        ask_px = black_price(F_t, K, T_t, np.nan_to_num(ask_iv, nan=1e-4), D_t, is_call)
        bid_px = np.where(np.isfinite(bid_iv), bid_px, np.nan)
        ask_px = np.where(np.isfinite(ask_iv), ask_px, np.nan)

        # The competing market re-prices as spot moves too.  Holding the
        # snapshot's quoted PRICES fixed while ours move was the bug that made
        # an earlier version of this trade 8,000 times a day at a 23x-wider
        # spread than everyone else: our quotes drifted across their stale
        # ones and looked like enormous improvements.  What persists in a real
        # market is the WIDTH others show, not the level.
        mkt_bid_px = black_price(F_t, K, T_t, np.maximum(iv_t - market_half_vol, 1e-4),
                                 D_t, is_call)
        mkt_ask_px = black_price(F_t, K, T_t, iv_t + market_half_vol, D_t, is_call)

        # What an informed trader knows: the part of the next half hour that
        # is NOT already determined.  Comparing the future price with today's
        # price would make them informed about theta, which is not
        # information -- every option decays and everyone knows it.  Measured
        # that way an "informed" trader simply sells everything, and the
        # simulated maker ends up long the whole board and PROFITS from more
        # informed flow, which is how this was caught.
        #
        # So the comparison is against the same future instant with spot and
        # the vol level held where they are now: same decay, no news.
        ahead_i = min(step + cfg.flow.information_horizon, len(states) - 1)
        ahead = states[ahead_i]
        if ahead_i not in future_marks:
            future_marks[ahead_i] = mark(ahead)[1].price
        carry_only = mark_at(ahead.t_years, state.spot, state.vol_factor)[1].price

        fills = sample_step_flow(
            universe, (bid_px, ask_px, cfg.quote.quote_size), g_t.price,
            (mkt_bid_px, mkt_ask_px), (future_marks[ahead_i], carry_only),
            rng=rng, config=cfg.flow,
        )

        step_spread = 0.0
        for f in fills:
            # Re-check the per-strike limit AT THE FILL, not only when the
            # quote was posted.  Several orders can arrive for one contract
            # inside a single step, and a limit tested once per step lets a
            # busy strike run past it by a full quote-size for each of them.
            # A real risk system pulls the quote on the fill; this is that.
            room = cfg.quote.max_contract_position - abs(pos[f.idx]) \
                if np.sign(f.signed_size) == np.sign(pos[f.idx]) else np.inf
            size = f.signed_size
            if np.isfinite(room):
                size = np.sign(size) * min(abs(size), max(room, 0.0))
            if size == 0.0:
                continue
            f = replace(f, signed_size=float(size))

            pos[f.idx] += f.signed_size
            cash -= f.signed_size * f.price * mult
            # Bought below fair or sold above it: the gross compensation.
            step_spread += (f.fair_price - f.price) * f.signed_size * mult
            fills_log.append({
                "step": step, "idx": f.idx, "strike": float(K[f.idx]),
                "expiry": universe["expiry"].iat[f.idx],
                "signed_size": f.signed_size, "price": f.price,
                "fair_price": f.fair_price, "edge_vol": f.edge_vol,
                "informed": f.informed, "vega": float(g_t.vega[f.idx]),
            })
        pnl.spread_capture += step_spread

        # Hedge the net delta back toward flat when it breaches the threshold.
        # A band rather than continuous hedging, because every hedge costs the
        # underlying's spread and a maker who rehedges every tick pays it away.
        book_delta = float(pos @ g_t.delta) * mult
        net_delta = book_delta + shares
        if abs(net_delta) > cfg.hedge_delta_threshold:
            trade = -net_delta
            cost = abs(trade) * state.spot * cfg.hedge_cost_bps / 1e4
            shares += trade
            cash -= trade * state.spot + cost
            pnl.hedge_cost += cost

        # --- attribution over the step, using greeks as of now -------------
        iv_n, g_n, _, base_n = mark(nxt)
        dS = nxt.spot - state.spot
        dt = nxt.t_years - state.t_years

        # Split the vol move at its source.  `base` is the smile's vol at the
        # new moneyness with the level factor untouched, so the difference in
        # `base` is what spot did, and the rest is what the level did.
        dsig_skew = state.iv_of(base_n) - state.iv_of(base_t)
        dsig_level = (iv_n - iv_t) - dsig_skew

        qm = pos * mult
        d_delta = (float(qm @ g_t.delta) + shares) * dS
        d_gamma = 0.5 * float(qm @ g_t.gamma) * dS * dS
        d_skew = float(qm @ (g_t.vega * dsig_skew))
        d_vega = float(qm @ (g_t.vega * dsig_level))
        d_theta = float(qm @ g_t.theta) * dt
        pnl.delta += d_delta
        pnl.gamma += d_gamma
        pnl.skew += d_skew
        pnl.vega += d_vega
        pnl.theta += d_theta

        # Recorded per step, not just in total.  A session's attribution can
        # be dominated by a handful of minutes, and an aggregate gives no way
        # to see that -- or to notice when one term is being driven by a
        # position the averages do not show.
        path_rows.append({
            "step": step, "spot": state.spot, "vol_factor": state.vol_factor,
            "book_vega_pt": float(pos @ g_t.vega) * mult / 100.0,
            "book_vega_pt_pre_fill": book_vega_pt,
            "net_delta_pre_hedge": net_delta,
            "shares": shares, "n_positions": int((pos != 0).sum()),
            "gross_contracts": float(np.abs(pos).sum()),
            "spread": step_spread, "delta": d_delta, "gamma": d_gamma,
            "skew": d_skew, "vega": d_vega, "theta": d_theta,
            "mean_dsig_skew": float(np.mean(dsig_skew)),
        })

    # Close the books at the terminal state.
    iv_T, g_T, _, _ = mark(states[-1])
    w_final = cash + float(pos @ g_T.price) * mult + shares * states[-1].spot
    pnl.total = w_final - w_prev
    # Whatever the expansion did not capture.  Defined as the closing
    # difference so the terms are guaranteed to add to the actual P&L.
    pnl.residual = pnl.total - (pnl.spread_capture + pnl.delta + pnl.gamma
                                + pnl.skew + pnl.vega + pnl.theta - pnl.hedge_cost)

    fills_df = pd.DataFrame(fills_log)
    result = SimResult(pnl, fills_df, pd.DataFrame(path_rows))
    if not fills_df.empty:
        result.n_fills = len(fills_df)
        result.contracts_traded = float(fills_df["signed_size"].abs().sum())
        _attach_markouts(result, states, mark, K, cfg)
    return result


def _attach_markouts(result, states, mark, K, cfg):
    """Mark every fill at fair value `markout_steps` minutes later.

    Per contract, so that a big informed trade and a small one are compared on
    the same footing.  Positive means the position moved our way after we took
    it; negative is adverse selection, and it is the number the spread has to
    cover.
    """
    marks = {}
    fills = result.fills
    horizon = cfg.markout_steps
    out = np.empty(len(fills))

    for i, row in enumerate(fills.itertuples()):
        later = min(row.step + horizon, len(states) - 1)
        if later not in marks:
            marks[later] = mark(states[later])[1].price
        future_price = marks[later][row.idx]
        # Value change on the position acquired, per contract traded.
        out[i] = (future_price - row.fair_price) * np.sign(row.signed_size) * \
            cfg.contract_multiplier

    fills = fills.assign(markout=out)
    result.fills = fills
    size = fills["signed_size"].abs()
    result.markout_all = float((fills["markout"] * size).sum() / size.sum())
    for flag, attr in ((True, "markout_informed"), (False, "markout_uninformed")):
        m = fills[fills["informed"] == flag]
        if len(m):
            s = m["signed_size"].abs()
            setattr(result, attr, float((m["markout"] * s).sum() / s.sum()))
    return result


def adverse_selection_breakeven(table, fits, config: SimConfig | None = None,
                                fractions=None, n_paths: int = 3) -> pd.DataFrame:
    """Sweep the informed fraction and find where the strategy stops working.

    This is the honest headline of the whole layer.  `informed_fraction` cannot
    be measured from a snapshot, so reporting one P&L at one assumed value
    would be reporting the assumption.  Sweeping it converts the output from a
    number into a boundary: how much informed flow the quoted spread can
    absorb before the book stops making money.

    Averaged over several paths, because a single session's P&L is dominated by
    which way spot happened to go.
    """
    cfg = config or SimConfig()
    fractions = [0.0, 0.05, 0.10, 0.15, 0.25, 0.40, 0.60] if fractions is None else fractions

    def run(frac):
        flow = FlowConfig(**{**cfg.flow.__dict__, "informed_fraction": frac})
        out = []
        for path in range(n_paths):
            c = SimConfig(**{**cfg.__dict__, "flow": flow,
                             "market": MarketConfig(**{**cfg.market.__dict__, "seed": 100 + path}),
                             "seed": 500 + path})
            r = simulate_session(table, fits, c)
            out.append((r.attribution.total, r.attribution.spread_capture,
                        r.markout_all, r.attribution.vega, r.attribution.skew))
        return np.array(out, dtype=float)

    # The zero-information run is the control, and every other fraction is
    # compared to it PATH BY PATH.  The level of a session's P&L is dominated
    # by which way spot went, which is common to both runs and cancels in the
    # difference; without the pairing the effect being measured sits inside a
    # standard deviation three times its own size.
    base = run(0.0)
    rows = []
    for frac in fractions:
        res = base if frac == 0.0 else run(frac)
        diff = res[:, 0] - base[:, 0]
        rows.append({
            "informed_fraction": frac,
            "total_pnl": float(res[:, 0].mean()),
            "total_pnl_sd": float(res[:, 0].std(ddof=1)),
            "cost_vs_no_information": float(diff.mean()),
            "cost_se": float(diff.std(ddof=1) / np.sqrt(n_paths)) if n_paths > 1 else np.nan,
            "spread_capture": float(res[:, 1].mean()),
            "markout_per_contract": float(np.nanmean(res[:, 2])),
        })
    return pd.DataFrame(rows)
