"""Interactive dashboard for the volatility surface and the market maker.

Run:  streamlit run dashboard/app.py

WHAT THIS IS FOR
----------------
The figures in reports/ answer fixed questions.  This answers the ones that
only arise once you are looking: what happens to the book if I quote tighter,
how much informed flow can this spread absorb, which contracts does the signal
actually flag.  Those are questions about SENSITIVITY, and a static chart
cannot be asked them.

The surface panels read cached parquet written by scripts/build_figures.py,
because fitting 32 SVI slices takes twelve seconds and nobody should wait for
it on every widget change.  The market-making panel deliberately does NOT
cache across parameter changes -- re-running the session is the point.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from vsmm.mm.flow import FlowConfig                      # noqa: E402
from vsmm.mm.market import MarketConfig                  # noqa: E402
from vsmm.mm.quoting import QuoteConfig                  # noqa: E402
from vsmm.mm.simulator import SimConfig, simulate_session  # noqa: E402
from vsmm.signal.relative_value import compute_signal, diagnose_signal  # noqa: E402
from vsmm.surface.svi import fit_svi_surface             # noqa: E402
from vsmm.viz.mm_plots import plot_inventory_path, plot_pnl_attribution  # noqa: E402
from vsmm.viz.signal_plots import plot_edge_funnel, plot_residual_decomposition  # noqa: E402
from vsmm.viz.surface_plots import (                     # noqa: E402
    plot_smiles,
    plot_surface_heatmap,
    plot_term_structure,
)

AS_OF = "2026-09-10"
PROCESSED = ROOT / "data" / "processed"

st.set_page_config(page_title="SPY vol surface & market making", layout="wide")


@st.cache_data(show_spinner="loading the prepared IV table…")
def load_table():
    path = PROCESSED / f"iv_table_{AS_OF}.parquet"
    if not path.exists():
        return None
    return pd.read_parquet(path)


@st.cache_resource(show_spinner="fitting the SVI surface…")
def load_fits(_table):
    return fit_svi_surface(_table)


@st.cache_data(show_spinner="scoring contracts…")
def load_signal(_table, _fits):
    sig = compute_signal(_table, _fits)
    return sig, diagnose_signal(sig)


table = load_table()
if table is None:
    st.error(
        f"No prepared data at `data/processed/iv_table_{AS_OF}.parquet`.\n\n"
        "Run `python scripts/build_figures.py` first — it writes everything "
        "this dashboard reads."
    )
    st.stop()

fits = load_fits(table)
signal, sdiag = load_signal(table, fits)

st.title("SPY implied volatility surface")
st.caption(
    f"Snapshot {AS_OF} · {len(table):,} contracts across {table['expiry'].nunique()} "
    f"expiries · fitted with no butterfly or calendar arbitrage where strikes are listed"
)

surface_tab, signal_tab, mm_tab = st.tabs(
    ["Surface", "Relative value", "Market making"]
)

# ---------------------------------------------------------------------------
# Surface
# ---------------------------------------------------------------------------
with surface_tab:
    rmse = np.array([p.rmse_vol for p in fits.values()]) * 100
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("expiries fitted", len(fits))
    c2.metric("median fit error", f"{np.median(rmse):.3f} vol pts")
    c3.metric("worst fit error", f"{rmse.max():.3f} vol pts")
    c4.metric("arbitrage violations",
              sum(1 for p in fits.values() if p.max_butterfly_violation > 0))

    left, right = st.columns([3, 2])
    with left:
        st.pyplot(plot_smiles(table, fits), use_container_width=True)
    with right:
        st.pyplot(plot_term_structure(fits), use_container_width=True)
    st.pyplot(plot_surface_heatmap(fits, table=table), use_container_width=True)

    with st.expander("per-expiry fit detail"):
        st.dataframe(pd.DataFrame([
            {"expiry": e, "days": round(p.T * 365, 1), "points": p.n_points,
             "ATM vol %": round(p.atm_vol * 100, 2),
             "ATM skew": round(p.atm_skew, 3),
             "rmse (vol pts)": round(p.rmse_vol * 100, 3),
             "butterfly violation": p.max_butterfly_violation,
             "calendar bump": p.calendar_bump}
            for e, p in sorted(fits.items())
        ]), use_container_width=True, hide_index=True)

# ---------------------------------------------------------------------------
# Relative value
# ---------------------------------------------------------------------------
with signal_tab:
    st.markdown(
        "**The residual is not the signal.** Most of the distance between a quote "
        "and the surface is shared with neighbouring strikes — that part is SVI "
        "failing to bend to the true smile, not a mispriced contract. What is left "
        "has to clear the cost of crossing the spread."
    )
    local_share = signal["local_bias"].var() / signal["residual_vol"].var()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("contracts scored", f"{sdiag.n_contracts:,}")
    c2.metric("residual that is model", f"{local_share:.0%}")
    c3.metric("survives the spread", f"{sdiag.survival_rate:.1%}")
    c4.metric("tradeable", sdiag.n_tradeable)

    left, right = st.columns(2)
    with left:
        st.pyplot(plot_residual_decomposition(signal), use_container_width=True)
    with right:
        st.pyplot(plot_edge_funnel(sdiag), use_container_width=True)

    st.subheader("What survived")
    winners = signal[signal["tradeable"]].copy()
    if winners.empty:
        st.info("Nothing clears every gate on this snapshot.")
    else:
        show = winners.assign(
            **{"edge (vol pts)": (winners["edge_after_cost"] * 100).round(3),
               "quote width (vol pts)": (winners["iv_spread"] * 100).round(3),
               "z": winners["z"].round(2),
               "market IV %": (winners["iv"] * 100).round(2),
               "fitted IV %": (winners["fitted_iv"] * 100).round(2)}
        )[["expiry", "strike", "market IV %", "fitted IV %", "edge (vol pts)",
           "quote width (vol pts)", "z", "vega", "open_interest", "volume"]]
        st.dataframe(show, use_container_width=True, hide_index=True)
        st.caption(
            "Positive edge means the market is above the surface — rich, so the "
            "trade is to sell. At these vegas the whole set is worth a few cents "
            "a contract; it is real and it is not a business."
        )

# ---------------------------------------------------------------------------
# Market making
# ---------------------------------------------------------------------------
with mm_tab:
    st.markdown(
        "**Every input on the left is an assumption.** A snapshot cannot reveal how "
        "fast vol moves intraday, how realised vol will compare to implied, or what "
        "share of flow is informed. Read the output as a function of these, never "
        "as a forecast."
    )

    controls, results = st.columns([1, 3])
    with controls:
        st.subheader("Assumptions")
        informed = st.slider("informed flow (%)", 0, 80, 15, step=5,
                             help="Share of orders that are on the right side of the "
                                  "next half hour. Not measurable from a snapshot.") / 100
        realised = st.slider("realised vol ÷ implied", 0.5, 1.5, 1.0, step=0.05,
                             help="Below 1.0 a short-gamma book earns the difference.")
        beta = st.slider("leverage effect (spot-vol beta)", -16.0, 0.0, -10.0, step=1.0,
                         help="Relative vol move per unit spot move. At 0 the model "
                              "says vol falls when spot falls, which is backwards for "
                              "an index and inverts the whole result.")
        st.subheader("Our quoting")
        mult = st.slider("spread ÷ market spread", 0.5, 3.0, 1.0, step=0.1,
                         help="Below 1.0 we improve on the market and take the whole "
                              "trade; above 1.0 we are behind it and trade less.")
        max_vega = st.slider("vega limit ($/vol pt)", 5_000, 60_000, 25_000, step=5_000)
        max_pos = st.slider("position limit (contracts/strike)", 50, 1500, 400, step=50)
        seed = st.number_input("path seed", 0, 9999, 1, step=1)
        st.caption("Each run is one session of 390 minutes.")

    cfg = SimConfig(
        market=MarketConfig(realised_ratio=realised, spot_vol_beta=beta, seed=int(seed)),
        quote=QuoteConfig(spread_multiple_of_market=mult, max_book_vega=float(max_vega),
                          max_contract_position=int(max_pos)),
        flow=FlowConfig(informed_fraction=informed),
        seed=int(seed),
    )
    with st.spinner("running the session…"):
        result = simulate_session(table, fits, cfg)

    with results:
        a = result.attribution
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("session P&L", f"${a.total:,.0f}")
        c2.metric("spread captured", f"${a.spread_capture:,.0f}")
        c3.metric("fills", f"{result.n_fills:,}")
        c4.metric("markout gap, informed − uninformed",
                  f"${result.markout_informed - result.markout_uninformed:,.2f}"
                  if result.n_fills and np.isfinite(result.markout_informed) else "—")

        st.pyplot(plot_pnl_attribution(a), use_container_width=True)
        st.pyplot(plot_inventory_path(result.path), use_container_width=True)

        st.caption(
            "One session is one draw. The level of the total is mostly which way "
            "spot went; what is stable across paths is the spread captured and the "
            "gap between informed and uninformed markouts."
        )

    with st.expander("fills"):
        if result.fills.empty:
            st.info("No fills — at this spread we are behind the market everywhere.")
        else:
            st.dataframe(
                result.fills.groupby("informed").agg(
                    fills=("signed_size", "size"),
                    contracts=("signed_size", lambda s: s.abs().sum()),
                    mean_edge_vol_pts=("edge_vol", lambda s: round(s.mean() * 100, 3)),
                    mean_markout=("markout", lambda s: round(s.mean(), 2)),
                ).reset_index(),
                use_container_width=True, hide_index=True,
            )
