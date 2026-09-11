"""Shared fixtures.

The CBOE snapshot is committed as a gzipped fixture rather than fetched.  A
test that hits the network is not a test: it fails when the market is closed,
when the CDN is slow, and it silently changes what it is testing every day.
The fixture is a real snapshot (SPY, 2026-09-10 post-close) trimmed to eight
expiries spanning 4 days to 2.3 years, which keeps every code path exercised
at a fraction of the size.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

FIXTURE = Path(__file__).parent / "fixtures" / "cboe_spy_2026-09-10.json.gz"


@pytest.fixture(scope="session")
def snapshot():
    from vsmm.data.cboe import load_chain_json

    return load_chain_json(FIXTURE, symbol="SPY")


@pytest.fixture(scope="session")
def curve():
    """Treasury curve for the fixture's date, hardcoded to stay offline.

    Values are the real CMT yields published for 2026-09-10, converted from
    bond-equivalent to continuously compounded.
    """
    import numpy as np

    from vsmm.data.rates import RateCurve, _bey_to_continuous

    tenors = np.array([1 / 12, 1.5 / 12, 2 / 12, 0.25, 4 / 12, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 20.0, 30.0])
    cmt = np.array([3.91, 3.93, 4.01, 4.00, 4.11, 4.07, 4.28, 4.56, 4.63, 4.75, 4.84, 4.95, 5.39, 5.37])
    return RateCurve(tenors, _bey_to_continuous(cmt), pd.Timestamp("2026-09-10").date(), "treasury_cmt_fixture")


@pytest.fixture(scope="session")
def iv_table(snapshot, curve):
    """The prepared IV table for the fixture chain.

    Session-scoped because preparing it inverts every quote twice over and
    runs a binomial tree per contract for the early-exercise correction; doing
    that once per test would dominate the suite's runtime.  Tests must treat
    it as READ-ONLY.
    """
    from vsmm.surface.prep import prepare_iv_table

    table, _ = prepare_iv_table(snapshot, curve)
    return table


@pytest.fixture(scope="session")
def iv_diagnostics(snapshot, curve):
    """The diagnostics half of the same call, for the filter-accounting tests."""
    from vsmm.surface.prep import prepare_iv_table

    _, diag = prepare_iv_table(snapshot, curve)
    return diag
