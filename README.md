# volsurface-mm

An implied-volatility surface for SPY, built from real option quotes, and a
market-making simulator that trades on it.

The point of the project is not the surface. It is the chain of decisions
between a CDN full of quotes and a book that makes money, and whether each one
survives being checked. Most of the work here is throwing things away, and
most of the findings are negative.

```bash
python -m venv .venv && source .venv/bin/activate && pip install -e ".[dev]"
pytest -q                              # 214 tests
python scripts/build_figures.py        # ~2 min: every figure and parquet
python scripts/price_note.py           # ~1 min: the structured note
streamlit run dashboard/app.py         # interactive
```

Everything reproduces from a fresh clone, with no network after the install. The
option quotes (776K gzipped) and the Treasury yields are committed, so the
numbers below are not claims you have to take on trust — rerun the script and
check them.

## What it does

| Layer | What it produces |
|---|---|
| `vsmm.pricing` | Black-76/BSM with Greeks, CRR and Leisen-Reimer trees, Monte Carlo with control variates, a safeguarded-Newton IV solver, an autocallable note by simulation and PDE |
| `vsmm.data` | CBOE delayed-quote loader, Treasury CMT curve, explicit day-count conventions |
| `vsmm.surface` | Forward extraction from put-call parity, quote filtering, an SVI fit constrained against arbitrage, local volatility, gamma exposure |
| `vsmm.signal` | Rich/cheap scoring, and the case against believing it |
| `vsmm.mm` | Quoting, inventory, order flow, delta hedging, P&L attribution |
| `vsmm.viz` | The charts in `reports/figures` |

## The headline numbers

**The surface.** 13,296 raw quotes reduce to 4,535 usable ones. 32 expiries
from 4 days to 2.3 years fit to a median 0.127 vol points, worst 0.326, with
no butterfly arbitrage at any quoted strike and no calendar arbitrage between
any two strikes that are both listed. Beyond the quotes the wings are straight
lines and the claim stops: 14 expiries fail the butterfly test within 0.05
log-moneyness of their last strike, and 27 within 0.5.

**The forward.** Call and put implied vols agree to −0.0035 vol points near the
money, which is the sharpest available evidence that everything downstream is
built on the right forward.

**The relative-value signal.** There isn't one worth trading. 95.6% of the
variance in the residual between quotes and the surface is shared with
neighbouring strikes — that part is SVI failing to bend to the true smile, not
a mispriced contract. Of 1,748 contracts that differ from the surface, 49
survive the cost of crossing the spread and 5 are liquid and statistically
significant. They are worth two to three cents each.

**The market maker.** With no informed flow the book earns ~$54,000 a session,
almost entirely spread capture. Adverse selection costs about $42,000 per unit
of informed fraction: at 60% informed it costs $22,370 ± 8,162, so the quoted
spread absorbs any plausible level of it.

That sequence is the argument. There is no edge in predicting where the
surface should sit, so the money is in being paid to provide liquidity around
it.

## Pricing a structured note

A two-year autocallable on SPY. Each quarter it pays a coupon if SPY is at or
above 70% of its starting level, and repays early at face value if SPY is at or
above 100%. If it lasts two years and SPY finishes below 70%, the holder takes
SPY's full loss.

| Volatility used | Coupon that makes it worth face value |
|---|---|
| One flat vol, at the starting level (18.9%) | 6.9% a year |
| **Local vol, from the smiles at 16 expiries** | **about 10% a year** |
| One flat vol, at the 70% barrier (26.6%) | 11.4% a year |

Nothing tells you beforehand which single vol to use: the early repayment
depends on vol near 100% and the loss depends on vol near 70%. Local vol uses
both.

How it was checked:

- Local vol gives back the fitted smile within 0.14 vol points at the 14 expiries
  from three months out, strikes 70% to 120% of the forward. Against the 1,506 real
  quotes there, the median miss is 0.05 and the worst is 0.28.
- At a 2% quarterly coupon, the PDE gives $990.31 per $1,000 and 200,000
  simulated paths give $990.08 ± 0.28.
- The two methods share a payoff, so agreeing is not proof. With flat vol and two
  dates the note has an exact answer, and both match it.

What it is not:

- The coupon is a model value, not an offer. It leaves out the issuer's credit
  risk and every fee.
- Moving the discount rate alone by 25 bp moves the coupon by 0.27, and
  Treasuries are only a stand-in for a funding rate. How far a different model
  would move it is not measured here.
- Only 16 of the 32 expiries are used. One listed within 11 days of the one before is
  skipped, because the slope between two noisy fits that close means little. All
  the skipped ones are under three months, and options that short are repriced
  badly: up to 3.2 vol points off within 5% of the forward. The note first pays at
  three months, and using every expiry moves its coupon by 0.03.
- Beyond the quoted strikes local vol is held flat past six standard deviations.
  Stopping at four or eight moves the coupon by 0.01 or less.
- Barriers are checked on the quarterly dates only.
- Local vol matches today's smile and implies future smiles that are flatter than
  markets usually show. A desk would compare it with stochastic volatility.

## Gamma exposure

Dealers who hedge options have to trade SPY as it moves. Gamma exposure adds up
how much, over every open contract. This is the evening of September 10, 2026,
with SPY at $758.62:

| | |
|---|---|
| Net exposure | −$12.8 billion per 1% move |
| Flip, where the net crosses zero | $770 |
| Strike with the most call exposure ("call wall") | $770 |
| Strike with the most put exposure ("put wall") | $760 |

Negative means dealers would sell as SPY falls and buy as it rises, which adds to
the move.

**The sign is an assumption.** The usual convention says dealers are long every
call and short every put. No public data shows who holds what, and the flip
depends on it:

| Dealers are net long | Net exposure | Flip |
|---|---|---|
| **every call** | **−$12.8 billion** | **$770** |
| 75% of calls | −$16.4 billion | $776 |
| 50% of calls | −$20.0 billion | $787 |

Three details each change the answer without looking wrong. The snapshot was taken
at 10:31 PM, so that day's options had expired but were still listed with a gamma.
The quotes froze at the close, so time has to run from 4 PM, not 10:31. And the
next-day expiry, 16% of all the exposure, is too short for the parity fit, so its
forward is carried from spot.

What it is not:

- A signal. One evening cannot show whether these levels predict anything.
- Up to the minute. Open interest is a published count, and the feed doesn't say
  whether it includes that day's trades.
- A forecast of volatility. Each contract keeps its own implied vol as SPY moves.

## What is real and what is assumed

This matters more than any result above, so it is stated in one place.

Everything through the fitted surface is **measured** from a real snapshot
(SPY, 2026-09-10, post-close). The relative-value stage is measured too. Local
volatility and the note are a **model** on top of it, and gamma exposure rests on
a guess about who holds the options. Both sets of assumptions are listed in the
sections above.

The market-making layer is **simulated**, because the CBOE feed is a snapshot
with no history — there is no way to ask it what happened in the next five
minutes. Within that layer:

*Calibrated to real data:* the surface, the spreads we compete against, the
depth at each strike, the relative activity across strikes.

*Assumed, and not measurable from any snapshot:* how fast implied vol moves
intraday, how realised vol compares to implied, how vol responds to spot, and
what share of flow is informed.

So the simulator's output is deliberately not a P&L. It is the **boundary** —
how much informed flow the spread can absorb before the book stops working.
A single P&L number would be a statement about the assumptions.

One assumption is pinned to something observable rather than chosen: the
spot-vol beta is set so the model reproduces the fact that index *fixed-strike*
implied vols are roughly sticky. That is not a free parameter dressed up; it
is the parameter the whole result turns on, and it is constrained by a
regularity nobody disputes.

## Things that were wrong

Each of these produced output that looked correct.

**The far-wing filter never fired.** It capped moneyness at 4 standard
deviations but standardised by each quote's *own* implied vol — and wing vol is
exactly what's inflated out there, so the yardstick stretched with the distance
being measured. It reported a maximum of 3.35 sigma on strikes sitting 18 ATM
sigmas out.

**Calendar arbitrage was enforced at one point and claimed everywhere.** Total
variance must be non-decreasing in maturity at *every* strike; the code checked
it at the money. Two smiles can agree at the money and cross in a wing, and
these did. Fixing it took three attempts: checking the full strike range
compares real expiries against extrapolated fiction (error 0.15 → 13 vol
points), and repairing a wing violation by raising the whole curve makes the
at-the-money fit pay for it (0.15 → 0.74). The floor is now a constraint inside
the solve rather than a patch applied after it.

**The butterfly test had a wrong constant.** One term of Durrleman's *g* was a
quarter of its true size, because the 4 was squared along with the slope. The
test compared only the *sign* of *g* with the density implied by option prices,
and the sign was right. The value was typically 13% off on the test smile. No
fitted number moved, because the fit never uses *g*, but this file claimed there
was no butterfly arbitrage "anywhere", and that was false beyond the quotes. It
showed up when a local volatility model, which divides by *g*, could not give
back the option prices it was built from. The test now compares values.

**Diagnostics that didn't reconcile.** The prep module promised every filtered
quote was counted. The in-the-money twin gate silently dropped exactly half the
chain — the largest category by far.

**Competitors' quotes were frozen.** Their snapshot prices stayed fixed while
ours moved with spot, so ours drifted across theirs and read as huge
improvements. A maker quoting 23× wider than the market filled 8,000 times a
day.

**Spread capture came out negative** — arithmetically impossible for a maker
quoting around its own fair value. The inventory skew was an absolute 1.0 vol
point against a 0.044 vol point half-spread, so a loaded book quoted straight
through fair.

**"Informed" meant informed about theta.** Defined as buying whatever would be
worth more in thirty minutes, informed traders simply sold everything, because
over thirty minutes decay dominates every option. The maker ended up long the
whole board and P&L *improved* with adverse selection.

**The leverage effect was missing**, which inverted the simulation. A
sticky-in-moneyness surface makes implied vol *fall* when spot falls, because
every strike slides up a downward-sloping skew. A maker short puts into a
sell-off then booked a profit on vega.

**An aggregate vega limit is not a position limit.** The book sat near zero net
vega holding 30,000 contracts gross — neutral to the surface moving up and
down, enormously exposed to it changing shape. Single minutes cost $90,000 on
smile moves of a tenth of a vol point.

## Two things worth knowing if you extend it

**Markout is not the cost of adverse selection.** At 15% informed flow,
markouts imply $273,000 of damage while the paired P&L difference is $6,500 —
a factor of 40. Position limits and inventory skew mean the maker doesn't hold
the adversely-selected position for the full markout horizon. Markout measures
the cost of being run over *and holding*.

**Skew P&L and vega P&L are two halves of one spot move and nearly cancel.**
Booking the skew slide as vega attributes to volatility a loss the underlying
caused, and a risk manager reading it would hedge the wrong thing. The
attribution separates them at the source; with the vol level frozen, every
penny lands in skew and vega is exactly zero.

## Layout

```
src/vsmm/          pricing, data, surface, signal, mm, viz
tests/             214 tests; fixtures are a real trimmed snapshot, never the network
scripts/           build_figures.py rebuilds every figure and parquet from data/raw;
                   price_note.py prints every number in the note section
dashboard/         streamlit app
reports/figures/   12 figures (gitignored; regenerate with the script)
data/raw/          the committed snapshot everything is calibrated to
```

Module docstrings carry the reasoning. Commit messages carry the findings with
the numbers that produced them — they are the real documentation of why the
code looks like this, and they are worth reading before changing anything.

## Known limitations

- One snapshot. Nothing here establishes that any signal *predicts* anything;
  that needs a time series and is stated as out of scope wherever it arises.
- The surface moves as a single level factor plus the skew slide. A book that
  is flat vega but long skew carries risk this model cannot see.
- Order flow is simulated. The relative activity across strikes is calibrated;
  the absolute arrival rate is not.
- The early-exercise correction leaves a residual of about −0.5 vol points on
  in-the-money puts. It does not reach the surface, which keeps only the
  out-of-the-money leg, but it is visible in the call-put diagnostic and is not
  fully explained.
