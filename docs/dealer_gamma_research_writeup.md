# Intraday Futures & Dealer-Gamma: A Systematic Alpha Search

> An end-to-end quantitative research project: building an institutional-grade options
> data pipeline from raw exchange feeds, a memory-bounded backtesting engine, and a
> validation framework rigorous enough to **honestly reject my own hypotheses** rather
> than trade a flattering backtest.

---

## TL;DR

I set out to find tradable edge in intraday CME futures (MNQ/MES) and ES options dealer
gamma. Over the course of the project I built a complete research stack — a raw Databento
options pipeline, a tick-level backtester that streams 13.6 GB on a 16 GB machine, and a
statistical validation harness — and used it to test six distinct hypotheses.

**Five of the six were rejected. One survived as a real but non-tradable risk signal.**

That outcome is the point. The hard part of quant research is not generating signals; it
is distinguishing a genuine edge from an artifact of overfitting, look-ahead, survivorship,
or transaction costs. This project is a demonstration of the engineering and statistical
discipline required to make that distinction — and the willingness to act on a negative
result instead of rationalizing it.

| Hypothesis | Method | Verdict |
|---|---|---|
| VWAP-band **mean-reversion (fade)** | Tick backtest, OOS | ❌ Negative OOS (−$2,375 / 592 trades, expectancy −$4.01) |
| VWAP-band **breakout** | Tick backtest, OOS | ❌ Negative in every sample |
| Dealer-gamma **regime gate** (directional filter) | Bucketed expectancy by regime | ❌ "Favorable" bucket was the *worst* |
| Dealer gamma → **realized-vol predictor** | Cross-instrument, 2 independent windows, persistence-controlled | ✅ **Real & reproducible** (short-gamma days ≈ 60% higher RV) |
| Dealer gamma as a **long-vol trade** | Realized-vs-implied, forecast-error partial correlation | ❌ Priced in — no edge beyond free persistence |
| **Variance risk premium** (short vol) | Convex P&L simulation, tail analysis | ⚠️ Real premium, but tail eats the carry; instrument-dependent |
| Diversified **time-series momentum** | 12-ETF basket, OOS split, vs buy-and-hold | ❌ Doesn't beat holding the basket in the testable period |

The one survivor — dealer gamma as a volatility *predictor* — does not constitute a
trade (it's already in option prices), but it is a validated **risk-management dial**:
short-gamma days are empirically when a short-vol book's tail concentrates.

---

## Why this project is worth reading

Most retail quant projects stop at the first backtest with an attractive Sharpe. This one
runs every result into the walls that actually matter:

- **Out-of-sample and independent-window validation** — nothing is trusted on the data it
  was discovered on.
- **Confound controls** — every "edge" is tested for whether it survives *after* removing
  free, trivially-available information (vol persistence; the option market's own implied
  forecast).
- **Transaction-cost and benchmark reality** — does the signal beat the naive alternative
  (buy-and-hold, hold-the-basket) *net of costs*?
- **Tail-aware economics** — short-volatility P&L is measured in *variance* terms so the
  convex left tail isn't hidden by vol-point averaging.

The result is a body of trustworthy negative findings — which is precisely the skill that
separates a researcher who will preserve capital from one who will blow up on a mirage.

---

## Technical architecture

### 1. Intraday execution & strategy engine (`mnq_vwap_band_strategy.py`)

A vectorized intraday backtester in **polars + numpy**:

- **Signals:** session-anchored VWAP with volume-weighted ±1σ/±2σ bands; volume-profile
  High-Volume-Node (HVN) support/resistance composited from prior *N* sessions (no
  look-ahead); signed order-flow delta (aggressor-side imbalance).
- **Tick-level execution engine:** a pure-numpy per-session engine with vectorized
  band-cross triggers, rolling order-flow confirmation, a σ-floor guard, and a
  `searchsorted`-based time-stop. One price per tick ⇒ stop-vs-target ordering is
  unambiguous (no intrabar assumption).
- **Two books, regime-routed:** mean-reversion (fade) and continuation (breakout), run as
  an ensemble routed by a regime classifier (variance-ratio / autocorrelation / efficiency-
  ratio, each with a neutral abstention band).
- **Contract roll handling:** front-month selected per session by volume/OI; calendar
  spreads excluded.

### 2. Memory-bounded streaming backtester

The full multi-month dataset is **13.6 GB across 128 daily files**; the target machine has
**16 GB RAM**. A naive `collect()` swaps and never finishes. The engine instead:

- processes **one session at a time** (file ≈ session for daily exchange files), holding
  only the current session's ticks plus a rolling window of lightweight prior-session
  *volume profiles* (not raw ticks);
- uses a **carryover buffer** to stitch sessions that span a file boundary (e.g. the globex
  anchor);
- was **parity-tested against the in-memory path to the dollar** (148/148 fade trades,
  285/285 breakout trades, net P&L matching to 5 decimals) before being trusted.

Peak memory is bounded to ~one session regardless of total dataset size.

### 3. ES options dealer-gamma pipeline (`gamma_regime.py`)

The core data-engineering effort: turning raw Databento `GLBX.MDP3` exchange data into a
daily dealer-gamma regime signal.

- **Black-76 implied-vol inversion** (options on futures) via bisection — recovers input
  vol to ~1e-15 in round-trip tests; analytic gamma matches finite-difference to ~1e-6.
- **Dealer GEX:** Σ signed( Γ · OI · multiplier · F² · 0.01 ), aggregated to a daily net
  gamma exposure and normalized to a rolling-median regime score.
- **No look-ahead by construction:** the regime label for day *D* is built only from open
  interest known by *D−1* (verified by a self-test asserting `lag=1[D] == lag=0[D−1]`).

### 4. The raw-feed data engineering (the part most pipelines get wrong)

Constructing dealer gamma correctly requires the *near-dated* options that carry essentially
all the intraday gamma. Getting them out of the raw feed surfaced a sequence of real,
non-obvious bugs — each of which would silently corrupt the signal while producing
plausible-looking output:

- **`ES.OPT` parent symbology returns only the quarterly options** — it silently omits the
  weekly, daily, and end-of-month families (EW, EW1–4, E1A–E5D) that hold the near-dated
  gamma. **Fix:** discover the universe from `ALL_SYMBOLS` definition snapshots and filter
  to ES options on futures (264,244 symbols across all 25 families recovered, vs ~4,600
  quarterly-only).
- **`instrument_id` recycles across days** — joining option stats to definitions on a
  recycled integer id silently mismatches instruments. **Fix:** join on raw symbol / build
  same-day id→symbol maps.
- **`map_symbols` returns `None` on the `statistics` schema** — so the obvious symbol-based
  filter matches *zero* rows while the data is all present. **Fix:** resolve each day's
  ids from that day's *definition* schema (where symbols do resolve) and label the stats by
  instrument id.
- **`ALL_SYMBOLS` statistics ≈ 550 M records/month** — too large to stream; a monolithic
  request times out / OOMs. **Fix:** daily-chunked fetch with resumable per-day part-files,
  a heartbeat + ETA, and keep-only-needed stat types — bounded memory, killable/resumable.

The validated data layer: a clean chain with **minimum DTE = 0** and tens of thousands of
≤2-DTE option-rows — i.e. the 0-DTE/weekly gamma is actually in the signal, which is the
whole point and the thing the naive pipeline silently lacks.

### 5. Validation & analysis harness

A set of focused, self-tested analysis tools — each holds its result to a strict,
confound-controlled, cost-aware bar:

- **`gamma_predicts_vol.py`** — does the regime predict realized vol, *after* controlling
  for vol persistence (partial Spearman | yesterday's RV)?
- **`validate_gamma_vol.py`** — side-by-side reproduction across instruments and independent
  time windows.
- **`realized_vs_implied.py`** — is the effect already in option prices? Partial correlation
  of realized vs the gamma signal *controlling for the market's own implied forecast*.
- **`forecast_error_test.py`** — the strict arbiter: does gamma predict the implied→realized
  forecast error beyond free persistence? (Verdict gated on the strict bar, not the gross
  correlation.)
- **`vrp_short_vol_test.py`** — variance-risk-premium / short-vol economics with convex
  (variance-based) P&L, full-session realized vol (overnight tail included), and an explicit
  flag when a window contained *no* vol spike (smooth curve = survivorship, not safety).
- **`trend_basket.py`** — diversified time-series momentum on free daily ETF data, with an
  out-of-sample split and the decisive "does the timing beat buy-and-hold?" test.

---

## Selected findings (with the discipline that produced them)

### Dealer gamma is a real, reproducible volatility predictor — but not a trade

Short-gamma days (negative net GEX) showed **~60% higher realized vol** than long-gamma
days. The effect:

- is **monotonic** across regime buckets and significant by Kruskal-Wallis (p < 0.001);
- **reproduces** across two instruments (MES/MNES, MNQ) and two **independent** six-month
  windows;
- is **stronger on ES than on NQ** — exactly as expected for an *ES* dealer-gamma signal
  (the correct underlying), which is corroborating rather than coincidental;
- **survives a persistence control** (partial Spearman ≈ −0.18 to −0.27, p ≈ 0.007–0.05
  after removing yesterday's realized vol).

So the signal carries genuine information. **But** the decisive trading test — does it
predict realized vol *beyond the option market's own implied forecast*, after controlling
for free persistence — **fails**: the forecast-error partial correlation **flips sign
across windows** (+0.24 / −0.14 / −0.17) and passes the strict bar in **0 of 3** windows.
The effect is already priced into options. **Conclusion: real signal, no vol alpha** — but
a validated **risk dial** (see below).

### The variance risk premium: real, thin, and tail-dominated

Selling ES variance (sell implied, pay realized) was profitable on a *majority* of days
(premium positive ~62–67% of sessions on the S&P) with an attractive-looking Sharpe
(+0.7 to +1.4). The honest accounting:

- a **single worst day erased 74–134 days of carry**; max drawdown ran 99–259 days of carry
  — *in windows that contained no real vol spike*;
- the premium was **negative on NQ** in the same period (the "structural edge" inverted by
  instrument);
- in a spike scenario the **statistical premium stays positive while the economic P&L goes
  negative** — IV > RV on 97% of days, yet the convex tail makes selling it a loser.

This is the canonical short-vol trap, quantified on real data: positive carry, violently
negative skew, and a tail that isn't even in the calm sample.

**Where the project ties together:** in all three windows, the short-vol losses concentrated
on — and the single worst day landed on — **short-gamma (+1) days**. The gamma signal,
useless as a directional or vol *trade*, is a genuine **defensive dial**: the days it flags
are empirically when a short-premium book is most exposed.

### Time-series momentum: a real premium that didn't beat the benchmark here

Diversified trend-following on a 12-ETF cross-asset basket (≈17 years, free daily data)
produced a positive standalone Sharpe (+0.57 OOS) — but **a negative "timing edge"**: it
*underperformed* a simple vol-targeted buy-and-hold of the same basket (timing edge −0.27
OOS). The honest read: the test window (a historic 2009–2021 everything-bull-market) is
structurally the worst case for trend vs holding, *and* "it would look better in a different
period" is not a tradable position. Verdict: no demonstrated edge over the naive benchmark
in the data available.

---

## What this project demonstrates

| Capability | Evidence in this project |
|---|---|
| **Raw market-data engineering** | DBN exchange feeds, CME options symbology, instrument-id recycling, schema-specific `map_symbols` failures, 550 M-row resumable chunked fetch |
| **Systems / performance engineering** | Memory-bounded streaming backtester (13.6 GB on 16 GB), carryover-buffer session stitching, parity-tested to the dollar |
| **Derivatives modeling** | Black-76 IV inversion & analytic greeks, dealer GEX construction, no-look-ahead lagging |
| **Statistical rigor** | OOS & independent-window validation, partial-correlation confound controls, Kruskal-Wallis, rank-based methods, refusal to p-hack or cherry-pick windows |
| **Trading-economics judgment** | Transaction-cost modeling, benchmark-relative evaluation, convex/variance P&L and tail analysis, market-efficiency reasoning |
| **Research integrity** | Six hypotheses tested, five rejected, conclusions acted on rather than rationalized; verdicts gated on the *strict* test, not the flattering one |

---

## Tech stack

`Python` · `polars` · `numpy` · `pandas` · `scipy` · `Databento` (`GLBX.MDP3`) ·
`yfinance` (free daily data) · vectorized numpy execution engine · streaming /
out-of-core data processing

---

## Repository map

```
mnq_vwap_band_strategy.py   intraday strategy + tick engine + memory-bounded streaming backtester
gamma_regime.py             ES options → dealer-gamma regime (Black-76 IV, GEX, lagged labels)
gamma_predicts_vol.py       gamma → realized-vol test (persistence-controlled)
validate_gamma_vol.py       cross-instrument / cross-window reproduction harness
realized_vs_implied.py      is the gamma effect already in option prices? (implied-controlled)
forecast_error_test.py      strict arbiter: edge beyond implied + free persistence?
vrp_short_vol_test.py       variance-risk-premium economics + tail + gamma risk dial
trend_basket.py             diversified time-series momentum vs buy-and-hold (free daily data)
```

---

## How to run

### Setup

```bash
pip install -r requirements.txt
```

### Verify the engine with no data and no network (start here)

These run in seconds and validate the core math and logic — useful for a quick read of the
code's correctness before any data is involved:

```bash
python gamma_regime.py --selftest        # Black-76 IV inversion, GEX, no-look-ahead, chain join
python mnq_vwap_band_strategy.py --demo   # strategy on synthetic Databento-schema ticks
python trend_basket.py --synthetic        # trend engine on data with KNOWN embedded trends
```

### Full pipeline (requires data)

**1. Fetch + build the dealer-gamma regime table.** Needs a Databento API key
(`DATABENTO_API_KEY`) and a `GLBX.MDP3` subscription. Resumable; writes to `./gamma_cache/`:

```bash
python gamma_regime.py --fetch 2026-01-01 2026-06-01
# rebuild the regime table from cache without re-fetching:
python gamma_regime.py --rebuild 2026-01-01 2026-06-01
```

**2. Backtest the intraday strategy.** Auto-streams large folders (>2 GB / many files);
`--save-trades` writes per-book trade ledgers:

```bash
python mnq_vwap_band_strategy.py --data /path/to/mnq_files --mode both \
    --regime-source gamma --gamma-gate-path ./gamma_cache/es_gamma_regime.parquet --save-trades
```

**3. Run the research / validation tools.** Each dataset argument is
`LABEL:INSTRUMENT_DIR:GAMMA_CACHE_DIR`:

```bash
python gamma_predicts_vol.py /path/to/mes_files
python validate_gamma_vol.py "MES:/path/to/mes_files" "MNQ:/path/to/mnq_files"
python realized_vs_implied.py "MES:/path/to/mes_files:./gamma_cache"
python forecast_error_test.py "MES:/path/to/mes_files:./gamma_cache"
python vrp_short_vol_test.py  "MES:/path/to/mes_files:./gamma_cache"
```

### Trend-following (free data — no Databento needed)

```bash
python trend_basket.py        # downloads a 12-ETF basket via yfinance, caches to disk
```

> See `WHAT_IS_DEALER_GAMMA.md` for a plain-language explanation of the gamma signal these
> tools are built around.

---

## Honest closing note

The headline result of this project is a stack of rigorously-established **negative**
results, plus one real signal that turned out to be a risk input rather than a trade. I
consider that a successful outcome: every conclusion is trustworthy *because* the
infrastructure was built carefully enough that the negatives can't be blamed on bugs,
look-ahead, or wishful accounting. The markets repeatedly demonstrated that retail-accessible
standalone alpha is hard — and this project demonstrates the engineering and statistical
discipline to know that for real, rather than to assume it in either direction.
