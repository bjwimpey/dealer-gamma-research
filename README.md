# Dealer Gamma Regime Research

Empirical tests of whether dealer gamma exposure (GEX) predicts realized
volatility in index futures, and whether that relationship is tradable beyond
its use as a risk input.

Code developed by Bradley J. Wimpey with AI-assisted drafting and implementation under his direction. He is responsible for the research design, methodology, results, and all claims.

## Findings

- Dealer gamma reliably predicts **realized volatility regime**, the sign and
  magnitude of the effect reproduced across samples, instruments, and periods.
- Short-gamma regimes carry materially higher subsequent volatility. The
  practical use is **position sizing and stop width**, not directional entries.
- Directional strategies conditioned on gamma did not survive null controls
  (matched-random placebos) and fresh-period replication.

See `docs/dealer_gamma_research_writeup.md` for the full methodology and results,
and `docs/WHAT_IS_DEALER_GAMMA.md` for a concept primer.

## Layout

```
src/
  common.py                  shared data loading, session structure, bar construction
  gamma_regime.py            gamma regime classifier
  gamma_predicts_vol.py      gamma -> realized volatility test
  validate_gamma_vol.py      validation of the gamma-volatility relationship
  realized_vs_implied.py     volatility risk premium check
  vrp_short_vol_test.py      short-volatility test under gamma regimes
  reference_validation.py    reference harness and volume-profile checks
  databento_to_ohlcv.py      raw Databento trades -> OHLCV bars
docs/                        writeup and concept primer
```

## Setup

```
pip install -r requirements.txt
```

## Data

Market data is **not included**. Trades are Databento MDP3 (`GLBX.MDP3`) CSV
exports, one day per file. Obtain them under your own Databento subscription.
Place them in a directory of your choice and pass it to the scripts.

Scripts accept a `LABEL:DATADIR[:GAMMAPARQUET]` token per dataset, for example:

```
python src/validate_gamma_vol.py MNQ:/path/to/mnq_days MES:/path/to/mes_days
```

Output directory for figures defaults to the current directory; override with
`GAMMA_OUT_DIR=/path/to/out`.

## Notes

- Front-month selection excludes calendar spreads (symbols containing `-`).
- Session timestamps are converted to America/New_York before any session logic.
- Gamma inputs are expected as parquet produced by `gamma_regime.py`.

## License

Research code, shared for reference. Not investment advice.
