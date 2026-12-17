"""
ES options dealer-gamma regime  ->  daily gate for the fade / breakout books.

WHAT THIS DOES
  Estimates, per trading day, whether index-options dealer positioning is
  vol-SUPPRESSING (net long gamma -> mean-reverting tape -> run the FADE book)
  or vol-AMPLIFYING (net short gamma -> trending tape -> run the BREAKOUT book),
  and emits a daily label your tick engine can use as the regime gate instead of
  (or alongside) the price-based variance-ratio classifier.

PIPELINE
  1. fetch_es_options()      DISCOVER-THEN-SCOPE pull from GLBX.MDP3:
                             (A) periodic ALL_SYMBOLS `definition` snapshots, filtered to
                                 options-on-futures ('OOF') on ES outright futures -> option
                                 universe across ALL families (quarterly/serial/weekly/daily);
                             (B) ES.FUT statistics (settle + OI) for the front-month pick;
                             (C) `statistics` scoped to ONLY the discovered near-DTE symbols
                                 (never ALL_SYMBOLS -- that's ~550M records/month).
  2. build_daily_chain()     one row per (date, FRONT-future near-DTE option): F, K, T, right,
                             OI, settle, multiplier. Front future = max-OI outright (roll-proof);
                             keep options whose underlying IS the front future, DTE <= max_dte.
  3. implied_vol_black76()   invert IV from each option's settlement price (bisection).
  4. dealer_gex_by_day()     per-contract Black-76 gamma -> signed dealer gamma -> daily
                             net GEX ($ per 1% move).
  5. gex_regime_table()      map daily net GEX to a label (+1 trend / -1 balanced / 0).
  6. load_gate()             tiny helper the strategy calls -> {session_date: regime_int}.

Only step 1 needs the `databento` package + network. Everything else is numpy/pandas
and is unit-tested on synthetic options in __main__ (run:  python gamma_regime.py --selftest).
NOTE: `ES.OPT` parent symbology returns ONLY the quarterly options -- it silently omits the
weeklies/dailies/EOM that carry essentially all the near-dated gamma. Hence ALL_SYMBOLS + filter.

MODEL NOTE  These are options on FUTURES -> Black-76:
  d1 = [ln(F/K) + 0.5*sigma^2*T] / (sigma*sqrt(T)),   d2 = d1 - sigma*sqrt(T)
  call = e^{-rT}[F*N(d1) - K*N(d2)],  put = e^{-rT}[K*N(-d2) - F*N(-d1)]
  gamma = e^{-rT} * phi(d1) / (F*sigma*sqrt(T))        (per 1 pt of F, per contract)

SIGN CONVENTION (the crux -- you MUST validate this on your own tape)
  Default assumes dealers are LONG calls / SHORT puts (the common retail-GEX
  convention).  Net positive GEX  -> dealers buy dips / sell rips -> mean-revert -> FADE.
  Net negative GEX  -> dealers chase -> trend -> BREAKOUT.
  If, in YOUR data, positive-GEX days do not actually mean-revert, flip
  cfg.dealer_long_calls -- this assumption is where the edge lives, not in the plumbing.
"""
from __future__ import annotations
import os
import sys
import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.special import ndtr            # fast vectorized standard-normal CDF

SQRT_2PI = math.sqrt(2.0 * math.pi)
YEAR_SECS = 365.0 * 24.0 * 3600.0


def _save_df(df: pd.DataFrame, path_noext: str, index: bool = False) -> str:
    """Write parquet if an engine is available, else CSV. Returns the path actually written."""
    try:
        df.to_parquet(path_noext + ".parquet", index=index)
        return path_noext + ".parquet"
    except Exception:
        df.to_csv(path_noext + ".csv", index=index)
        return path_noext + ".csv"


def _read_df(path_noext: str, index_col=None) -> pd.DataFrame:
    """Read whichever of parquet/csv exists for a given base path."""
    if os.path.exists(path_noext + ".parquet"):
        return pd.read_parquet(path_noext + ".parquet")
    return pd.read_csv(path_noext + ".csv", index_col=index_col)


# ==============================================================================
# Config
# ==============================================================================
@dataclass
class GammaConfig:
    dataset: str = "GLBX.MDP3"
    fut_parent: str = "ES.FUT"            # parent symbol: all ES futures (settle + OI for front-month pick)
    rate: float = 0.04                    # annualized risk-free (cont. comp.)
    multiplier: float = 50.0              # ES options $ per index point
    # expiry universe (calendar days to expiry): FRONT-future options with min_dte <= dte <= max_dte
    min_dte: int = 0                      # set 1 to drop same-day (0DTE) if you want
    max_dte: int = 60                     # near-DTE bound; captures weeklies/dailies/EOM + near front quarterly
    # dealer sign convention (see header). True = dealers long calls / short puts.
    dealer_long_calls: bool = True
    # regime thresholds on the normalized GEX score
    gex_window: int = 20                  # rolling window (days) to scale |net GEX|
    band: float = 0.30                    # |score| < band -> neutral; sign decides trend/balanced
    lag_days: int = 1                     # gate day D from OI known by D-lag (>=1 => no lookahead)
    # fetch (discover-then-scope): definitions via periodic ALL_SYMBOLS snapshots, statistics scoped to symbols
    fetch_chunk: str = "monthly"          # statistics pulled in 'monthly'|'weekly'|'daily' chunks
    def_snapshot_days: int = 7            # cadence of ALL_SYMBOLS definition snapshots (7 = weekly)
    symbol_batch: int = 1500              # max raw symbols per scoped statistics request (per-request cap)
    opt_stats_chunk: str = "daily"        # Phase C sub-chunk granularity (daily keeps to_df memory bounded)
    cache_dir: str = "./gamma_cache"


# ==============================================================================
# Black-76 (options on futures)
# ==============================================================================
def _phi(x):
    return np.exp(-0.5 * x * x) / SQRT_2PI


def black76_price(F, K, T, sigma, r, is_call):
    F = np.asarray(F, float); K = np.asarray(K, float)
    T = np.maximum(np.asarray(T, float), 1e-9)
    sigma = np.maximum(np.asarray(sigma, float), 1e-9)
    is_call = np.asarray(is_call, bool)
    srt = sigma * np.sqrt(T)
    d1 = (np.log(F / K) + 0.5 * sigma * sigma * T) / srt
    d2 = d1 - srt
    disc = np.exp(-r * T)
    call = disc * (F * ndtr(d1) - K * ndtr(d2))
    put = disc * (K * ndtr(-d2) - F * ndtr(-d1))
    return np.where(is_call, call, put)


def black76_vega(F, K, T, sigma, r):
    F = np.asarray(F, float); K = np.asarray(K, float)
    T = np.maximum(np.asarray(T, float), 1e-9)
    sigma = np.maximum(np.asarray(sigma, float), 1e-9)
    srt = sigma * np.sqrt(T)
    d1 = (np.log(F / K) + 0.5 * sigma * sigma * T) / srt
    return np.exp(-r * T) * F * _phi(d1) * np.sqrt(T)


def black76_gamma(F, K, T, sigma, r):
    """d2(price)/dF2 per contract, in price units per 1 point of F."""
    F = np.asarray(F, float); K = np.asarray(K, float)
    T = np.maximum(np.asarray(T, float), 1e-9)
    sigma = np.maximum(np.asarray(sigma, float), 1e-9)
    srt = sigma * np.sqrt(T)
    d1 = (np.log(F / K) + 0.5 * sigma * sigma * T) / srt
    return np.exp(-r * T) * _phi(d1) / (F * srt)


def implied_vol_black76(price, F, K, T, r, is_call, lo=1e-4, hi=5.0, iters=80):
    """Vectorized bisection. Black-76 price is monotincreasing in sigma, so bisection is
    bullet-proof (no Newton wing blow-ups). Returns NaN where price <= intrinsic / invalid;
    those are deep wings with ~0 gamma and are simply dropped downstream."""
    price = np.asarray(price, float)
    F = np.asarray(F, float); K = np.asarray(K, float)
    T = np.maximum(np.asarray(T, float), 1e-9)
    is_call = np.asarray(is_call, bool)
    lo_a = np.full(price.shape, lo, float)
    hi_a = np.full(price.shape, hi, float)
    for _ in range(iters):
        mid = 0.5 * (lo_a + hi_a)
        pm = black76_price(F, K, T, mid, r, is_call)
        hi_a = np.where(pm > price, mid, hi_a)      # too expensive -> sigma is lower
        lo_a = np.where(pm <= price, mid, lo_a)      # too cheap -> sigma is higher
    sigma = 0.5 * (lo_a + hi_a)
    disc = np.exp(-r * T)
    intrinsic = np.where(is_call, np.maximum(F - K, 0.0), np.maximum(K - F, 0.0)) * disc
    bad = (~np.isfinite(price)) | (price <= 0) | (price <= intrinsic + 1e-9)
    return np.where(bad, np.nan, sigma)


# ==============================================================================
# Dealer GEX and daily regime
# ==============================================================================
def dealer_gex_by_day(chain: pd.DataFrame, cfg: GammaConfig) -> pd.Series:
    """chain columns required: date, F, K, T, is_call, oi, iv, multiplier.
    Returns Series indexed by date: net dealer GEX in $ per 1% move."""
    g = black76_gamma(chain["F"].values, chain["K"].values, chain["T"].values,
                      chain["iv"].values, cfg.rate)
    # $ gamma per 1% move, per strike:  gamma * OI * mult * F^2 * 0.01
    dollar_gamma = g * chain["oi"].values * chain["multiplier"].values * (chain["F"].values ** 2) * 0.01
    sign = np.where(chain["is_call"].values, 1.0, -1.0)      # dealers long calls / short puts
    if not cfg.dealer_long_calls:
        sign = -sign
    out = chain.assign(gex=dollar_gamma * sign).dropna(subset=["iv"])
    return out.groupby("date")["gex"].sum().rename("net_gex").sort_index()


def gex_regime_table(net_gex: pd.Series, cfg: GammaConfig) -> pd.DataFrame:
    """Map daily net GEX -> regime label.
       score = net_gex / rolling_median(|net_gex|)   (sign preserved; the 'gamma flip' is at 0)
       score >= +band -> balanced (FADE)  -> label -1
       score <= -band -> trend    (BREAKOUT) -> label +1
       else                       -> neutral  -> label  0
    Labels match the tick engine: +1 trend (breakout live), -1 balanced (fade live), 0 off.
    The signal is shifted by cfg.lag_days so day D is gated by OI known at D-lag (no lookahead)."""
    s = net_gex.sort_index().shift(cfg.lag_days).astype(float)     # lag => actionable, no lookahead
    scale = s.abs().rolling(cfg.gex_window, min_periods=5).median().replace(0.0, np.nan)
    score = s / scale
    label = pd.Series(0, index=s.index, dtype=int)
    label[score >= cfg.band] = -1
    label[score <= -cfg.band] = 1
    return pd.DataFrame({"net_gex": s, "score": score, "regime": label})


def gamma_flip_level(chain_day: pd.DataFrame, cfg: GammaConfig, span=0.05, n=81):
    """OPTIONAL intraday companion: the hypothetical F at which net GEX crosses zero,
    holding this day's OI/IV/T fixed and shifting only spot. Returns (flip_F or NaN, grid_df).
    Use this with the LIVE future intraday: above flip ~ long-gamma side, below ~ short-gamma."""
    F0 = float(chain_day["F"].iloc[0])
    grid = F0 * (1.0 + np.linspace(-span, span, n))
    K = chain_day["K"].values; T = chain_day["T"].values
    iv = chain_day["iv"].values; oi = chain_day["oi"].values
    mult = chain_day["multiplier"].values
    sign = np.where(chain_day["is_call"].values, 1.0, -1.0)
    if not cfg.dealer_long_calls:
        sign = -sign
    ok = np.isfinite(iv)
    net = np.empty(n)
    for i, Fg in enumerate(grid):
        g = black76_gamma(Fg, K[ok], T[ok], iv[ok], cfg.rate)
        net[i] = np.nansum(g * oi[ok] * mult[ok] * (Fg ** 2) * 0.01 * sign[ok])
    flip = np.nan
    sgn = np.sign(net)
    cross = np.where(np.diff(sgn) != 0)[0]
    if len(cross):
        j = cross[len(cross) // 2]                      # zero-crossing nearest the middle
        x0, x1, y0, y1 = grid[j], grid[j + 1], net[j], net[j + 1]
        flip = x0 - y0 * (x1 - x0) / (y1 - y0)
    return flip, pd.DataFrame({"F": grid, "net_gex": net})


# ==============================================================================
# Databento fetch + cache  (needs `databento` + network; not run in self-test)
# ==============================================================================
def _date_chunks(start, end, freq):
    step = {"daily": pd.DateOffset(days=1), "weekly": pd.DateOffset(weeks=1)}.get(freq, pd.DateOffset(months=1))
    cur, e = pd.Timestamp(start), pd.Timestamp(end)
    out = []
    while cur < e:
        nxt = min(cur + step, e)
        out.append((cur.strftime("%Y-%m-%d"), nxt.strftime("%Y-%m-%d")))   # [cur, nxt) end-exclusive
        cur = nxt
    return out


def _snapshot_dates(start, end, every_days):
    cur, e = pd.Timestamp(start), pd.Timestamp(end)
    out = []
    while cur < e:
        out.append(cur.strftime("%Y-%m-%d"))
        cur += pd.Timedelta(days=every_days)
    return out


def _cache_exists(cfg: GammaConfig, tag: str) -> bool:
    base = os.path.join(cfg.cache_dir, tag)
    return os.path.exists(base + ".parquet") or os.path.exists(base + ".csv")


def _clean_es_options(df: pd.DataFrame, sym_col: str = "symbol") -> pd.DataFrame:
    """Keep only well-formed ES *option* rows. Drops strategy/spread instruments
    (instrument_class 'T', 'UD:'-style raw symbols) and non-ES products. Robust to a missing
    `security_type` column -- relies on instrument_class, symbol shape, and ES underlying/asset."""
    if not len(df):
        return df
    sym = df[sym_col].astype(str)
    is_cp = df["instrument_class"].astype(str).isin(["C", "P"])
    clean_shape = sym.str.match(r"^[A-Z0-9]+ [CP]\d+(\.\d+)?$", na=False)   # e.g. 'ESM6 C5800', 'E3AM6 P5750'
    und = df["underlying"].astype(str) if "underlying" in df.columns else pd.Series("", index=df.index)
    es_und = und.str.match(r"^ES[FGHJKMNQUVXZ]\d{1,2}$", na=False)          # underlying is an ES future
    asset = df["asset"].astype(str) if "asset" in df.columns else pd.Series("", index=df.index)
    es_asset = asset.str.match(r"^(ES|EW|EW[1-5]|E[1-5][A-E])$", na=False)  # ES family root
    return df[is_cp & clean_shape & (es_und | es_asset)]


def fetch_es_options(start: str, end: str, cfg: GammaConfig):
    """DISCOVER-THEN-SCOPE pull from GLBX.MDP3 (needs `databento` + network).

    Phase A (discover): periodic ALL_SYMBOLS `definition` snapshots -> _clean_es_options ->
      the ES option universe across ALL families (ES quarterly, EW EOM, EW1-4 Friday, E#A-E#D
      weekly/daily), which a single parent symbol silently omits.
    Phase B (futures): ES.FUT `statistics` (settle + OI) for the front-month pick.
    Phase C (scope): per chunk, request `statistics` for ONLY the discovered near-DTE symbols,
      batched under the per-request cap, each batch fault-tolerant -- never ALL_SYMBOLS.

    Each phase is cached; a re-run loads completed phases and only fetches what's missing.
    Returns (defs_df, ostats_df, fstats_df). Requires env DATABENTO_API_KEY (or key=... to db.Historical)."""
    import databento as db
    os.makedirs(cfg.cache_dir, exist_ok=True)
    client = db.Historical()

    # ---- Phase A: discover option universe (load+clean cache if present, else snapshot-pull) ----
    if _cache_exists(cfg, "es_opt_definition"):
        defs_df = _clean_es_options(_read_df(os.path.join(cfg.cache_dir, "es_opt_definition")))
        print(f"  [discover] cached universe cleaned -> {len(defs_df):,} ES option symbols")
    else:
        snaps = []
        for snap in _snapshot_dates(start, end, cfg.def_snapshot_days):
            nxt = (pd.Timestamp(snap) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
            df = client.timeseries.get_range(
                dataset=cfg.dataset, schema="definition", symbols="ALL_SYMBOLS",
                start=snap, end=nxt,
            ).to_df(map_symbols=True)
            if not len(df):
                continue
            scol = "raw_symbol" if "raw_symbol" in df.columns else "symbol"
            cols = [scol, "underlying", "asset", "instrument_class", "strike_price", "expiration"]
            df = df[[c for c in cols if c in df.columns]].rename(columns={scol: "symbol"})
            keep = _clean_es_options(df)
            snaps.append(keep)
            print(f"  [discover] {snap}: {len(keep):,} ES options (of {len(df):,} defs)")
        defs_df = (pd.concat(snaps, ignore_index=True).drop_duplicates("symbol")
                   if snaps else pd.DataFrame())
    _save_df(defs_df, os.path.join(cfg.cache_dir, "es_opt_definition"))
    print(f"  [discover] option universe: {len(defs_df):,} unique ES option symbols")

    # ---- Phase B: ES.FUT statistics (settle + OI) for the front-month pick ----
    if _cache_exists(cfg, "es_fut_statistics"):
        fstats_df = _read_df(os.path.join(cfg.cache_dir, "es_fut_statistics"))
        print(f"  [fut-stats] cached -> {len(fstats_df):,} records")
    else:
        fparts = []
        for cs, ce in _date_chunks(start, end, cfg.fetch_chunk):
            df = client.timeseries.get_range(
                dataset=cfg.dataset, schema="statistics", stype_in="parent",
                symbols=[cfg.fut_parent], start=cs, end=ce,
            ).to_df(map_symbols=True)
            if len(df):
                fparts.append(df)
            print(f"  [fut-stats] {cs}..{ce}: {len(df):,} records")
        fstats_df = pd.concat(fparts, ignore_index=True) if fparts else pd.DataFrame()
        _save_df(fstats_df, os.path.join(cfg.cache_dir, "es_fut_statistics"))

    # ---- Phase C: ALL_SYMBOLS statistics in DAILY sub-chunks, joined to defs by instrument_id ----
    # map_symbols returns None on the statistics schema, so we cannot filter stats by symbol. Instead,
    # for each day pull that day's ALL_SYMBOLS *definition* (where symbol resolution works), build an
    # instrument_id -> symbol map for the ES options, and filter/label the stats by ID. Same-day, so
    # instrument_id recycling cannot bite. Daily sub-chunks bound to_df memory; each day is a
    # part-file => RESUMABLE + live progress. Only stat_types 3 (settle) and 9 (OI) are kept.
    if _cache_exists(cfg, "es_opt_statistics"):
        ostats_df = _read_df(os.path.join(cfg.cache_dir, "es_opt_statistics"))
        print(f"  [opt-stats] cached -> {len(ostats_df):,} records")
        return defs_df, ostats_df, fstats_df

    import time
    from databento.common.error import BentoError
    partdir = os.path.join(cfg.cache_dir, "opt_stats_parts")
    os.makedirs(partdir, exist_ok=True)
    days = _date_chunks(start, end, cfg.opt_stats_chunk)
    empty_cols = ["ts_event", "symbol", "stat_type", "price", "quantity"]
    t0, pulled = time.time(), 0
    for k, (cs, ce) in enumerate(days):
        pb = os.path.join(partdir, f"opt_{cs}")
        if os.path.exists(pb + ".parquet") or os.path.exists(pb + ".csv"):
            continue                                        # RESUME: this day already pulled
        try:
            ddf = client.timeseries.get_range(             # same-day definitions: id -> symbol
                dataset=cfg.dataset, schema="definition", symbols="ALL_SYMBOLS",
                start=cs, end=ce,
            ).to_df(map_symbols=True)
            if len(ddf):
                scol = "raw_symbol" if "raw_symbol" in ddf.columns else "symbol"
                ddf = ddf.rename(columns={scol: "symbol"})
                ddf = _clean_es_options(ddf)
            id2sym = dict(zip(ddf["instrument_id"], ddf["symbol"])) if len(ddf) else {}
            sdf = client.timeseries.get_range(             # same-day statistics (symbol is None here)
                dataset=cfg.dataset, schema="statistics", symbols="ALL_SYMBOLS",
                start=cs, end=ce,
            ).to_df(map_symbols=False)
        except BentoError as e:
            print(f"  [opt-stats] {cs}: FAILED ({type(e).__name__}) -- re-run to retry this day", flush=True)
            continue
        if len(sdf):
            sdf = sdf[sdf["stat_type"].isin([3, 9]) & sdf["instrument_id"].isin(id2sym)].copy()
            sdf["symbol"] = sdf["instrument_id"].map(id2sym)
        _save_df(sdf[empty_cols] if len(sdf) else pd.DataFrame(columns=empty_cols), pb)
        pulled += 1
        el = time.time() - t0
        remaining = sum(1 for d in days[k + 1:]
                        if not (os.path.exists(os.path.join(partdir, f"opt_{d[0]}.parquet"))
                                or os.path.exists(os.path.join(partdir, f"opt_{d[0]}.csv"))))
        print(f"  [opt-stats] {cs}: kept {len(sdf):,} (ids {len(id2sym):,}) | day {k + 1}/{len(days)} | "
              f"elapsed {el / 60:.1f}m | ~ETA {el / pulled * remaining / 60:.1f}m", flush=True)

    parts = []                                              # assemble all day part-files
    for cs, _ in days:
        pb = os.path.join(partdir, f"opt_{cs}")
        if os.path.exists(pb + ".parquet") or os.path.exists(pb + ".csv"):
            p = _read_df(pb)
            if len(p):
                parts.append(p)
    ostats_df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    _save_df(ostats_df, os.path.join(cfg.cache_dir, "es_opt_statistics"))
    print(f"  [opt-stats] assembled {len(ostats_df):,} records from {len(parts)} day-parts")
    return defs_df, ostats_df, fstats_df


def load_cached(cfg: GammaConfig):
    """Re-load the tidy caches written by fetch_es_options (no network)."""
    p = cfg.cache_dir
    return (_read_df(os.path.join(p, "es_opt_definition")),
            _read_df(os.path.join(p, "es_opt_statistics")),
            _read_df(os.path.join(p, "es_fut_statistics")))


def build_daily_chain(defs_df, ostats_df, fstats_df, cfg: GammaConfig) -> pd.DataFrame:
    """One row per (date, near-DTE ES option). Joins option OI/settle to definitions on raw
    `symbol` (recycling-proof). Each option's F is the settlement of ITS OWN underlying future
    that day (so weeklies/serials on the front quarterly are included); selection is by DTE
    (<= max_dte), which yields the front-future near-DTE chain since near-dated options are on
    the front. The `underlying` field is reliable here (discovery filtered to ES options).
    .to_df() float scaling assumed (prices in $, strike in points)."""
    et = lambda s: pd.to_datetime(s, utc=True).dt.tz_convert("America/New_York").dt.date
    if not len(ostats_df) or "ts_event" not in ostats_df.columns:
        raise ValueError("option statistics are empty (Phase C returned no records) -- the chain "
                         "cannot be built. Check the [opt-stats] log lines above.")
    d = _clean_es_options(defs_df).copy()                 # drop strategy/junk rows defensively
    d = d.drop_duplicates("symbol")
    d["is_call"] = d["instrument_class"].eq("C")
    d["K"] = d["strike_price"].astype(float)
    d["expiry"] = pd.to_datetime(d["expiration"], utc=True)
    d["underlying"] = d["underlying"].astype(str)
    keep = d[["symbol", "underlying", "is_call", "K", "expiry"]]

    o = ostats_df.copy()
    o["asof"] = pd.to_datetime(o["ts_event"], utc=True)
    o["date"] = et(o["ts_event"])
    settle = (o[o["stat_type"] == 3][["symbol", "asof", "date", "price"]]
              .rename(columns={"price": "opt_settle"}))
    oi = (o[o["stat_type"] == 9][["symbol", "date", "quantity"]]
          .rename(columns={"quantity": "oi"}))

    # each option's F = settlement of ITS OWN underlying future that day (weeklies/serials included).
    # select by DTE only -- 'front-future near-DTE' falls out because near-DTE options are on the front.
    f = fstats_df.copy()
    f["date"] = et(f["ts_event"])
    f = f[~f["symbol"].astype(str).str.contains("-", na=False)]        # drop calendar spreads
    fset = (f[f["stat_type"] == 3][["symbol", "date", "price"]]
            .rename(columns={"symbol": "underlying", "price": "F"})
            .drop_duplicates(["underlying", "date"]))

    chain = (settle.merge(oi, on=["symbol", "date"], how="inner")
                   .merge(keep, on="symbol", how="left")
                   .merge(fset, on=["underlying", "date"], how="left"))   # F via option's own underlying
    chain["T"] = (chain["expiry"] - chain["asof"]).dt.total_seconds() / YEAR_SECS
    dte = chain["T"] * 365.0
    chain = chain[(dte >= cfg.min_dte) & ((cfg.max_dte == 0) | (dte <= cfg.max_dte))]   # near-DTE
    chain["multiplier"] = cfg.multiplier
    out = chain.dropna(subset=["F", "K", "opt_settle", "oi", "T"]).reset_index(drop=True)
    # coverage guard: any day with option stats but no usable chain row is a silent drop -> shout
    gap = sorted(set(o["date"].unique()) - set(out["date"].unique()))
    if gap:
        print(f"  [warn] {len(gap)} day(s) had option stats but no usable front-future near-DTE "
              f"chain: {[str(x) for x in gap[:10]]}{' ...' if len(gap) > 10 else ''}")
    return out


def build_regime(start: str, end: str, cfg: GammaConfig | None = None, use_cache=False) -> pd.DataFrame:
    """End-to-end: (fetch or load cache) -> chain -> IV -> GEX -> daily regime table.
    Writes es_gamma_regime.parquet/.csv to cfg.cache_dir and returns the table."""
    cfg = cfg or GammaConfig()
    defs_df, ostats_df, fstats_df = (load_cached(cfg) if use_cache
                                     else fetch_es_options(start, end, cfg))
    chain = build_daily_chain(defs_df, ostats_df, fstats_df, cfg)
    chain["iv"] = implied_vol_black76(chain["opt_settle"].values, chain["F"].values,
                                      chain["K"].values, chain["T"].values, cfg.rate,
                                      chain["is_call"].values)
    net = dealer_gex_by_day(chain, cfg)
    table = gex_regime_table(net, cfg)
    os.makedirs(cfg.cache_dir, exist_ok=True)
    written = _save_df(table.reset_index().rename(columns={"index": "date"}),
                       os.path.join(cfg.cache_dir, "es_gamma_regime"), index=False)
    print(f"wrote regime table -> {written}")
    return table


def load_gate(path: str) -> dict:
    """Strategy-side helper: load the regime table -> {date: regime_int (+1/-1/0)}.
    Accepts the parquet or csv written by build_regime (columns: date, net_gex, score, regime).
    Plug into the tick engine (see the integration snippet in the project notes)."""
    base = path.rsplit(".", 1)[0]                 # tolerate either extension
    df = _read_df(base)
    # keys as ISO strings 'YYYY-MM-DD' to match the strategy's (string) session column
    dates = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    return {d: int(r) for d, r in zip(dates, df["regime"].astype(int).values)}


# ==============================================================================
# Self-test (synthetic options; validates IV / gamma / GEX / regime math)
# ==============================================================================
def _selftest():
    cfg = GammaConfig(lag_days=0)          # lag=0 here so the sign checks aren't time-shifted
    rng = np.random.default_rng(7)
    print("== Black-76 IV inversion ==")
    F = 5000.0
    K = np.arange(4600, 5401, 25.0)
    T = np.full_like(K, 20 / 365.0)
    true_iv = 0.18 + 0.00004 * (K - F) ** 2 / 1000.0       # mild smile
    is_call = K >= F
    px = black76_price(F, K, T, true_iv, cfg.rate, is_call)
    iv = implied_vol_black76(px, F, K, T, cfg.rate, is_call)
    atm = np.abs(K - F) <= 150
    err = np.nanmax(np.abs(iv[atm] - true_iv[atm]))
    print(f"  max ATM IV recovery error = {err:.2e}  (want < 1e-4)")
    assert err < 1e-4

    print("== gamma vs central finite difference ==")
    s = 0.20
    h = 1.0
    g_analytic = black76_gamma(F, K, T, s, cfg.rate)
    p_up = black76_price(F + h, K, T, s, cfg.rate, is_call)
    p_dn = black76_price(F - h, K, T, s, cfg.rate, is_call)
    p_0 = black76_price(F, K, T, s, cfg.rate, is_call)
    g_fd = (p_up - 2 * p_0 + p_dn) / (h * h)
    rel = np.max(np.abs(g_analytic - g_fd) / np.maximum(g_analytic, 1e-9))
    print(f"  max relative gamma error  = {rel:.2e}  (want < 1e-3)")
    assert rel < 1e-3

    print("== daily net GEX sign + regime labels ==")
    # 3 regimes: heavy call OI (long-gamma/balanced), heavy put OI (short-gamma/trend), mixed
    days = pd.bdate_range("2025-01-02", periods=30)
    rows = []
    for i, day in enumerate(days):
        phase = i % 3                                       # 0 call-heavy, 1 put-heavy, 2 mixed
        for k, t, iv_k in zip(K, T, true_iv):
            call_oi = rng.integers(50, 200) * (3 if phase == 0 else 1)
            put_oi = rng.integers(50, 200) * (3 if phase == 1 else 1)
            for cp, oi_v in ((True, call_oi), (False, put_oi)):
                rows.append((day.date(), F, k, float(t), cp, float(oi_v), float(iv_k), cfg.multiplier))
    chain = pd.DataFrame(rows, columns=["date", "F", "K", "T", "is_call", "oi", "iv", "multiplier"])
    net = dealer_gex_by_day(chain, cfg)
    table = gex_regime_table(net, cfg)
    # call-heavy days should score positive (balanced=-1); put-heavy negative (trend=+1)
    lab_by_phase = {p: [] for p in range(3)}
    for i, day in enumerate(days):
        lab_by_phase[i % 3].append(table.loc[day.date(), "regime"])
    frac_balanced_callheavy = np.mean([x == -1 for x in lab_by_phase[0][5:]])  # after window warms
    frac_trend_putheavy = np.mean([x == 1 for x in lab_by_phase[1][5:]])
    print(f"  call-heavy -> balanced(-1) frac = {frac_balanced_callheavy:.2f}")
    print(f"  put-heavy  -> trend(+1)    frac = {frac_trend_putheavy:.2f}")
    print(f"  regime mix = {table['regime'].value_counts().to_dict()}")
    assert frac_balanced_callheavy > 0.8 and frac_trend_putheavy > 0.8

    print("== gamma flip level ==")
    # construct a day with a put wall below spot and a call wall above -> a real flip near spot
    Tf = 10 / 365.0
    rows_f = []
    for k in np.arange(4700, 5301, 25.0):
        rows_f.append((days[0].date(), F, float(k), Tf, k >= F, 300.0, 0.18, cfg.multiplier))
    flip_day = pd.DataFrame(rows_f, columns=["date", "F", "K", "T", "is_call", "oi", "iv", "multiplier"])
    flip, grid = gamma_flip_level(flip_day, cfg)
    print(f"  flip F = {flip:.1f}  (spot {F:.0f}; grid net GEX "
          f"{grid['net_gex'].min():.2e}..{grid['net_gex'].max():.2e})")
    print("== no-lookahead lag shift ==")
    lag_tbl = gex_regime_table(net, GammaConfig(lag_days=1))
    nolag_tbl = gex_regime_table(net, GammaConfig(lag_days=0))
    # lag=1 net_gex on day D must equal lag=0 net_gex on the previous day
    a1 = lag_tbl["net_gex"].values[1:]
    a0 = nolag_tbl["net_gex"].values[:-1]
    ok = np.allclose(a1[np.isfinite(a1)], a0[np.isfinite(a1)])
    print(f"  lag=1[D] == lag=0[D-1] : {ok}")
    assert ok

    print("== _clean_es_options: drops T-class/UD: junk and non-ES products ==")
    junk = pd.DataFrame([
        ("ESM6 C5800", "C", "ESM6", "ES"), ("EW2Z5 C6860", "C", "ESZ5", "EW2"),
        ("E1AZ5 P6470", "P", "ESZ5", "E1A"), ("UD:T$: RR 3021495", "T", "", "XYZ"),
        ("ESM6 C5800", "T", "ESM6", "ES"), ("NQM6 C18000", "C", "NQM6", "NQ"),
    ], columns=["symbol", "instrument_class", "underlying", "asset"])
    kept = set(_clean_es_options(junk)["symbol"])
    print(f"  kept {len(kept)} of 6 (expect 3 ES options): {sorted(kept)}")
    assert kept == {"ESM6 C5800", "EW2Z5 C6860", "E1AZ5 P6470"}

    print("== build_daily_chain: families + front-future filter + roll ==")
    ccfg = GammaConfig(max_dte=60)
    Kg = np.arange(5750, 5851, 25.0)
    bdays = pd.bdate_range("2026-03-16", periods=10, tz="UTC") + pd.Timedelta(hours=20)
    near = pd.Timestamp("2026-04-17 20:00", tz="UTC")     # ~30 DTE, on the front quarterly
    far = pd.Timestamp("2026-09-18 20:00", tz="UTC")       # ~180 DTE, must be excluded by max_dte
    defs, ost, fst = [], [], []
    for di, day in enumerate(bdays):
        front = "ESM6" if di >= 5 else "ESH6"              # roll mid-sample
        for sym, oi_f in (("ESH6", 5 if di >= 5 else 900), ("ESM6", 900 if di >= 5 else 50),
                          ("ESU6", 30)):
            fst.append(dict(symbol=sym, stat_type=3, price=5800.0, quantity=0.0, ts_event=day))
            fst.append(dict(symbol=sym, stat_type=9, price=np.nan, quantity=float(oi_f), ts_event=day))
        fst.append(dict(symbol="ESM6-ESU6", stat_type=3, price=11.0, quantity=0.0, ts_event=day))  # spread
        for K in Kg:
            for cp in ("C", "P"):
                for fam in ("ES", "E3A", "E2D", "EW1"):    # one symbol per family, all FRONT + near-DTE
                    s = f"{fam}{front[2:]} {cp}{int(K)}"
                    defs.append(dict(symbol=s, instrument_class=cp, strike_price=float(K),
                                     expiration=near, underlying=front, ts_event=day))
                    px = float(black76_price(5800.0, K, (near - day).total_seconds() / YEAR_SECS,
                                             0.17, ccfg.rate, cp == "C"))
                    ost.append(dict(symbol=s, stat_type=3, price=px, quantity=0.0, ts_event=day))
                    ost.append(dict(symbol=s, stat_type=9, price=np.nan, quantity=200.0, ts_event=day))
                sb = f"ESU6 {cp}{int(K)}"                   # BACK-month (underlying ESU6) -> excluded
                defs.append(dict(symbol=sb, instrument_class=cp, strike_price=float(K),
                                 expiration=far, underlying="ESU6", ts_event=day))
                ost.append(dict(symbol=sb, stat_type=3, price=50.0, quantity=0.0, ts_event=day))
                ost.append(dict(symbol=sb, stat_type=9, price=np.nan, quantity=500.0, ts_event=day))
    ch = build_daily_chain(pd.DataFrame(defs), pd.DataFrame(ost), pd.DataFrame(fst), ccfg)
    fams_present = {fam: bool(ch["symbol"].str.match(rf"^{fam}[HM]6 ").any())
                    for fam in ("ES", "E3A", "E2D", "EW1")}
    print(f"  chain days: {ch['date'].nunique()}/10 | families kept: "
          f"{sorted(f for f, p in fams_present.items() if p)}")
    print(f"  back-month (ESU6) excluded: {bool((ch['underlying'] != 'ESU6').all())} | "
          f"near-DTE only (<=60): {bool((ch['T'] * 365 <= 60).all())} | "
          f"F==front settle: {bool((ch['F'] == 5800.0).all())}")
    assert ch["date"].nunique() == 10
    assert all(fams_present.values())                         # every family survived the join
    assert (ch["underlying"] != "ESU6").all()                 # back-month excluded
    assert (ch["T"] * 365 <= 60).all()                        # near-DTE only
    print("\nALL SELF-TESTS PASSED")


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        _selftest()
    elif "--rebuild" in sys.argv:
        # recompute the regime table from ALREADY-CACHED pulls (no network, no re-charge)
        # usage: python gamma_regime.py --rebuild START END
        pos = [a for a in sys.argv[1:] if not a.startswith("--")]
        start, end = pos[0], pos[1]
        tbl = build_regime(start, end, GammaConfig(), use_cache=True)
        print(tbl.tail(20))
    elif "--fetch" in sys.argv:
        # usage: python gamma_regime.py --fetch START END [--chunk monthly|weekly|daily] [--snapshot-days N]
        pos = [a for a in sys.argv[1:] if not a.startswith("--")]
        start, end = pos[0], pos[1]
        chunk = sys.argv[sys.argv.index("--chunk") + 1] if "--chunk" in sys.argv else "monthly"
        snap = int(sys.argv[sys.argv.index("--snapshot-days") + 1]) if "--snapshot-days" in sys.argv else 7
        cfg = GammaConfig(fetch_chunk=chunk, def_snapshot_days=snap)
        print(f"discover-then-scope fetch {start}..{end} | stats chunk={chunk} | "
              f"def snapshots every {snap}d ...")
        tbl = build_regime(start, end, cfg)
        print(tbl.tail(20))
    else:
        print(__doc__)
        print("Run self-tests:  python gamma_regime.py --selftest")
        print("Fetch + build :  python gamma_regime.py --fetch 2025-01-01 2026-01-01 [--snapshot-days 7]")
