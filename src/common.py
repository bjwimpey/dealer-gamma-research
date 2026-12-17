"""
common.py -- shared data loading and session-structure plumbing.

Extracted verbatim from the MNQ VWAP-band module so the dealer-gamma scripts
run without the strategy-specific signal and backtest code. Symbols are copied
from the original source (not retyped), including dataclass decorators.
"""
from __future__ import annotations
from dataclasses import dataclass
from datetime import timedelta
import argparse
import os
import numpy as np
import polars as pl


@dataclass(frozen=True)
class ContractSpec:
    symbol_root: str = "MNQ"
    tick_size: float = 0.25          # index points per tick
    tick_value: float = 0.50         # USD per tick per contract
    @property
    def point_value(self) -> float:  # USD per 1.0 index point per contract = 2.0
        return self.tick_value / self.tick_size


@dataclass
class StrategyConfig:
    # session / bars
    session_anchor: str = "rth"      # 'rth' (09:30 ET reset) or 'globex' (18:00 ET)
    rth_only: bool = True            # restrict trading to 09:30–16:00 ET
    bar_minutes: int = 2
    tz: str = "America/New_York"

    # regime / quality guards (points)
    min_sigma_pts: float = 1.0       # skip dead tape
    max_sigma_pts: float = 60.0      # skip runaway tape
    require_delta_confirm: bool = True

    # volume profile / HVNs
    profile_bin_pts: float = 1.0     # 4 ticks per price bin
    hvn_prominence_frac: float = 0.10
    hvn_min_sep_bins: int = 3
    lookback_sessions: int = 2       # prior completed sessions for reference levels

    # risk derived from HVNs (points / ticks)
    buffer_ticks: int = 4
    default_stop_pts: float = 12.0
    target_mode: str = "nearest_hvn"  # 'nearest_hvn' (toward VWAP) or 'vwap'
    rr_min: float = 1.1
    max_hold_bars: int = 30
    min_stop_sigma: float = 0.5       # floor on stop distance (in σ); nodes can't make it microscopic

    # breakout mode
    breakout_band: int = 1            # trigger band for breakout acceptance (1 or 2)
    require_trend_filter: bool = True # breakout needs VWAP slope + price on the trend side
    trend_slope_bars: int = 5         # bars used for the VWAP-slope check
    measured_move_sigma: float = 1.0  # fallback target distance (in σ) when no HVN ahead
    breakout_close_frac: float = 0.60 # breakout bar must close in this part of its range

    # regime filter (for routing an ensemble): Kaufman efficiency ratio over recent bars
    regime_filter: bool = False       # gate each mode to its favorable regime
    regime_bars: int = 10             # lookback for the efficiency ratio
    regime_er_trend: float = 0.35     # ER >= this => 'trend' (breakout); else 'balanced' (fade)

    # tick-level execution (fill at the signalling tick instead of bar close)
    exec_mode: str = "ticks"          # 'ticks' or 'bars'
    delta_window_ticks: int = 100     # rolling window for short-term order-flow delta
    vwap_slope_ticks: int = 200       # ticks for the VWAP-slope (breakout trend filter)
    max_hold_secs: float = 300.0      # time stop for tick execution

    # regime classifier (tick mode): 'vr' variance-ratio | 'acf' autocorr | 'er' efficiency-ratio
    regime_method: str = "vr"
    # regime SOURCE: 'price' (the vr/acf/er classifier above) or 'gamma' (ES dealer-gamma gate)
    regime_source: str = "price"
    gamma_gate_path: str = "./gamma_cache/es_gamma_regime.parquet"  # used when regime_source='gamma'
    flip_gate: bool = False           # negate gamma labels (+1<->-1): tests the dealer-sign convention
    regime_sample_secs: int = 10      # base sampling interval for the regime metric
    regime_window: int = 30           # rolling window (samples) for the metric
    vr_q: int = 4                     # variance-ratio aggregation horizon
    vr_hi: float = 1.15               # VR >= vr_hi => trend ; VR <= vr_lo => mean-revert
    vr_lo: float = 0.85
    acf_hi: float = 0.08              # lag-1 return autocorr thresholds
    acf_lo: float = -0.08

    # costs / sizing
    commission_per_side: float = 0.37
    slippage_ticks: float = 1.0
    qty: int = 1
    entry_fill: str = "next_open"     # 'next_open' or 'signal_close'


SPEC = ContractSpec()


def resolve_sources(path) -> list[str]:
    """Accept a single file, a glob, a list of paths, or a directory of per-day files.
    Databento splits trades into one CSV per UTC date (e.g.
    GLBX-.../glbx-mdp3-20260605.trades.csv); a directory is expanded to all of them so a
    week or month is scanned in one shot."""
    import glob as _glob
    import os
    if isinstance(path, (list, tuple)):
        sources: list[str] = []
        for p in path:
            sources.extend(resolve_sources(p))
        return sorted(dict.fromkeys(sources))
    if os.path.isdir(path):
        pats = ["**/*.trades.csv", "**/*trades*.csv", "**/*.csv"]
        for pat in pats:
            hits = _glob.glob(os.path.join(path, pat), recursive=True)
            if hits:
                return sorted(hits)
        raise FileNotFoundError(f"No trades CSV found under directory {path!r}")
    hits = _glob.glob(path)            # handles explicit globs like '.../glbx-*.trades.csv'
    return sorted(hits) if hits else [path]


def load_ticks(path) -> pl.LazyFrame:
    """Lazily scan one or many Databento trades CSVs. Filters to trades (action == 'T')
    and EXCLUDES spread instruments — calendar spreads (symbol contains '-') price the
    differential (~hundreds), not the outright (~tens of thousands), and would corrupt
    VWAP and the volume profile if mixed in."""
    sources = resolve_sources(path)
    lf = pl.scan_csv(
        sources,
        schema_overrides={
            "price": pl.Float64,
            "size": pl.Int64,
            "sequence": pl.Int64,
            "instrument_id": pl.Int64,
        },
        infer_schema_length=10_000,
    )
    lf = lf.filter(pl.col("action") == "T")
    lf = lf.filter(~pl.col("symbol").str.contains("-", literal=True))
    return lf


def _ts_candidates():
    """Ordered timestamp-parse strategies for Databento RFC3339 ns UTC strings like
    '2026-06-05T00:00:00.036649713Z'. Each yields a tz-aware UTC Datetime[ns]."""
    c = pl.col("ts_event")
    return [
        ("explicit_Z_ns",
         c.str.to_datetime(format="%Y-%m-%dT%H:%M:%S%.fZ", time_unit="ns", strict=False)
          .dt.replace_time_zone("UTC")),
        ("strip_Z_explicit_ns",
         c.str.strip_suffix("Z")
          .str.to_datetime(format="%Y-%m-%dT%H:%M:%S%.f", time_unit="ns", strict=False)
          .dt.replace_time_zone("UTC")),
        ("inference_tz_utc",
         c.str.to_datetime(time_unit="ns", time_zone="UTC", strict=False)),
        ("inference_ns_then_utc",
         c.str.to_datetime(time_unit="ns", strict=False).dt.replace_time_zone("UTC")),
    ]


def _resolve_ts_expr(sample: pl.Series) -> pl.Expr:
    """Pick the first parse strategy that cleanly parses a sample of the real strings.
    Done on a tiny eager sample so the choice is verified before scanning the full month."""
    sdf = sample.alias("ts_event").to_frame()
    for name, expr in _ts_candidates():
        try:
            out = sdf.select(expr.alias("t"))["t"]
            if str(out.dtype).startswith("Datetime") and out.null_count() == 0:
                print(f"  loader: timestamp parser = {name}")
                return expr
        except Exception:
            continue
    raise ValueError("Could not parse ts_event. First values: "
                     f"{sample.head(3).to_list()}")


def _verify_tz(sample: pl.Series, ts_expr: pl.Expr, cfg: StrategyConfig) -> None:
    """Verify UTC->ET conversion on a sample BEFORE any full scan. A missing IANA tz
    database makes convert_time_zone return null, which silently zeroes the RTH filter."""
    try:
        chk = (sample.alias("ts_event").to_frame()
               .with_columns(ts_expr.alias("ts_event"))
               .with_columns(pl.col("ts_event").dt.convert_time_zone(cfg.tz).alias("ts_et")))
        if chk["ts_et"].null_count() > 0 or chk["ts_et"].dt.hour().null_count() > 0:
            raise ValueError("null ET timestamps")
    except Exception as e:
        raise RuntimeError(
            f"UTC->{cfg.tz} time-zone conversion failed ({e}). This almost always means the "
            f"IANA time-zone database isn't available to polars. Fix with:  pip install tzdata"
        )


def _prepare_transforms(lf: pl.LazyFrame, cfg: StrategyConfig, ts_expr: pl.Expr) -> pl.LazyFrame:
    """Lazy timestamp parse -> ET -> RTH filter -> session column. No collect, no front-month
    selection (which is per-session and done by the caller). Shared by prepare() and streaming."""
    lf = lf.with_columns(ts_expr.alias("ts_event"))
    lf = lf.with_columns(pl.col("ts_event").dt.convert_time_zone(cfg.tz).alias("ts_et"))
    if cfg.rth_only or cfg.session_anchor == "rth":
        # NB: dt.hour()/dt.minute() are Int8 -- do NOT compute hour*60 (overflows Int8).
        h = pl.col("ts_et").dt.hour()
        m = pl.col("ts_et").dt.minute()
        in_rth = ((h > 9) | ((h == 9) & (m >= 30))) & (h < 16)
        lf = lf.filter(in_rth)
    if cfg.session_anchor == "globex":
        sess = (pl.col("ts_et") + pl.duration(hours=6)).dt.date()
    else:
        sess = pl.col("ts_et").dt.date()
    return lf.with_columns(sess.cast(pl.Utf8).alias("session"))


def prepare(lf: pl.LazyFrame, cfg: StrategyConfig, debug: bool = False) -> pl.DataFrame:
    # peek at real ts strings and choose a verified parser before the full scan
    sample = lf.select(pl.col("ts_event").cast(pl.Utf8)).head(64).collect()["ts_event"]
    if sample.len() == 0:
        print("  [warn] no rows scanned — check the --data path/glob (no files matched, "
              "or all rows were non-trades / spread symbols).")
        return pl.DataFrame()
    ts_expr = _resolve_ts_expr(sample)
    _verify_tz(sample, ts_expr, cfg)

    lf = _prepare_transforms(lf, cfg, ts_expr)

    if debug:
        n_scanned = lf.select(pl.len()).collect().item()
        n_parsed = lf.select(pl.col("ts_event").is_not_null().sum()).collect().item()
        print(f"  [debug] scanned={n_scanned:,}  ts_parsed_ok={n_parsed:,}")
        eth = (lf.group_by(pl.col("ts_et").dt.hour().alias("h")).len().sort("h").collect())
        print("  [debug] ET-hour counts:", dict(zip(eth["h"].to_list(), eth["len"].to_list())))

    df = lf.sort(["session", "ts_event", "sequence"]).collect()
    df = _select_front_month(df)

    if df.height == 0:
        print("  [warn] 0 rows after prepare. Data WAS scanned, so the filters removed "
              "everything — most likely the RTH window (try --anchor globex) or a timestamp "
              "parse mismatch. Re-run with --debug for a per-stage row count.")
    return df


def _select_front_month(df: pl.DataFrame) -> pl.DataFrame:
    """Per session keep the highest-volume symbol (auto-handles contract roll)."""
    vol = df.group_by(["session", "symbol"]).agg(pl.col("size").sum().alias("v"))
    front = (
        vol.sort("v")
        .group_by("session", maintain_order=True)
        .last()
        .select(["session", "symbol"])
        .rename({"symbol": "front"})
    )
    return (
        df.join(front, on="session")
        .filter(pl.col("symbol") == pl.col("front"))
        .drop("front")
    )


def add_vwap_bands(df: pl.DataFrame) -> pl.DataFrame:
    sizef = pl.col("size").cast(pl.Float64)
    signed = (
        pl.when(pl.col("side") == "B").then(sizef)
        .when(pl.col("side") == "A").then(-sizef)
        .otherwise(0.0)
    )
    df = df.with_columns(
        sizef.alias("_w"),
        (sizef * pl.col("price")).alias("_wp"),
        (sizef * pl.col("price") * pl.col("price")).alias("_wp2"),
        signed.alias("_signed"),
    )
    # cumulative within session (frame is pre-sorted by time within session)
    df = df.with_columns(
        pl.col("_w").cum_sum().over("session").alias("_cumW"),
        pl.col("_wp").cum_sum().over("session").alias("_cumWP"),
        pl.col("_wp2").cum_sum().over("session").alias("_cumWP2"),
        pl.col("_signed").cum_sum().over("session").alias("cum_delta"),
    )
    vwap = pl.col("_cumWP") / pl.col("_cumW")
    df = df.with_columns(vwap.alias("vwap"))
    var = (pl.col("_cumWP2") / pl.col("_cumW") - pl.col("vwap") ** 2).clip(lower_bound=0.0)
    df = df.with_columns(var.sqrt().alias("sigma"))
    df = df.with_columns(
        (pl.col("vwap") + pl.col("sigma")).alias("b1u"),
        (pl.col("vwap") - pl.col("sigma")).alias("b1d"),
        (pl.col("vwap") + 2 * pl.col("sigma")).alias("b2u"),
        (pl.col("vwap") - 2 * pl.col("sigma")).alias("b2d"),
    )
    return df.drop(["_w", "_wp", "_wp2", "_signed", "_cumW", "_cumWP", "_cumWP2"])


def build_bars(df: pl.DataFrame, cfg: StrategyConfig) -> pl.DataFrame:
    df = df.with_columns(pl.col("ts_et").dt.truncate(f"{cfg.bar_minutes}m").alias("bar_ts"))
    is_b = pl.col("side") == "B"
    is_a = pl.col("side") == "A"
    bars = (
        df.group_by(["session", "bar_ts"])
        .agg(
            pl.col("price").first().alias("open"),
            pl.col("price").max().alias("high"),
            pl.col("price").min().alias("low"),
            pl.col("price").last().alias("close"),
            pl.col("size").sum().alias("vol"),
            pl.col("size").filter(is_b).sum().fill_null(0).alias("buy_v"),
            pl.col("size").filter(is_a).sum().fill_null(0).alias("sell_v"),
            pl.col("vwap").last().alias("vwap"),
            pl.col("sigma").last().alias("sigma"),
            pl.col("b1u").last().alias("b1u"),
            pl.col("b1d").last().alias("b1d"),
            pl.col("b2u").last().alias("b2u"),
            pl.col("b2d").last().alias("b2d"),
            pl.col("cum_delta").last().alias("cum_delta"),
            pl.len().alias("n"),
        )
        .sort(["session", "bar_ts"])
    )
    return bars.with_columns((pl.col("buy_v") - pl.col("sell_v")).alias("delta"))


def session_profile(df_session: pl.DataFrame, bin_pts: float):
    """Return (bin_centers, volume) for one session's volume-by-price."""
    binned = df_session.with_columns(
        ((pl.col("price") / bin_pts).floor() * bin_pts + bin_pts / 2.0).alias("pbin")
    )
    prof = (
        binned.group_by("pbin").agg(pl.col("size").sum().alias("v")).sort("pbin")
    )
    centers = prof["pbin"].to_numpy()
    vol = prof["v"].to_numpy().astype(float)
    if centers.size == 0:
        return centers, vol
    # densify to a contiguous grid so peak/valley detection is well-defined
    lo, hi = centers.min(), centers.max()
    grid = np.arange(lo, hi + bin_pts, bin_pts)
    full = np.zeros(grid.size)
    idx = np.clip(np.searchsorted(grid, centers), 0, grid.size - 1)
    full[idx] = vol
    return grid, full


def _simple_peaks(vol: np.ndarray, floor: float, min_sep: int) -> np.ndarray:
    """Fallback peak finder (no scipy): local maxima above `floor`, separated by
    at least `min_sep` bins, keeping the taller of any too-close pair."""
    cand = [i for i in range(1, len(vol) - 1)
            if vol[i] >= vol[i - 1] and vol[i] > vol[i + 1] and vol[i] >= floor]
    cand.sort(key=lambda i: vol[i], reverse=True)
    kept: list[int] = []
    for i in cand:
        if all(abs(i - j) >= min_sep for j in kept):
            kept.append(i)
    return np.array(sorted(kept), dtype=int)


def find_hvns(centers: np.ndarray, vol: np.ndarray, cfg: StrategyConfig) -> dict:
    if vol.size < 3 or vol.sum() <= 0:
        poc = float(centers[int(np.argmax(vol))]) if vol.size else float("nan")
        return dict(hvn=np.array([]), poc=poc, vah=float("nan"),
                    val=float("nan"), lvn=np.array([]))
    floor = cfg.hvn_prominence_frac * vol.max()
    if _HAVE_SCIPY:
        peaks, _ = find_peaks(vol, prominence=floor, distance=cfg.hvn_min_sep_bins)
        troughs, _ = find_peaks(-vol, distance=cfg.hvn_min_sep_bins)
    else:
        peaks = _simple_peaks(vol, floor, cfg.hvn_min_sep_bins)
        troughs = _simple_peaks(-vol + vol.max(), 0.0, cfg.hvn_min_sep_bins)

    poc_i = int(np.argmax(vol))
    poc = float(centers[poc_i])
    total = vol.sum()
    lo_i = hi_i = poc_i
    acc = vol[poc_i]
    while acc < 0.70 * total and (lo_i > 0 or hi_i < len(vol) - 1):
        left = vol[lo_i - 1] if lo_i > 0 else -1.0
        right = vol[hi_i + 1] if hi_i < len(vol) - 1 else -1.0
        if right >= left:
            hi_i += 1; acc += max(right, 0.0)
        else:
            lo_i -= 1; acc += max(left, 0.0)
    return dict(hvn=centers[peaks], poc=poc, vah=float(centers[hi_i]),
                val=float(centers[lo_i]), lvn=centers[troughs])


def _empty_levels() -> dict:
    return dict(hvn=np.array([]), poc=float("nan"), vah=float("nan"),
                val=float("nan"), lvn=np.array([]))


def _composite_levels(prior_profiles: list, cfg: StrategyConfig) -> dict:
    """Composite HVN/POC/VA from a list of prior-session (centers, vol) profiles.
    Shared by the in-memory and streaming paths so both produce identical levels."""
    prof = [(c, v) for (c, v) in prior_profiles if c.size]
    if not prof:
        return _empty_levels()
    allc = np.concatenate([c for c, _ in prof])
    if allc.size == 0:
        return _empty_levels()
    b = cfg.profile_bin_pts
    grid = np.arange(np.floor(allc.min()), np.ceil(allc.max()) + b, b)
    comp = np.zeros(grid.size)
    for c, v in prof:
        idx = np.clip(np.searchsorted(grid, c), 0, grid.size - 1)
        np.add.at(comp, idx, v)
    return find_hvns(grid, comp, cfg)


def reference_levels(df: pl.DataFrame, cfg: StrategyConfig) -> dict:
    """Per session: composite HVN/POC/VA from the prior N completed sessions
    (no lookahead). Returns {session: levels_dict}."""
    sessions = sorted(df["session"].unique().to_list())
    per = {s: session_profile(df.filter(pl.col("session") == s), cfg.profile_bin_pts)
           for s in sessions}
    refs: dict = {}
    for i, s in enumerate(sessions):
        prior = [per[p] for p in sessions[max(0, i - cfg.lookback_sessions): i]]
        refs[s] = _composite_levels(prior, cfg)
    return refs
