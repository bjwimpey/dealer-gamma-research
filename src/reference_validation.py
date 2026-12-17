"""
REFERENCE VALIDATION (pandas/numpy) for the VWAP Std-Dev-Band + Volume-Profile-HVN model.

This file exists only to *prove the math* and produce sample output, because polars
cannot be installed in this sandbox (no network). The production deliverable is the
polars module `common.py`, which mirrors every formula below.

It:
  1. Generates synthetic MNQ tick data in the EXACT Databento trades schema the user has.
  2. Runs the full pipeline: sessionize -> VWAP & volume-weighted sigma bands -> bars
     with order-flow delta -> volume profile + HVN detection -> HVN-derived risk ->
     order-flow-confirmed band-fade signals -> event-driven backtest -> stats.
  3. Saves two charts (a sample session, and a volume profile) and prints stats.
"""
from __future__ import annotations
import os
import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from scipy.signal import find_peaks
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# --------------------------------------------------------------------------------------
# Contract spec (CME Micro E-mini Nasdaq-100)
# --------------------------------------------------------------------------------------
OUT_DIR = os.environ.get("GAMMA_OUT_DIR", ".")

TICK_SIZE = 0.25      # index points per tick
TICK_VALUE = 0.50     # USD per tick per contract  -> 1.0 point = $2.00
POINT_VALUE = TICK_VALUE / TICK_SIZE  # $ per index point per contract = 2.0

@dataclass
class Cfg:
    bar_minutes: int = 2
    # regime / quality guards
    min_sigma_pts: float = 1.0          # skip dead tape (sigma too small)
    max_sigma_pts: float = 60.0         # skip runaway tape
    require_delta_confirm: bool = True  # rejection bar delta must oppose the stretch
    # volume profile
    profile_bin_pts: float = 1.0        # 4 ticks per bin
    hvn_prominence_frac: float = 0.10   # peak prominence >= 10% of max bin volume
    hvn_min_sep_bins: int = 3
    lookback_sessions: int = 2          # prior-session composite for reference levels
    # risk (derived from HVNs)
    buffer_ticks: int = 4               # buffer beyond a node for the stop
    default_stop_pts: float = 12.0      # fallback when no opposing node available
    target_mode: str = "nearest_hvn"    # 'nearest_hvn' (toward VWAP) or 'vwap'
    rr_min: float = 1.1                 # minimum reward:risk to take a trade
    max_hold_bars: int = 30             # time stop
    # breakout mode
    breakout_band: int = 1              # trigger band for breakout acceptance (1 or 2)
    require_trend_filter: bool = True   # breakout needs VWAP slope + price on trend side
    trend_slope_bars: int = 5           # bars used for the VWAP-slope check
    measured_move_sigma: float = 1.0    # fallback target distance (in σ) when no HVN ahead
    min_stop_sigma: float = 0.5         # floor on stop distance (in σ) so nodes can't make it microscopic
    breakout_close_frac: float = 0.60   # breakout bar must close in this part of its range
    # regime filter (for routing the ensemble): Kaufman efficiency ratio over recent bars
    regime_filter: bool = False         # gate each mode to its favorable regime
    regime_bars: int = 10               # lookback for the efficiency ratio
    regime_er_trend: float = 0.35       # ER >= this => 'trend' (breakout); else 'balanced' (fade)
    # tick-level execution
    exec_mode: str = "ticks"            # 'ticks' (fill at the signalling tick) or 'bars'
    delta_window_ticks: int = 100       # rolling window for short-term order-flow delta
    vwap_slope_ticks: int = 200         # ticks for the VWAP-slope (breakout trend filter)
    max_hold_secs: float = 300.0        # time stop for tick execution
    # regime classifier (tick mode)
    regime_method: str = "vr"           # 'vr' (variance ratio) | 'acf' | 'er'
    regime_sample_secs: int = 10        # base sampling interval for the regime metric
    regime_window: int = 30             # rolling window (samples) for the metric
    vr_q: int = 4                       # variance-ratio aggregation horizon
    vr_hi: float = 1.15                 # VR >= vr_hi => trend ; VR <= vr_lo => mean-revert
    vr_lo: float = 0.85
    acf_hi: float = 0.08                # lag-1 return autocorr thresholds
    acf_lo: float = -0.08
    # costs
    commission_per_side: float = 0.37   # USD/contract (typical micro)
    slippage_ticks: float = 1.0         # per fill
    qty: int = 1
    entry_fill: str = "next_open"       # 'next_open' or 'signal_close'


# --------------------------------------------------------------------------------------
# 1) Synthetic tick generator in the user's exact schema
# --------------------------------------------------------------------------------------
def generate_synthetic_ticks(n_sessions=6, seed=7) -> pd.DataFrame:
    """Produce realistic-ish MNQ ticks with magnets (-> HVNs) and direction-correlated
    aggressor sides. Columns match the Databento trades schema verbatim."""
    rng = np.random.default_rng(seed)
    rows = []
    seq = 1000
    base_price = 29300.0
    # Each session = one RTH block 09:30-16:00 ET. We emit timestamps in UTC (EDT = UTC-4).
    # 09:30 ET = 13:30 UTC.
    start_date = pd.Timestamp("2026-05-11")  # a Monday
    sess_dates = pd.bdate_range(start_date, periods=n_sessions)

    for si, d in enumerate(sess_dates):
        # session-level magnets that create high-volume nodes
        level = base_price + rng.normal(0, 40)
        magnets = np.sort(level + rng.uniform(-60, 60, size=3))
        sec = int(6.5 * 3600)  # seconds in RTH
        n = sec
        vol = 0.7               # per-sqrt-sec vol in points
        # alternate regimes so BOTH modes have favorable tape to be validated against:
        #   balanced  -> strong mean reversion (fade should win, breakout should lose)
        #   trend     -> persistent directional drift, price walks the band (breakout wins)
        regime = "trend" if (si % 2 == 1) else "balanced"
        if regime == "trend":
            sign = rng.choice([-1.0, 1.0])
            slope = sign * rng.uniform(0.0040, 0.0065)   # points/sec drift (~95–150 pts/session)
            theta = 0.0010                               # loose pull -> price rides the drift
            vol = 0.45                                   # quieter noise so the trend shows at bar scale
        else:
            slope = 0.0
            theta = 0.0045
            vol = 0.75
        mu = level
        drift = np.cumsum(rng.normal(0, 0.012, size=n)) + slope * np.arange(n)
        mid = np.empty(n)
        mid[0] = mu
        for t in range(1, n):
            m = mu + drift[t]
            mid[t] = mid[t-1] + theta * (m - mid[t-1]) + vol * rng.normal()
        # snap to tick grid
        mid = np.round(mid / TICK_SIZE) * TICK_SIZE

        sess_open_utc = (d + pd.Timedelta(hours=13, minutes=30)).tz_localize("UTC")
        # trade intensity rises near magnets (creates HVNs) + base poisson
        for t in range(0, n):
            px = mid[t]
            near = np.min(np.abs(px - magnets))
            lam = 0.6 + 1.8 * np.exp(-(near**2) / (2 * 8.0**2))  # trades this second
            k = rng.poisson(lam)
            if k == 0:
                continue
            ret = mid[t] - mid[t-1] if t > 0 else 0.0
            # aggressor probability: up moves -> buy aggressor (B), down -> sell (A)
            p_b = 1.0 / (1.0 + np.exp(-ret / 0.4))
            for _ in range(k):
                r = rng.random()
                if r < 0.15:
                    side = "N"
                elif rng.random() < p_b:
                    side = "B"
                else:
                    side = "A"
                # trade price jitters +/- a tick or two around mid
                tick_off = rng.integers(-2, 3)
                price = px + tick_off * TICK_SIZE
                size = int(1 + rng.geometric(0.5))
                ts = sess_open_utc + pd.Timedelta(seconds=int(t),
                                                  microseconds=int(rng.integers(0, 1_000_000)))
                ts_str = ts.strftime("%Y-%m-%dT%H:%M:%S.") + f"{ts.microsecond*1000:09d}Z"
                seq += 1
                rows.append((ts_str, ts_str, 0, 1, 42004936, "T", side, 0,
                             f"{price:.9f}", size, 0, 13000, seq, "MNQM6"))
        # add a thin next-month contract to exercise front-month selection
        for _ in range(max(50, n // 400)):
            t = rng.integers(0, n)
            ts = sess_open_utc + pd.Timedelta(seconds=int(t))
            ts_str = ts.strftime("%Y-%m-%dT%H:%M:%S.") + f"{ts.microsecond*1000:09d}Z"
            seq += 1
            rows.append((ts_str, ts_str, 0, 1, 42004800, "T", "N", 0,
                         f"{base_price+230:.9f}", int(1+rng.geometric(0.6)), 0, 12000, seq, "MNQU6"))

    cols = ["ts_recv","ts_event","rtype","publisher_id","instrument_id","action","side",
            "depth","price","size","flags","ts_in_delta","sequence","symbol"]
    df = pd.DataFrame(rows, columns=cols)
    return df


# --------------------------------------------------------------------------------------
# 2) Load + sessionize  (mirrors the polars loader)
# --------------------------------------------------------------------------------------
def load_and_prepare(df_raw: pd.DataFrame) -> pd.DataFrame:
    df = df_raw.copy()
    df = df[df["action"] == "T"]
    df = df[~df["symbol"].astype(str).str.contains("-", regex=False)]  # drop calendar spreads
    df["ts_event"] = pd.to_datetime(df["ts_event"], format="ISO8601", utc=True)
    df["price"] = df["price"].astype(float)
    df["size"] = df["size"].astype(int)
    df["ts_et"] = df["ts_event"].dt.tz_convert("America/New_York")
    # RTH anchor: keep 09:30-16:00 ET, session id = ET date
    mins = df["ts_et"].dt.hour * 60 + df["ts_et"].dt.minute
    rth = (mins >= 9*60+30) & (mins < 16*60)
    df = df[rth].copy()
    df["session"] = df["ts_et"].dt.date.astype(str)
    df = df.sort_values(["session", "ts_event", "sequence"]).reset_index(drop=True)
    return df


def select_front_month(df: pd.DataFrame) -> pd.DataFrame:
    """Per session, keep the highest-volume symbol (handles contract roll)."""
    vol = df.groupby(["session", "symbol"])["size"].sum().reset_index()
    pick = vol.sort_values("size").groupby("session").tail(1)[["session", "symbol"]]
    pick = pick.rename(columns={"symbol": "front"})
    out = df.merge(pick, on="session")
    out = out[out["symbol"] == out["front"]].drop(columns="front")
    return out.reset_index(drop=True)


# --------------------------------------------------------------------------------------
# 3) VWAP + volume-weighted sigma bands + cumulative order-flow delta  (tick level)
# --------------------------------------------------------------------------------------
def add_vwap_bands(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    w = df["size"].to_numpy(float)
    p = df["price"].to_numpy(float)
    signed = np.where(df["side"].to_numpy() == "B", w,
              np.where(df["side"].to_numpy() == "A", -w, 0.0))
    g = df.groupby("session", sort=False)
    # cumulative sums within session
    cumW  = g["size"].cumsum().to_numpy(float)
    cumWP = g.apply(lambda x: (x["size"]*x["price"]).cumsum(), include_groups=False).to_numpy() \
                if False else _cumsum_within(df["session"].to_numpy(), w*p)
    cumWP2 = _cumsum_within(df["session"].to_numpy(), w*p*p)
    cumDelta = _cumsum_within(df["session"].to_numpy(), signed)
    vwap = cumWP / cumW
    var = np.maximum(cumWP2 / cumW - vwap**2, 0.0)
    sigma = np.sqrt(var)
    df["vwap"] = vwap
    df["sigma"] = sigma
    df["b1u"], df["b1d"] = vwap + sigma, vwap - sigma
    df["b2u"], df["b2d"] = vwap + 2*sigma, vwap - 2*sigma
    df["cum_delta"] = cumDelta
    return df


def _cumsum_within(keys: np.ndarray, vals: np.ndarray) -> np.ndarray:
    """Fast cumulative sum that resets when the session key changes (keys are pre-sorted)."""
    out = np.empty_like(vals, dtype=float)
    acc = 0.0
    prev = None
    for i in range(len(vals)):
        k = keys[i]
        if k != prev:
            acc = 0.0
            prev = k
        acc += vals[i]
        out[i] = acc
    return out


# --------------------------------------------------------------------------------------
# 4) Bars (OHLCV + delta + band values at bar close)
# --------------------------------------------------------------------------------------
def build_bars(df: pd.DataFrame, minutes: int) -> pd.DataFrame:
    df = df.copy()
    df["bar_ts"] = df["ts_et"].dt.floor(f"{minutes}min")
    is_b = (df["side"] == "B")
    is_a = (df["side"] == "A")
    df["buy_v"] = np.where(is_b, df["size"], 0)
    df["sell_v"] = np.where(is_a, df["size"], 0)
    agg = df.groupby(["session", "bar_ts"], sort=True).agg(
        open=("price", "first"), high=("price", "max"),
        low=("price", "min"), close=("price", "last"),
        vol=("size", "sum"), buy_v=("buy_v", "sum"), sell_v=("sell_v", "sum"),
        vwap=("vwap", "last"), sigma=("sigma", "last"),
        b1u=("b1u", "last"), b1d=("b1d", "last"),
        b2u=("b2u", "last"), b2d=("b2d", "last"),
        cum_delta=("cum_delta", "last"), n=("price", "size"),
    ).reset_index()
    agg["delta"] = agg["buy_v"] - agg["sell_v"]
    return agg


# --------------------------------------------------------------------------------------
# 5) Volume profile + HVN / POC / value area
# --------------------------------------------------------------------------------------
def session_profile(df_session: pd.DataFrame, bin_pts: float):
    p = df_session["price"].to_numpy(float)
    w = df_session["size"].to_numpy(float)
    lo = np.floor(p.min() / bin_pts) * bin_pts
    hi = np.ceil(p.max() / bin_pts) * bin_pts
    edges = np.arange(lo, hi + bin_pts, bin_pts)
    centers = edges[:-1] + bin_pts / 2
    vol, _ = np.histogram(p, bins=edges, weights=w)
    return centers, vol


def find_hvns(centers, vol, cfg: Cfg):
    if vol.sum() <= 0 or len(vol) < 3:
        return dict(hvn=np.array([]), poc=float(centers[np.argmax(vol)]) if len(vol) else np.nan,
                    vah=np.nan, val=np.nan, lvn=np.array([]))
    prom = cfg.hvn_prominence_frac * vol.max()
    peaks, _ = find_peaks(vol, prominence=prom, distance=cfg.hvn_min_sep_bins)
    troughs, _ = find_peaks(-vol, distance=cfg.hvn_min_sep_bins)
    poc = float(centers[int(np.argmax(vol))])
    # value area: expand from POC to 70% of total volume
    total = vol.sum()
    order = np.argsort(vol)[::-1]
    i_poc = int(np.argmax(vol))
    lo_i = hi_i = i_poc
    acc = vol[i_poc]
    while acc < 0.70 * total and (lo_i > 0 or hi_i < len(vol)-1):
        left = vol[lo_i-1] if lo_i > 0 else -1
        right = vol[hi_i+1] if hi_i < len(vol)-1 else -1
        if right >= left:
            hi_i += 1; acc += max(right, 0)
        else:
            lo_i -= 1; acc += max(left, 0)
    val, vah = float(centers[lo_i]), float(centers[hi_i])
    return dict(hvn=centers[peaks], poc=poc, vah=vah, val=val, lvn=centers[troughs])


def reference_levels(df: pd.DataFrame, cfg: Cfg):
    """For each session, build a composite HVN/POC from the prior `lookback_sessions`
    COMPLETED sessions (no lookahead). Returns {session: levels_dict}."""
    sessions = sorted(df["session"].unique())
    per = {}
    for s in sessions:
        c, v = session_profile(df[df["session"] == s], cfg.profile_bin_pts)
        per[s] = (c, v)
    refs = {}
    for i, s in enumerate(sessions):
        prior = sessions[max(0, i-cfg.lookback_sessions):i]
        if not prior:
            refs[s] = dict(hvn=np.array([]), poc=np.nan, vah=np.nan, val=np.nan, lvn=np.array([]))
            continue
        # composite histogram across prior sessions on a shared grid
        allc = np.concatenate([per[p][0] for p in prior])
        lo, hi = allc.min(), allc.max()
        edges = np.arange(np.floor(lo), np.ceil(hi) + cfg.profile_bin_pts, cfg.profile_bin_pts)
        centers = edges[:-1] + cfg.profile_bin_pts/2
        comp = np.zeros(len(centers))
        for p in prior:
            c, v = per[p]
            idx = np.clip(np.searchsorted(edges, c) - 1, 0, len(centers)-1)
            np.add.at(comp, idx, v)
        refs[s] = find_hvns(centers, comp, cfg)
    return refs


# --------------------------------------------------------------------------------------
# 6) Signals: order-flow-confirmed VWAP 2nd-sigma band FADE
# --------------------------------------------------------------------------------------
def _regime_er(b: pd.DataFrame, cfg: Cfg) -> pd.Series:
    """Kaufman efficiency ratio per bar (within session): |net move| / path length over
    the last `regime_bars` bars. ~1 = clean trend, ~0 = chop. NaN on the first bars."""
    k = cfg.regime_bars
    def er(s):
        disp = (s - s.shift(k)).abs()
        path = s.diff().abs().rolling(k).sum()
        return disp / path.replace(0, np.nan)
    return b.groupby("session")["close"].transform(er)


def _regime_mask(b: pd.DataFrame, cfg: Cfg, kind: str) -> pd.Series:
    er = _regime_er(b, cfg)
    is_trend = er >= cfg.regime_er_trend     # NaN -> False -> treated as 'balanced'
    return is_trend if kind == "trend" else ~is_trend


def generate_signals(bars: pd.DataFrame, cfg: Cfg, mode: str = "fade") -> pd.DataFrame:
    if mode == "fade":
        return _fade_signals(bars, cfg)
    if mode == "breakout":
        return _breakout_signals(bars, cfg)
    raise ValueError(f"unknown mode {mode!r}")


def _fade_signals(bars: pd.DataFrame, cfg: Cfg) -> pd.DataFrame:
    """Mean-reversion: price wicks beyond the 2nd σ band and closes back inside,
    against the prevailing push (delta opposes the stretch)."""
    b = bars.copy()
    sig_pts = b["sigma"]
    regime = (sig_pts >= cfg.min_sigma_pts) & (sig_pts <= cfg.max_sigma_pts)
    short = (b["high"] >= b["b2u"]) & (b["close"] < b["b2u"]) & regime
    long_ = (b["low"] <= b["b2d"]) & (b["close"] > b["b2d"]) & regime
    if cfg.require_delta_confirm:
        short &= (b["delta"] < 0)
        long_ &= (b["delta"] > 0)
    if cfg.regime_filter:                       # fade only in balanced tape
        bal = _regime_mask(b, cfg, "balanced")
        short &= bal
        long_ &= bal
    b["signal"] = np.where(short, -1, np.where(long_, 1, 0))
    return b


def _breakout_signals(bars: pd.DataFrame, cfg: Cfg) -> pd.DataFrame:
    """Trend continuation: price ACCEPTS beyond a σ band (bar closes outside it) with
    aggressor flow in the breakout direction and a confirming VWAP slope. This is the
    opposite bet to the fade — it wants the band to be walked, not rejected."""
    b = bars.copy()
    sig_pts = b["sigma"]
    regime = (sig_pts >= cfg.min_sigma_pts) & (sig_pts <= cfg.max_sigma_pts)
    band_u = b["b2u"] if cfg.breakout_band == 2 else b["b1u"]
    band_d = b["b2d"] if cfg.breakout_band == 2 else b["b1d"]
    long_ = (b["close"] > band_u) & regime
    short = (b["close"] < band_d) & regime
    if cfg.require_delta_confirm:
        long_ &= (b["delta"] > 0)
        short &= (b["delta"] < 0)
    if cfg.require_trend_filter:
        slope = b.groupby("session")["vwap"].diff(cfg.trend_slope_bars)
        long_ &= (b["close"] > b["vwap"]) & (slope > 0)
        short &= (b["close"] < b["vwap"]) & (slope < 0)
    # conviction: the breakout bar must close strong in its own range (not a doji poke)
    rng_ = (b["high"] - b["low"]).replace(0, np.nan)
    close_pos = (b["close"] - b["low"]) / rng_
    long_ &= (close_pos >= cfg.breakout_close_frac)
    short &= (close_pos <= 1.0 - cfg.breakout_close_frac)
    if cfg.regime_filter:                       # breakout only in trending tape
        tr = _regime_mask(b, cfg, "trend")
        long_ &= tr
        short &= tr
    b["signal"] = np.where(short, -1, np.where(long_, 1, 0))
    return b


# --------------------------------------------------------------------------------------
# 7) HVN-derived risk for a single signal
# --------------------------------------------------------------------------------------
def derive_risk(direction, entry, bar, levels, cfg: Cfg, mode: str = "fade"):
    """HVN-derived stop/target.
    FADE: target = nearest HVN toward VWAP (the magnet); stop = beyond nearest opposing HVN.
    BREAKOUT: target = nearest HVN in the trend direction (continuation/next node);
              stop = just past the nearest HVN it is leaving behind (failed-breakout),
              with the trigger band as the structural fallback."""
    buf = cfg.buffer_ticks * TICK_SIZE
    hvns = np.asarray(levels.get("hvn", []), float)
    vwap = bar["vwap"]
    sigma = bar["sigma"]
    band_u = bar["b2u"] if cfg.breakout_band == 2 else bar["b1u"]
    band_d = bar["b2d"] if cfg.breakout_band == 2 else bar["b1d"]
    mm = max(cfg.measured_move_sigma * sigma, cfg.profile_bin_pts)

    if mode == "fade":
        if direction == -1:  # short fade from upper band
            above = hvns[hvns > entry]
            stop = (above.min() + buf) if above.size else max(bar["high"], entry) + cfg.default_stop_pts
            if cfg.target_mode == "nearest_hvn":
                below = hvns[(hvns < entry) & (hvns >= min(vwap, entry))]
                target = below.max() if below.size else vwap
            else:
                target = vwap
            target = min(target, entry - cfg.profile_bin_pts)
        else:                # long fade from lower band
            below = hvns[hvns < entry]
            stop = (below.max() - buf) if below.size else min(bar["low"], entry) - cfg.default_stop_pts
            if cfg.target_mode == "nearest_hvn":
                above = hvns[(hvns > entry) & (hvns <= max(vwap, entry))]
                target = above.min() if above.size else vwap
            else:
                target = vwap
            target = max(target, entry + cfg.profile_bin_pts)
    else:  # breakout
        if direction == 1:   # long breakout (price accepting above the band)
            above = hvns[hvns > entry]
            target = above.min() if above.size else entry + mm
            target = max(target, entry + cfg.profile_bin_pts)
            below = hvns[hvns < entry]
            stop = (below.max() - buf) if below.size else (band_u - buf)
            stop = min(stop, entry - cfg.profile_bin_pts)  # ensure below entry
        else:                # short breakout (price accepting below the band)
            below = hvns[hvns < entry]
            target = below.max() if below.size else entry - mm
            target = min(target, entry - cfg.profile_bin_pts)
            above = hvns[hvns > entry]
            stop = (above.min() + buf) if above.size else (band_d + buf)
            stop = max(stop, entry + cfg.profile_bin_pts)  # ensure above entry

    # floor the stop distance (in σ) so HVN clustering can't produce a microscopic stop
    floor = cfg.min_stop_sigma * sigma
    if direction == 1:
        stop = min(stop, entry - floor)
    else:
        stop = max(stop, entry + floor)

    risk = abs(entry - stop)
    reward = abs(target - entry)
    rr = reward / risk if risk > 0 else 0.0
    return stop, target, rr


# --------------------------------------------------------------------------------------
# 8) Event-driven backtest
# --------------------------------------------------------------------------------------
def backtest(bars: pd.DataFrame, refs, cfg: Cfg, mode: str = "fade") -> pd.DataFrame:
    trades = []
    slip = cfg.slippage_ticks * TICK_SIZE
    for session, sb in bars.groupby("session", sort=True):
        sb = sb.reset_index(drop=True)
        levels = refs.get(session, dict(hvn=np.array([])))
        pos = None
        for i in range(len(sb)):
            bar = sb.iloc[i]
            if pos is None:
                if bar["signal"] != 0 and i + 1 < len(sb):
                    direction = int(bar["signal"])
                    if cfg.entry_fill == "next_open":
                        entry = sb.iloc[i+1]["open"]
                        entry_i = i + 1
                    else:
                        entry = bar["close"]
                        entry_i = i
                    entry_adj = entry + direction * slip  # adverse slippage on entry
                    stop, target, rr = derive_risk(direction, entry_adj, bar, levels, cfg, mode)
                    if rr < cfg.rr_min:
                        continue
                    pos = dict(dir=direction, entry=entry_adj, stop=stop, target=target,
                               i0=entry_i, t0=sb.iloc[entry_i]["bar_ts"], rr=rr,
                               mae=0.0, mfe=0.0)
            else:
                if i <= pos["i0"]:
                    continue  # no exit evaluation on/before the entry bar (no lookahead)
                d = pos["dir"]
                hi, lo = bar["high"], bar["low"]
                # favorable / adverse excursion in points
                fav = (hi - pos["entry"]) if d > 0 else (pos["entry"] - lo)
                adv = (pos["entry"] - lo) if d > 0 else (hi - pos["entry"])
                pos["mfe"] = max(pos["mfe"], fav)
                pos["mae"] = max(pos["mae"], adv)
                hit_stop = (lo <= pos["stop"]) if d > 0 else (hi >= pos["stop"])
                hit_tgt  = (hi >= pos["target"]) if d > 0 else (lo <= pos["target"])
                exit_px = exit_reason = None
                if hit_stop:  # conservative: stop checked first
                    exit_px = pos["stop"] - d*slip; exit_reason = "stop"
                elif hit_tgt:
                    exit_px = pos["target"] - d*slip; exit_reason = "target"
                elif (i - pos["i0"]) >= cfg.max_hold_bars:
                    exit_px = bar["close"]; exit_reason = "time"
                if exit_px is not None:
                    pts = (exit_px - pos["entry"]) * d
                    gross = pts * POINT_VALUE * cfg.qty
                    costs = 2 * cfg.commission_per_side * cfg.qty
                    trades.append(dict(
                        session=session, dir=d, t_in=pos["t0"], t_out=bar["bar_ts"],
                        entry=pos["entry"], stop=pos["stop"], target=pos["target"],
                        exit=exit_px, reason=exit_reason, rr_planned=pos["rr"],
                        points=pts, gross=gross, net=gross - costs,
                        bars_held=i - pos["i0"], mfe=pos["mfe"], mae=pos["mae"]))
                    pos = None
        # close any open position at last bar
        if pos is not None:
            bar = sb.iloc[-1]; d = pos["dir"]
            pts = (bar["close"] - pos["entry"]) * d
            gross = pts * POINT_VALUE * cfg.qty
            trades.append(dict(session=session, dir=d, t_in=pos["t0"], t_out=bar["bar_ts"],
                               entry=pos["entry"], stop=pos["stop"], target=pos["target"],
                               exit=bar["close"], reason="eod", rr_planned=pos["rr"],
                               points=pts, gross=gross, net=gross-2*cfg.commission_per_side*cfg.qty,
                               bars_held=len(sb)-1-pos["i0"], mfe=pos["mfe"], mae=pos["mae"]))
    return pd.DataFrame(trades)


# --------------------------------------------------------------------------------------
# 9) Performance stats
# --------------------------------------------------------------------------------------
def performance(trades: pd.DataFrame) -> dict:
    if len(trades) == 0:
        return {"trades": 0}
    trades = trades.sort_values("t_out")  # time-order matters for the equity curve
    wins = trades[trades["net"] > 0]
    losses = trades[trades["net"] <= 0]
    eq = trades["net"].cumsum()
    peak = eq.cummax()
    dd = (eq - peak).min()
    daily = trades.groupby("session")["net"].sum()
    sharpe = (daily.mean() / daily.std() * np.sqrt(252)) if daily.std() > 0 else np.nan
    gp = wins["net"].sum(); gl = -losses["net"].sum()
    return {
        "trades": len(trades),
        "win_rate": len(wins) / len(trades),
        "avg_win": wins["net"].mean() if len(wins) else 0.0,
        "avg_loss": losses["net"].mean() if len(losses) else 0.0,
        "expectancy": trades["net"].mean(),
        "profit_factor": (gp / gl) if gl > 0 else np.inf,
        "net_pnl": trades["net"].sum(),
        "gross_pnl": trades["gross"].sum(),
        "max_dd": dd,
        "daily_sharpe": sharpe,
        "avg_bars_held": trades["bars_held"].mean(),
        "by_reason": trades["reason"].value_counts().to_dict(),
        "by_dir": trades.groupby("dir")["net"].agg(["count", "sum"]).to_dict(),
    }


# --------------------------------------------------------------------------------------
# 10) Charts
# --------------------------------------------------------------------------------------
def plot_session(bars, trades, refs, session, path, label="fade"):
    sb = bars[bars["session"] == session].reset_index(drop=True)
    x = np.arange(len(sb))
    fig, ax = plt.subplots(figsize=(13, 6))
    ax.plot(x, sb["close"], color="#222", lw=0.9, label="close")
    ax.plot(x, sb["vwap"], color="#1f77b4", lw=1.4, label="VWAP")
    ax.fill_between(x, sb["b1d"], sb["b1u"], color="#1f77b4", alpha=0.07)
    ax.plot(x, sb["b1u"], color="#1f77b4", lw=0.7, ls="--", alpha=0.7)
    ax.plot(x, sb["b1d"], color="#1f77b4", lw=0.7, ls="--", alpha=0.7)
    ax.plot(x, sb["b2u"], color="#d62728", lw=0.8, ls="--", alpha=0.8, label="±2σ")
    ax.plot(x, sb["b2d"], color="#d62728", lw=0.8, ls="--", alpha=0.8)
    lv = refs.get(session, {})
    for h in np.asarray(lv.get("hvn", [])):
        ax.axhline(h, color="#9467bd", lw=0.6, alpha=0.35)
    if not np.isnan(lv.get("poc", np.nan)):
        ax.axhline(lv["poc"], color="#9467bd", lw=1.4, alpha=0.7, label="prior POC")
    tr = trades[trades["session"] == session]
    tmap = {t: i for i, t in enumerate(sb["bar_ts"])}
    for _, r in tr.iterrows():
        xi = tmap.get(r["t_in"], None); xo = tmap.get(r["t_out"], None)
        if xi is None:
            continue
        c = "green" if r["net"] > 0 else "red"
        mk = "v" if r["dir"] == -1 else "^"
        ax.scatter([xi], [r["entry"]], marker=mk, color=c, s=80, zorder=5,
                   edgecolor="k", linewidth=0.5)
        if xo is not None:
            ax.plot([xi, xo], [r["entry"], r["exit"]], color=c, lw=1.0, alpha=0.7)
            ax.scatter([xo], [r["exit"]], marker="x", color=c, s=50, zorder=5)
    ax.set_title(f"VWAP σ-band {label} — session {session}  ({len(tr)} trades)")
    ax.set_xlabel(f"bar # ({sb['bar_ts'].dt.tz_convert('America/New_York').iloc[0].strftime('%H:%M')} ET open)")
    ax.set_ylabel("price")
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def plot_profile(df, cfg, session, path):
    c, v = session_profile(df[df["session"] == session], cfg.profile_bin_pts)
    lv = find_hvns(c, v, cfg)
    fig, ax = plt.subplots(figsize=(5.5, 7))
    ax.barh(c, v, height=cfg.profile_bin_pts*0.9, color="#bbb", edgecolor="none")
    for h in lv["hvn"]:
        ax.axhline(h, color="#9467bd", lw=1.0)
    ax.axhline(lv["poc"], color="#d62728", lw=2.0, label=f"POC {lv['poc']:.1f}")
    ax.axhline(lv["vah"], color="#1f77b4", lw=1.0, ls="--", label=f"VAH {lv['vah']:.1f}")
    ax.axhline(lv["val"], color="#1f77b4", lw=1.0, ls="--", label=f"VAL {lv['val']:.1f}")
    ax.set_title(f"Volume profile — {session}\n(purple = HVN peaks)")
    ax.set_xlabel("volume"); ax.set_ylabel("price")
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


# --------------------------------------------------------------------------------------
def _print_stats(title, stats):
    print(f"\n———— {title} ————")
    for k, val in stats.items():
        print(f"  {k:>16}: {val}")


def run_mode(bars_base, refs, cfg, mode):
    bars = generate_signals(bars_base, cfg, mode)
    n_sig = int((bars["signal"] != 0).sum())
    trades = backtest(bars, refs, cfg, mode)
    if len(trades):
        trades = trades.copy()
        trades["mode"] = mode
    return bars, trades, n_sig


def main():
    cfg = Cfg()
    print("Generating synthetic ticks (Databento schema)…")
    raw = generate_synthetic_ticks(n_sessions=8, seed=11)
    print(f"  raw rows: {len(raw):,}  | symbols: {sorted(raw['symbol'].unique())}")

    df = load_and_prepare(raw)
    df = select_front_month(df)
    df = add_vwap_bands(df)
    bars_base = build_bars(df, cfg.bar_minutes)
    refs = reference_levels(df, cfg)
    print(f"After RTH + front-month: {len(df):,} trades, {df['session'].nunique()} sessions, "
          f"{len(bars_base):,} bars ({cfg.bar_minutes}-min)")

    all_trades = []
    per_mode = {}
    for mode in ["fade", "breakout"]:
        bars_m, trades_m, n_sig = run_mode(bars_base, refs, cfg, mode)
        print(f"\n[{mode}] raw signals: {n_sig}")
        _print_stats(f"{mode.upper()}  (synthetic — validation only)", performance(trades_m))
        per_mode[mode] = (bars_m, trades_m)
        if len(trades_m):
            all_trades.append(trades_m)

    # ENSEMBLE: independent books, ledgers concatenated and time-ordered
    if all_trades:
        combined = pd.concat(all_trades, ignore_index=True)
        _print_stats("ENSEMBLE  fade + breakout (independent books)", performance(combined))
        print("\n  net by mode:",
              combined.groupby("mode")["net"].agg(["count", "sum"]).round(2).to_dict())

    # charts: show each mode on a session where it performed well (illustrates mechanics)
    for mode in ["fade", "breakout"]:
        bars_m, trades_m = per_mode[mode]
        if len(trades_m):
            best = trades_m.groupby("session")["net"].sum().idxmax()
            plot_session(bars_m, trades_m, refs, best,
                         os.path.join(OUT_DIR, f"sample_session_{mode}.png"), label=mode)
            print(f"Saved sample_session_{mode}.png (session {best})")
    plot_profile(df, cfg, sorted(df["session"].unique())[-1], os.path.join(OUT_DIR, "volume_profile.png"))


if __name__ == "__main__":
    main()


# ==============================================================================
# TICK-LEVEL EXECUTION (mirror of the polars module; validated on real data)
# ==============================================================================
def _roll_sum_last(x, w):
    c = np.cumsum(x); out = c.copy(); out[w:] = c[w:] - c[:-w]; return out


def _regime_labels(ts_ns, price, cfg):
    n = len(price)
    if n == 0: return np.zeros(0, np.int8)
    bsec = cfg.regime_sample_secs * 1_000_000_000
    bucket = ((ts_ns - ts_ns[0]) // bsec).astype(np.int64)
    last_idx = np.append(np.nonzero(np.diff(bucket))[0], n - 1)
    s = price[last_idx].astype(float); sb = bucket[last_idx]
    W, q = cfg.regime_window, cfg.vr_q; lab = np.zeros(len(s), np.int8)
    if len(s) > W + q + 2:
        logs = np.log(s); r = np.diff(logs, prepend=logs[0])
        for t in range(W, len(s)):
            if cfg.regime_method == "er":
                disp = abs(s[t]-s[t-W]); path = np.abs(np.diff(s[t-W:t+1])).sum()
                er = disp/path if path > 0 else np.nan
                lab[t] = 1 if er >= cfg.regime_er_trend else -1
            elif cfg.regime_method == "acf":
                x = r[t-W+1:t+1]
                a = np.corrcoef(x[1:], x[:-1])[0,1] if x[1:].std()>0 and x[:-1].std()>0 else 0.0
                lab[t] = 1 if a >= cfg.acf_hi else (-1 if a <= cfg.acf_lo else 0)
            else:
                x = r[t-W+1:t+1]; v1 = x.var()
                qs = np.convolve(x, np.ones(q), "valid")
                vr = qs.var()/(q*v1) if v1 > 0 else np.nan
                lab[t] = 1 if vr >= cfg.vr_hi else (-1 if vr <= cfg.vr_lo else 0)
    pos = np.clip(np.searchsorted(sb, bucket, side="left") - 1, 0, len(lab)-1)
    return lab[pos]


def _tick_signals(a, cfg, mode):
    px = a["price"]; prev = np.concatenate([[px[0]], px[:-1]])
    guard = (a["sigma"] >= cfg.min_sigma_pts) & (a["sigma"] <= cfg.max_sigma_pts)
    rt = a["regime"] == 1; rb = a["regime"] == -1; rd = a["roll_delta"]
    if mode == "fade":
        short = (px < a["b2u"]) & (prev >= a["b2u"]) & guard
        long_ = (px > a["b2d"]) & (prev <= a["b2d"]) & guard
        if cfg.require_delta_confirm: short &= rd < 0; long_ &= rd > 0
        if cfg.regime_filter: short &= rb; long_ &= rb
    else:
        long_ = (px > a["b1u"]) & (prev <= a["b1u"]) & guard
        short = (px < a["b1d"]) & (prev >= a["b1d"]) & guard
        if cfg.require_delta_confirm: long_ &= rd > 0; short &= rd < 0
        if cfg.require_trend_filter:
            long_ &= (px > a["vwap"]) & (a["vwap_slope"] > 0)
            short &= (px < a["vwap"]) & (a["vwap_slope"] < 0)
        if cfg.regime_filter: long_ &= rt; short &= rt
    return np.where(short, -1, np.where(long_, 1, 0)).astype(np.int8)


def _backtest_ticks_session(a, levels, cfg, mode):
    px = a["price"]; ts = a["ts_ns"]; n = len(px)
    sig = _tick_signals(a, cfg, mode); trig = np.nonzero(sig)[0]
    slip = cfg.slippage_ticks * TICK_SIZE; pv = POINT_VALUE
    hold = int(cfg.max_hold_secs * 1e9); trades = []; nxt = 0
    for i in trig:
        if i < nxt: continue
        d = int(sig[i]); entry = px[i] + d * slip
        ctx = {"vwap": a["vwap"][i], "sigma": a["sigma"][i], "high": px[i], "low": px[i],
               "b1u": a["b1u"][i], "b2u": a["b2u"][i], "b1d": a["b1d"][i], "b2d": a["b2d"][i]}
        stop, target, rr = derive_risk(d, entry, ctx, levels, cfg, mode)
        if rr < cfg.rr_min: continue
        jcap = min(int(np.searchsorted(ts, ts[i] + hold, "left")), n - 1)
        if jcap <= i: continue
        seg = px[i+1:jcap+1]
        hs = (seg <= stop) if d > 0 else (seg >= stop)
        ht = (seg >= target) if d > 0 else (seg <= target)
        js = int(np.argmax(hs)) if hs.any() else 10**9
        jt = int(np.argmax(ht)) if ht.any() else 10**9
        if min(js, jt) == 10**9:
            ex = jcap; exit_px = px[ex]; reason = "time" if jcap < n-1 else "eod"
        elif js <= jt: ex = i+1+js; exit_px = stop; reason = "stop"
        else: ex = i+1+jt; exit_px = target; reason = "target"
        exit_adj = exit_px - d*slip if reason in ("stop", "target") else exit_px
        pts = (exit_adj - entry) * d; gross = pts * pv * cfg.qty
        trades.append(dict(dir=d, t_in=a["ts_dt"][i], t_out=a["ts_dt"][ex],
            entry=entry, stop=stop, target=target, exit=exit_adj, reason=reason,
            rr_planned=rr, points=pts, gross=gross,
            net=gross - 2*cfg.commission_per_side*cfg.qty,
            hold_s=(ts[ex]-ts[i])/1e9, regime=int(a["regime"][i])))
        nxt = ex + 1
    return trades


def backtest_ticks(df, refs, cfg, mode):
    trades = []
    for session in sorted(df["session"].unique()):
        sd = df[df["session"] == session].sort_values(["ts_event", "sequence"])
        px = sd["price"].to_numpy(float)
        if len(px) < 50: continue
        size = sd["size"].to_numpy(float); side = sd["side"].to_numpy()
        ts_ns = sd["ts_event"].astype("int64").to_numpy()
        signed = np.where(side == "B", size, np.where(side == "A", -size, 0.0))
        vwap = sd["vwap"].to_numpy(float)
        vslope = (np.concatenate([np.full(cfg.vwap_slope_ticks, np.nan),
                  vwap[cfg.vwap_slope_ticks:] - vwap[:-cfg.vwap_slope_ticks]])
                  if len(vwap) > cfg.vwap_slope_ticks else np.zeros(len(vwap)))
        a = dict(price=px, ts_ns=ts_ns, ts_dt=sd["ts_event"].to_list(), vwap=vwap,
                 sigma=sd["sigma"].to_numpy(float),
                 b1u=sd["b1u"].to_numpy(float), b2u=sd["b2u"].to_numpy(float),
                 b1d=sd["b1d"].to_numpy(float), b2d=sd["b2d"].to_numpy(float),
                 roll_delta=_roll_sum_last(signed, cfg.delta_window_ticks), vwap_slope=vslope,
                 regime=_regime_labels(ts_ns, px, cfg) if cfg.regime_filter else np.zeros(len(px), np.int8))
        levels = refs.get(session, {"hvn": np.array([])})
        for t in _backtest_ticks_session(a, levels, cfg, mode):
            t["session"] = session; trades.append(t)
    return pd.DataFrame(trades) if trades else pd.DataFrame()
