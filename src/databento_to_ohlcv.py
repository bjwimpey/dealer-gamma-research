"""Adapter: Databento MES/MNQ data -> one OHLCV CSV for the strategy backtests.

Handles TWO input types automatically:
  (A) a DIRECTORY of raw TRADE files      -> aggregated to bars (uses polars + mnq loaders)
  (B) a single OHLCV CSV from Databento    -> the `ohlcv-1m` schema, columns:
      ts_event,rtype,publisher_id,instrument_id,open,high,low,close,volume,symbol
Both keep the FULL (globex) session so 4H/intraday candles are continuous, select the
front-month contract per day (by volume) across rolls, and emit datetime,open,high,low,close,volume.

  # (A) trades directory -> 5-min bars
  python databento_to_ohlcv.py ../MES_Jun25_Dec25 mes_5m.csv
  # (B) already-downloaded 1-min OHLCV csv -> keep 1-min (or resample with --bar 5m)
  python databento_to_ohlcv.py nq_ohlcv_1m.csv nq_1m.csv --bar 1m
  python databento_to_ohlcv.py nq_ohlcv_1m.csv nq_5m.csv --bar 5m
"""
import sys
import os
import pandas as pd


def _pandas_rule(bar):
    b = bar.strip().lower()
    if b.endswith("min"):
        return b
    if b.endswith("m"):
        return b[:-1] + "min"          # 5m -> 5min, 1m -> 1min
    if b.endswith("d"):
        return b[:-1] + "D"            # 1d -> 1D
    return b                            # 1h, 4h pass through


def _looks_like_ohlc(path):
    try:
        head = open(path).readline().lower()
    except OSError:
        return False
    return all(k in head for k in ("open", "high", "low", "close"))


def convert_ohlc(src_file, out_csv, bar):
    """Path (B): a Databento OHLCV csv. Front-month per day by volume, resample to `bar`."""
    df = pd.read_csv(src_file)
    df.columns = [c.strip().lower() for c in df.columns]
    tcol = "ts_event" if "ts_event" in df.columns else next(
        c for c in df.columns if c in ("datetime", "timestamp", "date", "time"))
    df["dt"] = pd.to_datetime(df[tcol], utc=True, errors="coerce")
    df = df.dropna(subset=["dt"])
    need = ["open", "high", "low", "close"]
    if not set(need).issubset(df.columns):
        raise SystemExit(f"OHLC csv missing columns; need {need}, have {sorted(df.columns)}")
    has_vol = "volume" in df.columns

    # front-month: per day keep the single symbol with the most volume (or most bars if no volume)
    if "symbol" in df.columns and df["symbol"].nunique() > 1:
        df["_d"] = df["dt"].dt.date
        key = "volume" if has_vol else None
        if key:
            fm = df.groupby(["_d", "symbol"])[key].sum().reset_index()
            fm = fm.sort_values(key).groupby("_d").tail(1)[["_d", "symbol"]]
        else:
            fm = df.groupby(["_d", "symbol"]).size().reset_index(name="_n")
            fm = fm.sort_values("_n").groupby("_d").tail(1)[["_d", "symbol"]]
        n_before = len(df)
        df = df.merge(fm, on=["_d", "symbol"])
        print(f"  front-month select: {df['symbol'].nunique()} contract(s) across rolls, "
              f"kept {len(df)}/{n_before} rows")

    df = df.set_index("dt").sort_index()
    agg = {"open": "first", "high": "max", "low": "min", "close": "last"}
    if has_vol:
        agg["volume"] = "sum"
    out = (df[need + (["volume"] if has_vol else [])]
           .resample(_pandas_rule(bar)).agg(agg).dropna(subset=["close"]))
    out.index.name = "datetime"
    out.to_csv(out_csv)
    print(f"wrote {len(out)} {bar} bars -> {out_csv}   ({out.index[0]} .. {out.index[-1]})")


def convert_trades(src_dir, out_csv, bar):
    """Path (A): a directory of raw trade files (needs polars + mnq loaders)."""
    import polars as pl
    import common as M
    cfg = M.StrategyConfig(session_anchor="globex", rth_only=False)
    ts_expr, frames = None, []
    for src in M.resolve_sources(src_dir):
        lf = M.load_ticks(src)
        if ts_expr is None:
            s = lf.select(pl.col("ts_event").cast(pl.Utf8)).head(64).collect()["ts_event"]
            ts_expr = M._resolve_ts_expr(s)
            M._verify_tz(s, ts_expr, cfg)
        df = M._select_front_month(M._prepare_transforms(lf, cfg, ts_expr).collect()).sort("ts_event")
        if df.height == 0:
            continue
        frames.append(
            df.with_columns(pl.col("ts_event").dt.truncate(bar).alias("t"))
              .group_by("t", maintain_order=True)
              .agg(pl.col("price").first().alias("open"), pl.col("price").max().alias("high"),
                   pl.col("price").min().alias("low"), pl.col("price").last().alias("close"),
                   pl.col("size").sum().alias("volume")))
    if not frames:
        print("no bars produced (no trade rows found).")
        return
    out = (pl.concat(frames).sort("t")
           .group_by("t", maintain_order=True)
           .agg(pl.col("open").first(), pl.col("high").max(), pl.col("low").min(),
                pl.col("close").last(), pl.col("volume").sum())
           .rename({"t": "datetime"}))
    out.write_csv(out_csv)
    print(f"wrote {out.height} {bar} bars -> {out_csv}   ({out['datetime'][0]} .. {out['datetime'][-1]})")


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        return
    src, out_csv = sys.argv[1], sys.argv[2]
    bar = sys.argv[sys.argv.index("--bar") + 1] if "--bar" in sys.argv else "5m"
    if os.path.isfile(src) and _looks_like_ohlc(src):
        print(f"input: OHLCV csv '{src}'")
        convert_ohlc(src, out_csv, bar)
    else:
        print(f"input: trades directory '{src}'")
        convert_trades(src, out_csv, bar)


if __name__ == "__main__":
    main()
