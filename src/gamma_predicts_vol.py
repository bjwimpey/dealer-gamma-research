"""Does the ES dealer-gamma signal have STANDALONE predictive content for MNQ price behavior?
Tests the mechanism directly (no trading rules): short gamma (neg GEX, +1 'trend') should mean
HIGHER realized vol / range; long gamma (pos GEX, -1 'balanced') LOWER. The regime table is
already lagged (row D = D-1 gamma, known before D opens), so day-D outcomes are lookahead-free.

Stricter check included: does gamma add anything BEYOND vol persistence (yesterday's vol)?

Usage:  python gamma_predicts_vol.py /path/to/mnq_dir [./gamma_cache/es_gamma_regime.parquet]
"""
import sys
import numpy as np
import pandas as pd
import polars as pl
from scipy import stats
import common as M

MNQ_DIR = sys.argv[1] if len(sys.argv) > 1 else "../GLBX_Jan26_May26/"
REG_PATH = sys.argv[2] if len(sys.argv) > 2 else "./gamma_cache/es_gamma_regime.parquet"


def session_measures(sources, cfg):
    """Stream daily files, accumulate 1-min bars (tiny), reduce to per-session realized measures."""
    ts_expr, allbars = None, []
    for src in sources:
        lf = M.load_ticks(src)
        if ts_expr is None:
            sample = lf.select(pl.col("ts_event").cast(pl.Utf8)).head(64).collect()["ts_event"]
            if sample.len() == 0:
                continue
            ts_expr = M._resolve_ts_expr(sample)
            M._verify_tz(sample, ts_expr, cfg)
        dfp = M._prepare_transforms(lf, cfg, ts_expr).collect()
        if dfp.height == 0:
            continue
        dfp = M._select_front_month(dfp)
        bars = (dfp.with_columns(pl.col("ts_et").dt.truncate("1m").alias("min"))
                .group_by(["session", "min"])
                .agg(pl.col("price").first().alias("o"), pl.col("price").max().alias("h"),
                     pl.col("price").min().alias("l"), pl.col("price").last().alias("c"),
                     pl.col("size").sum().alias("v"))
                .sort(["session", "min"]))
        allbars.append(bars.to_pandas())
    bars = pd.concat(allbars, ignore_index=True).sort_values(["session", "min"])
    rows = []
    for s, sub in bars.groupby("session"):
        c = sub["c"].to_numpy().astype(float)
        if len(c) < 30:                       # skip ultra-thin sessions
            continue
        o, hi, lo = float(sub["o"].iloc[0]), float(sub["h"].max()), float(sub["l"].min())
        rets = np.diff(np.log(c))
        rv = float(np.sqrt(np.sum(rets ** 2)))               # session realized vol (sqrt realized var)
        path = float(np.sum(np.abs(np.diff(c))))
        er = abs(c[-1] - c[0]) / path if path > 0 else np.nan  # efficiency ratio: trend vs chop
        rows.append(dict(date=str(s), rv=rv, range_pct=(hi - lo) / o,
                         abs_ret=abs(np.log(c[-1] / o)), er=er, nbar=len(c)))
    return pd.DataFrame(rows)


def analyze(df):
    """df has columns: date, rv, range_pct, abs_ret, er, regime, score, net_gex (joined)."""
    df = df.sort_values("date").reset_index(drop=True)
    n = len(df)
    print(f"\npaired sessions: {n} | {df['date'].min()} -> {df['date'].max()}")
    print(f"regime mix: {df['regime'].value_counts().sort_index().to_dict()}")

    REG = {-1: "balanced(+GEX)", 0: "neutral", 1: "trend(-GEX)"}
    print("\n--- bucket means (thesis: rv & range LOW at -1, HIGH at +1) ---")
    g = df.groupby("regime").agg(n=("rv", "size"), rv=("rv", "mean"),
                                 range_pct=("range_pct", "mean"), er=("er", "mean")).round(5)
    g.index = [f"{r:+d} {REG.get(r, '?')}" for r in g.index]
    print(g.to_string())

    # monotonicity across -1 -> 0 -> +1
    order = [r for r in (-1, 0, 1) if r in df["regime"].unique()]
    if len(order) == 3:
        m = df.groupby("regime")["rv"].mean()
        mono = m[-1] < m[0] < m[1]
        print(f"\nrv monotonic increasing -1<0<+1 (thesis): {mono}  "
              f"[{m[-1]:.4f}, {m[0]:.4f}, {m[1]:.4f}]")

    # signal column: prefer normalized score, fall back to net_gex where score is NaN (early window)
    sig = df["score"].copy()
    if sig.isna().any():
        print(f"    [note] score NaN on {int(sig.isna().sum())} rows (rolling-median warmup); "
              f"using net_gex there")
        sig = sig.fillna(df["net_gex"])
    df = df.assign(_sig=sig)

    def sp(a, b):                       # pairwise-complete Spearman
        m = a.notna() & b.notna()
        if m.sum() < 5:
            return float("nan"), float("nan")
        return stats.spearmanr(a[m], b[m])

    print("\n--- continuous signal: Spearman(signal, outcome) ---")
    print("    thesis sign: NEGATIVE (high +signal = long gamma = low vol/range/trend)")
    for col in ["rv", "range_pct", "abs_ret", "er"]:
        rho, p = sp(df["_sig"], df[col])
        flag = "<-- predicted dir" if rho < 0 else "(WRONG dir)" if (p == p and p < 0.10) else ""
        print(f"    signal vs {col:9s}: rho={rho:+.3f}  p={p:.3f}  {flag}")

    print("\n--- group difference (Kruskal-Wallis across -1/0/+1) ---")
    for col in ["rv", "range_pct"]:
        groups = [df[df["regime"] == r][col].values for r in order]
        if all(len(x) > 1 for x in groups) and len(groups) > 1:
            H, p = stats.kruskal(*groups)
            print(f"    {col:9s}: H={H:.2f}  p={p:.3f}  {'(differs)' if p < 0.05 else '(n.s.)'}")

    print("\n--- STRICTER: does gamma add info BEYOND vol persistence? ---")
    print("    partial Spearman(score, rv | yesterday's rv)")
    d = df.copy()
    d["rv_lag"] = d["rv"].shift(1)
    d = d.dropna(subset=["rv_lag", "_sig", "rv"])
    if len(d) > 10:
        # residualize score and rv on rv_lag (rank-based), then correlate residuals
        def resid_on(y, x):
            ry, rx = stats.rankdata(y), stats.rankdata(x)
            b = np.polyfit(rx, ry, 1)
            return ry - np.polyval(b, rx)
        r_score = resid_on(d["_sig"].values, d["rv_lag"].values)
        r_rv = resid_on(d["rv"].values, d["rv_lag"].values)
        rho, p = stats.spearmanr(r_score, r_rv)
        print(f"    partial rho={rho:+.3f}  p={p:.3f}  "
              f"{'survives persistence control' if p < 0.05 else 'NOT significant beyond persistence'}")
        rho0, p0 = stats.spearmanr(d["rv"], d["rv_lag"])
        print(f"    (for context, rv autocorrelation rho={rho0:+.3f} p={p0:.3f})")

    print("\n--- VERDICT ---")
    rho_rv, p_rv = sp(df["_sig"], df["rv"])
    rho_rg, p_rg = sp(df["_sig"], df["range_pct"])
    order2 = [r for r in (-1, 0, 1) if r in df["regime"].unique()]
    kw_p = stats.kruskal(*[df[df["regime"] == r]["rv"].values for r in order2])[1] if len(order2) > 1 else 1.0
    m = df.groupby("regime")["rv"].mean()
    mono = len(order2) == 3 and m[-1] < m[0] < m[1]
    sig_dir = (rho_rv < 0 and p_rv < 0.05) or (rho_rg < 0 and p_rg < 0.05)
    if sig_dir or (kw_p < 0.05 and mono):
        print("    Gamma SORTS MNQ realized vol in the predicted direction "
              f"(KW p={kw_p:.3f}, rv monotonic={mono}, signal rho_rv={rho_rv:+.3f}).")
        print("    Worth pursuing: confirm the partial-correlation line survives persistence, then a 2nd window.")
    else:
        print("    No predicted-direction, significant link between ES gamma and MNQ vol/range here.")
        print("    Caveat: gamma is ES (S&P); MNQ is Nasdaq. If you want the fair test, run the same")
        print("    measures on ES/MES intraday data (the gamma's own underlying) before concluding")
        print("    the signal is dead -- an ES-on-NQ mismatch could mask real ES-on-ES content.")


def main():
    reg = pd.read_parquet(REG_PATH)
    reg = reg.reset_index() if reg.index.name else reg
    reg["date"] = pd.to_datetime(reg["date"]).dt.strftime("%Y-%m-%d")
    cfg = M.StrategyConfig(session_anchor="rth", rth_only=True)
    print("computing MNQ per-session realized measures (streaming)...")
    mnq = session_measures(M.resolve_sources(MNQ_DIR), cfg)
    print(f"  MNQ sessions with measures: {len(mnq)}")
    df = mnq.merge(reg[["date", "net_gex", "score", "regime"]], on="date", how="inner")
    analyze(df)


if __name__ == "__main__":
    main()
