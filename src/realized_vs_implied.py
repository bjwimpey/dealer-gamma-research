"""Is the gamma->vol effect already PRICED INTO options, or is it a tradeable vol edge?

Compares, per session and conditioned on the gamma regime:
  - realized vol on day D (RTH, from 1-min returns)
  - implied vol the market priced at the START of day D (near-term ATM IV from the prior
    settlement chain, de-annualized) -- the market's OWN forecast, known before D opens.

THE decisive test (scale-invariant, rank-based): partial Spearman(realized, gamma | implied).
  Does the gamma label predict realized vol BEYOND what implied vol already forecast?
   - not significant  -> IV already prices the gamma effect -> NO vol edge (risk-mgmt only)
   - significant & neg -> market under-prices vol on short-gamma days -> LONG-vol edge
   - significant & pos -> market over-prices -> SHORT-vol edge

Each dataset:  LABEL:INSTRUMENT_DIR:GAMMA_CACHE_DIR
  python realized_vs_implied.py "MES Jan-May:../MES_Jan26_May26:./gamma_cache_jan_may" \
                                "MES Jun-Dec:../MES_Jun25_Dec25:./gamma_cache"
"""
import sys
import numpy as np
import pandas as pd
from scipy import stats
import gamma_regime as G
import gamma_predicts_vol as gpv
import common as M

ANN = np.sqrt(252.0)            # trading days/yr: de-annualize implied to a 1-session vol


def atm_iv_by_day(chain, cfg, dte_lo=1, dte_hi=7, n_strikes=2):
    """Near-term ATM implied vol per settlement date: nearest expiry in [dte_lo,dte_hi] DTE
    (skips 0DTE degeneracy), average IV of the n_strikes nearest-to-F calls and puts."""
    c = chain.copy()
    c["dte"] = c["T"] * 365.0
    c = c[(c["dte"] >= dte_lo) & (c["dte"] <= dte_hi) & np.isfinite(c["iv"]) & (c["iv"] > 0)]
    rows = []
    for date, g in c.groupby("date"):
        exp0 = g.loc[g["dte"].idxmin(), "expiry"]          # nearest qualifying expiry
        ge = g[g["expiry"] == exp0]
        F = float(ge["F"].iloc[0])
        ge = ge.assign(dist=(ge["K"] - F).abs())
        ivs = []
        for is_call in (True, False):
            ivs += ge[ge["is_call"] == is_call].nsmallest(n_strikes, "dist")["iv"].tolist()
        if ivs:
            rows.append(dict(date=str(date), atm_iv=float(np.mean(ivs)), dte=float(ge["dte"].iloc[0])))
    return pd.DataFrame(rows)


def partial_spearman(y, x, controls):
    """Spearman partial correlation of y,x controlling for a list of `controls` (rank-based)."""
    R = stats.rankdata
    Y, X = R(y), R(x)
    C = np.column_stack([R(c) for c in controls] + [np.ones(len(y))])
    by = np.linalg.lstsq(C, Y, rcond=None)[0]
    bx = np.linalg.lstsq(C, X, rcond=None)[0]
    return stats.spearmanr(Y - C @ by, X - C @ bx)


def build_dataset(label, instr_dir, gamma_cache_dir, cfg_s):
    cg = G.GammaConfig(cache_dir=gamma_cache_dir)
    defs, ost, fst = G.load_cached(cg)
    chain = G.build_daily_chain(defs, ost, fst, cg)
    chain["iv"] = G.implied_vol_black76(chain["opt_settle"].values, chain["F"].values,
                                        chain["K"].values, chain["T"].values, cg.rate,
                                        chain["is_call"].values)
    atm = atm_iv_by_day(chain, cg)
    reg = pd.read_parquet(f"{gamma_cache_dir}/es_gamma_regime.parquet")
    reg = reg.reset_index() if reg.index.name else reg
    reg["date"] = pd.to_datetime(reg["date"]).dt.strftime("%Y-%m-%d")
    rv = gpv.session_measures(M.resolve_sources(instr_dir), cfg_s)
    df = (rv.merge(reg[["date", "net_gex", "score", "regime"]], on="date")
            .merge(atm[["date", "atm_iv"]], on="date")
            .sort_values("date").reset_index(drop=True))
    df["sig"] = df["score"].fillna(df["net_gex"])
    df["iv_fc"] = df["atm_iv"].shift(1) / ANN          # forecast known at start of D = D-1 ATM IV
    df["rv_lag"] = df["rv"].shift(1)
    d = df.dropna(subset=["iv_fc", "rv", "sig", "rv_lag"]).copy()
    d["ratio"] = d["rv"] / d["iv_fc"]
    return d


def metrics(label, d):
    order = [r for r in (-1, 0, 1) if r in d["regime"].unique()]
    gr = d.groupby("regime")
    rv_m = gr["rv"].mean()
    iv_m = gr["iv_fc"].mean()
    ratio_m = gr["ratio"].mean()
    rho_ratio, p_ratio = stats.spearmanr(d["sig"], d["ratio"])
    kw_ratio = (stats.kruskal(*[d[d["regime"] == r]["ratio"].values for r in order])[1]
                if len(order) > 1 else np.nan)
    a_rho, a_p = partial_spearman(d["rv"].values, d["sig"].values, [d["iv_fc"].values])
    s_rho, s_p = partial_spearman(d["rv"].values, d["sig"].values,
                                  [d["iv_fc"].values, d["rv_lag"].values])
    if a_p < 0.05 and a_rho < 0:
        verdict = "EDGE: realized beats implied (long-vol)"
    elif a_p < 0.05 and a_rho > 0:
        verdict = "EDGE: implied over-prices (short-vol)"
    else:
        verdict = "PRICED IN (risk-mgmt only)"
    return dict(label=label, n=len(d),
                rv_m1=rv_m.get(-1, np.nan), rv_p1=rv_m.get(1, np.nan),
                iv_m1=iv_m.get(-1, np.nan), iv_p1=iv_m.get(1, np.nan),
                ratio_m1=ratio_m.get(-1, np.nan), ratio_0=ratio_m.get(0, np.nan),
                ratio_p1=ratio_m.get(1, np.nan),
                rho_ratio=rho_ratio, p_ratio=p_ratio, kw_ratio=kw_ratio,
                alpha_rho=a_rho, alpha_p=a_p, strict_rho=s_rho, strict_p=s_p, verdict=verdict)


def _f(v, fmt):
    return "  n/a" if (isinstance(v, float) and np.isnan(v)) else format(v, fmt)


def tabulate(res):
    cols = [r["label"] for r in res]
    w = max(28, *(len(c) for c in cols), *(len(r["verdict"]) for r in res)) + 2
    rows = [
        ("paired sessions", "n", "d"),
        ("realized vol  -1 / +1", None, None),
        ("   realized -1 (balanced)", "rv_m1", ".5f"),
        ("   realized +1 (trend)", "rv_p1", ".5f"),
        ("implied(fc) -1 / +1", None, None),
        ("   implied  -1 (balanced)", "iv_m1", ".5f"),
        ("   implied  +1 (trend)", "iv_p1", ".5f"),
        ("realized/implied ratio", None, None),
        ("   ratio -1 (balanced)", "ratio_m1", ".3f"),
        ("   ratio  0 (neutral)", "ratio_0", ".3f"),
        ("   ratio +1 (trend)", "ratio_p1", ".3f"),
        ("Spearman(sig,ratio) rho", "rho_ratio", "+.3f"),
        ("                    p", "p_ratio", ".3f"),
        ("** ALPHA partial(rv,sig|iv)", "alpha_rho", "+.3f"),
        ("            p", "alpha_p", ".3f"),
        ("   strict (|iv,rv_lag) rho", "strict_rho", "+.3f"),
        ("            p", "strict_p", ".3f"),
    ]
    head = "metric".ljust(28) + "".join(c.rjust(w) for c in cols)
    print("\n" + head)
    print("-" * len(head))
    for name, key, fmt in rows:
        if key is None:
            print(name)
            continue
        line = name.ljust(28) + "".join(_f(r[key], fmt).rjust(w) for r in res)
        print(line)
    print("-" * len(head))
    print("VERDICT".ljust(28) + "".join(r["verdict"].rjust(w) for r in res))
    print("\nReading: the ALPHA line is decisive and scale-invariant. If it's NOT significant,")
    print("implied vol already embeds the gamma effect -> the signal is risk-management, not alpha.")
    print("If significant & negative, realized outruns implied on short-gamma days -> a long-vol edge.")
    print("(ratio level <1 is expected: realized is RTH-only vs a full-day annualized implied; the")
    print(" across-regime change and the partial-correlation are what matter, not the absolute level.)")


def main():
    tokens = sys.argv[1:]
    if not tokens:
        print("usage: python realized_vs_implied.py \"LABEL:INSTR_DIR:GAMMA_CACHE_DIR\" [...]")
        return
    cfg_s = M.StrategyConfig(session_anchor="rth", rth_only=True)
    res = []
    for tok in tokens:
        label, instr_dir, gamma_dir = tok.split(":")
        print(f"[{label}] building chain IV from {gamma_dir} + streaming {instr_dir} ...")
        res.append(metrics(label, build_dataset(label, instr_dir, gamma_dir, cfg_s)))
    tabulate(res)


if __name__ == "__main__":
    main()
