"""Side-by-side validation of the gamma->realized-vol signal across instruments/windows.
Reuses gamma_predicts_vol.session_measures so vol is computed identically everywhere.

Each dataset is a token  LABEL:DATADIR[:GAMMAPARQUET]
  - same gamma + different instrument (e.g. MES Jan-May) = INSTRUMENT validation (ES-on-ES vs ES-on-NQ)
  - different gamma+dates (e.g. a 2nd window)           = TIME validation (the overfit test)

Usage:
  python validate_gamma_vol.py "MNQ:../GLBX_Jan26_May26/" "MES:../MES_Jan26_May26/"
  (defaults to those two if no args)
"""
import sys
import numpy as np
import pandas as pd
from scipy import stats
import common as M
import gamma_predicts_vol as gpv

DEFAULT = ["MNQ:../GLBX_Jan26_May26/:./gamma_cache/es_gamma_regime.parquet",
           "MES:../MES_Jan26_May26/:./gamma_cache/es_gamma_regime.parquet"]
GAMMA_DEFAULT = "./gamma_cache/es_gamma_regime.parquet"


def load_regime(path):
    reg = pd.read_parquet(path)
    reg = reg.reset_index() if reg.index.name else reg
    reg["date"] = pd.to_datetime(reg["date"]).dt.strftime("%Y-%m-%d")
    return reg[["date", "net_gex", "score", "regime"]]


def _sp(a, b):
    m = a.notna() & b.notna()
    return stats.spearmanr(a[m], b[m]) if m.sum() >= 5 else (np.nan, np.nan)


def metrics(label, data_dir, gamma_path, cfg):
    reg = load_regime(gamma_path)
    meas = gpv.session_measures(M.resolve_sources(data_dir), cfg)
    df = meas.merge(reg, on="date", how="inner").sort_values("date").reset_index(drop=True)
    df = df.assign(_sig=df["score"].fillna(df["net_gex"]))
    order = [r for r in (-1, 0, 1) if r in df["regime"].unique()]
    m_rv = df.groupby("regime")["rv"].mean()
    mono = len(order) == 3 and m_rv[-1] < m_rv[0] < m_rv[1]
    rho_rv, p_rv = _sp(df["_sig"], df["rv"])
    kw_p = (stats.kruskal(*[df[df["regime"] == r]["rv"].values for r in order])[1]
            if len(order) > 1 else np.nan)
    d = df.copy()
    d["rv_lag"] = d["rv"].shift(1)
    d = d.dropna(subset=["rv_lag", "_sig", "rv"])
    part_rho = part_p = ac = np.nan
    if len(d) > 10:
        def resid(y, x):
            ry, rx = stats.rankdata(y), stats.rankdata(x)
            return ry - np.polyval(np.polyfit(rx, ry, 1), rx)
        part_rho, part_p = stats.spearmanr(resid(d["_sig"].values, d["rv_lag"].values),
                                           resid(d["rv"].values, d["rv_lag"].values))
        ac = stats.spearmanr(d["rv"], d["rv_lag"])[0]
    if mono and part_p == part_p and part_p < 0.05 and part_rho < 0:
        verdict = "SURVIVES persistence"
    elif mono and kw_p == kw_p and kw_p < 0.05:
        verdict = "monotonic but rides persistence"
    else:
        verdict = "no signal"
    return dict(label=label, n=len(df), rv_m1=m_rv.get(-1, np.nan), rv_0=m_rv.get(0, np.nan),
                rv_p1=m_rv.get(1, np.nan),
                ratio=(m_rv.get(1, np.nan) / m_rv.get(-1, np.nan)) if m_rv.get(-1) else np.nan,
                mono=mono, rho_rv=rho_rv, p_rv=p_rv, kw_p=kw_p,
                part_rho=part_rho, part_p=part_p, ac=ac, verdict=verdict)


def _fmt(v, f):
    return "  n/a" if (isinstance(v, float) and np.isnan(v)) else format(v, f)


def tabulate(results):
    cols = [r["label"] for r in results]
    w = (max(26, *(len(c) for c in cols), *(len(r["verdict"]) for r in results)) + 2
         if cols else 28)
    rows = [
        ("paired sessions", "n", "d"),
        ("rv  -1 (balanced,+GEX)", "rv_m1", ".5f"),
        ("rv   0 (neutral)", "rv_0", ".5f"),
        ("rv  +1 (trend,-GEX)", "rv_p1", ".5f"),
        ("vol ratio  +1 / -1", "ratio", ".2f"),
        ("rv monotonic -1<0<+1", "mono", ""),
        ("Spearman(sig,rv) rho", "rho_rv", "+.3f"),
        ("                  p", "p_rv", ".3f"),
        ("Kruskal-Wallis p (rv)", "kw_p", ".3f"),
        ("PARTIAL rho (| rv_lag)", "part_rho", "+.3f"),
        ("            p", "part_p", ".3f"),
        ("rv autocorrelation", "ac", "+.3f"),
    ]
    head = "metric".ljust(24) + "".join(c.rjust(w) for c in cols)
    print("\n" + head)
    print("-" * len(head))
    for name, key, fmt in rows:
        line = name.ljust(24)
        for r in results:
            v = r[key]
            cell = str(v) if fmt == "" else _fmt(v, fmt)
            line += cell.rjust(w)
        print(line)
    print("-" * len(head))
    vline = "VERDICT".ljust(24) + "".join(r["verdict"].rjust(w) for r in results)
    print(vline)

    # cross-dataset read
    surv = [r for r in results if r["verdict"].startswith("SURVIVES")]
    print()
    if len(surv) == len(results) and len(results) > 1:
        print("=> Reproduces across all datasets: the gamma->vol signal is robust to instrument/window.")
    elif surv:
        print(f"=> Holds in {len(surv)}/{len(results)}: {', '.join(r['label'] for r in surv)}. "
              "Partial reproduction — keep validating before trusting.")
    else:
        print("=> Does NOT survive persistence in any dataset here. Treat as no standalone edge.")
    # instrument note if MES present and stronger
    by = {r["label"]: r for r in results}
    mn = next((r for r in results if "MNQ" in r["label"].upper() or "NQ" in r["label"].upper()), None)
    me = next((r for r in results if "MES" in r["label"].upper() or r["label"].upper().startswith("ES")), None)
    if mn and me and not np.isnan(mn["part_rho"]) and not np.isnan(me["part_rho"]):
        if abs(me["part_rho"]) > abs(mn["part_rho"]):
            print(f"   ES-on-ES (MES partial {me['part_rho']:+.3f}) is STRONGER than ES-on-NQ "
                  f"(MNQ {mn['part_rho']:+.3f}) -- consistent with the gamma being an ES signal.")
        else:
            print(f"   MES partial ({me['part_rho']:+.3f}) is not stronger than MNQ "
                  f"({mn['part_rho']:+.3f}) -- the effect isn't cleaner on its own underlying; note that.")


def main():
    tokens = sys.argv[1:] or DEFAULT
    cfg = M.StrategyConfig(session_anchor="rth", rth_only=True)
    results = []
    for tok in tokens:
        parts = tok.split(":")
        label, data_dir = parts[0], parts[1]
        gamma_path = parts[2] if len(parts) > 2 else GAMMA_DEFAULT
        print(f"[{label}] streaming {data_dir} ...")
        results.append(metrics(label, data_dir, gamma_path, cfg))
    tabulate(results)


if __name__ == "__main__":
    main()
