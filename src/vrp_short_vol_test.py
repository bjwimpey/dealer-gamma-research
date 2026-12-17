"""Is the variance risk premium being paid richly enough to justify bearing the tail?

Simulates a constant-vega SHORT variance position on the ES chain: you sell implied, you pay
realized. Measures the premium AND -- the part that matters -- the tail: worst single day in
units of daily carry, max drawdown, skew, and whether losses concentrate on short-gamma days
(the gamma signal's real job: a risk dial, not a trade). Uses FULL-session (globex) realized
vol so overnight moves -- where short-vol blowups actually happen -- are captured. Flags windows
that contained no spike (a smooth curve there is survivorship, not safety). No free-money framing.

  LABEL:INSTRUMENT_DIR:GAMMA_CACHE_DIR
  python vrp_short_vol_test.py "MES Jan-May:../MES_Jan26_May26:./gamma_cache_jan_may" \
                               "MES Jun-Dec:../MES_Jun25_Dec25:./gamma_cache" \
                               "MNQ Jun-Dec:../MNQ_Jun25_Dec25:./gamma_cache"
"""
import sys
import numpy as np
import pandas as pd
from scipy import stats
import gamma_regime as G
import gamma_predicts_vol as gpv
import common as M
import realized_vs_implied as RVI

ANN = np.sqrt(252.0)
SPIKE_FLAG = 2.5          # max(rv)/median(rv) below this => sample held no real vol event


def build(label, instr_dir, gamma_dir):
    cg = G.GammaConfig(cache_dir=gamma_dir)
    defs, ost, fst = G.load_cached(cg)
    chain = G.build_daily_chain(defs, ost, fst, cg)
    chain["iv"] = G.implied_vol_black76(chain["opt_settle"].values, chain["F"].values,
                                        chain["K"].values, chain["T"].values, cg.rate,
                                        chain["is_call"].values)
    atm = RVI.atm_iv_by_day(chain, cg)
    reg = pd.read_parquet(f"{gamma_dir}/es_gamma_regime.parquet")
    reg = reg.reset_index() if reg.index.name else reg
    reg["date"] = pd.to_datetime(reg["date"]).dt.strftime("%Y-%m-%d")
    # FULL-session realized vol (globex, no RTH filter) -> captures overnight tail
    cfg_g = M.StrategyConfig(session_anchor="globex", rth_only=False)
    rv = gpv.session_measures(M.resolve_sources(instr_dir), cfg_g)
    df = (rv.merge(reg[["date", "net_gex", "score", "regime"]], on="date")
            .merge(atm[["date", "atm_iv"]], on="date").sort_values("date").reset_index(drop=True))
    df["iv_fc"] = df["atm_iv"].shift(1) / ANN                     # sell at prior-close implied (1-day)
    df = df.dropna(subset=["iv_fc", "rv"]).copy()
    # short variance-swap P&L, vega-normalized to ~vol points:  (K_var - RV^2) / (2*K_vol)
    df["vrp_vol"] = df["iv_fc"] - df["rv"]                        # statistical premium (vol pts)
    df["pnl"] = (df["iv_fc"] ** 2 - df["rv"] ** 2) / (2.0 * df["iv_fc"])   # convex short-vol P&L
    return df


def _maxdd(curve):
    peak = np.maximum.accumulate(curve)
    return float((curve - peak).min())


def metrics(label, df):
    pnl = df["pnl"].values
    mean_d = float(pnl.mean())
    carry_ann = mean_d * 252.0
    sharpe = float(mean_d / (pnl.std() + 1e-12) * ANN)
    worst = float(pnl.min())
    worst_in_carry = abs(worst) / mean_d if mean_d > 0 else float("nan")  # days of carry the worst day erases
    dd = _maxdd(np.cumsum(pnl))
    dd_in_carry = abs(dd) / mean_d if mean_d > 0 else float("nan")
    skew = float(stats.skew(pnl))
    spike = float(df["rv"].max() / (df["rv"].median() + 1e-12))
    # regime conditioning: where do the losses live?
    g = df.groupby("regime")["pnl"]
    pnl_m1, pnl_p1 = float(g.mean().get(-1, np.nan)), float(g.mean().get(1, np.nan))
    worst_m1 = float(df[df["regime"] == -1]["pnl"].min()) if (df["regime"] == -1).any() else np.nan
    worst_p1 = float(df[df["regime"] == 1]["pnl"].min()) if (df["regime"] == 1).any() else np.nan
    # which regime owns the single worst day
    worst_regime = int(df.loc[df["pnl"].idxmin(), "regime"])
    return dict(label=label, n=len(df), mean_vrp_vol=float(df["vrp_vol"].mean()),
                pct_pos=float((df["vrp_vol"] > 0).mean()), carry_ann=carry_ann, sharpe=sharpe,
                worst=worst, worst_in_carry=worst_in_carry, dd=dd, dd_in_carry=dd_in_carry,
                skew=skew, spike=spike, pnl_m1=pnl_m1, pnl_p1=pnl_p1,
                worst_m1=worst_m1, worst_p1=worst_p1, worst_regime=worst_regime)


def _f(v, fmt):
    return "  n/a" if (isinstance(v, float) and (np.isnan(v) or np.isinf(v))) else format(v, fmt)


def report(res):
    cols = [r["label"] for r in res]
    w = max(26, *(len(c) for c in cols)) + 2
    rows = [
        ("paired sessions", "n", "d"),
        ("PREMIUM", None, None),
        ("  mean VRP (implied-realized)", "mean_vrp_vol", "+.5f"),
        ("  % days premium positive", "pct_pos", ".1%"),
        ("  carry, annualized (vol-pt)", "carry_ann", "+.4f"),
        ("  Sharpe (annualized)", "sharpe", "+.2f"),
        ("TAIL  (the real cost)", None, None),
        ("  worst single day", "worst", ".5f"),
        ("  worst day = N days carry", "worst_in_carry", ".1f"),
        ("  max drawdown", "dd", ".5f"),
        ("  maxDD = N days carry", "dd_in_carry", ".1f"),
        ("  skew (want to see <<0)", "skew", "+.2f"),
        ("  vol spike ratio (max/med)", "spike", ".2f"),
        ("GAMMA RISK DIAL", None, None),
        ("  mean P&L on -1 (balanced)", "pnl_m1", "+.5f"),
        ("  mean P&L on +1 (shortgam)", "pnl_p1", "+.5f"),
        ("  worst day on +1", "worst_p1", ".5f"),
        ("  regime of single worst day", "worst_regime", "+d"),
    ]
    head = "metric".ljust(30) + "".join(c.rjust(w) for c in cols)
    print("\n" + head)
    print("-" * len(head))
    for name, key, fmt in rows:
        if key is None:
            print(name)
            continue
        print(name.ljust(30) + "".join(_f(r[key], fmt).rjust(w) for r in res))
    print("-" * len(head))

    print("\n================  VERDICT  ================")
    for r in res:
        pos_vrp = r["mean_vrp_vol"] > 0
        pos_carry = r["carry_ann"] > 0
        if pos_vrp and pos_carry:
            prem = (f"premium paid AND survived the tail in-sample: VRP +{r['mean_vrp_vol']:.4f} vol "
                    f"({r['pct_pos']:.0%} of days), net carry +{r['carry_ann']:.3f}/yr, Sharpe {r['sharpe']:+.1f}")
            tail = (f"but ONE worst day erases {r['worst_in_carry']:.0f} days of carry, "
                    f"maxDD {r['dd_in_carry']:.0f} days, skew {r['skew']:+.1f} -- that is the price of the carry")
        elif pos_vrp and not pos_carry:
            prem = (f"** THE TRAP, VISIBLE IN YOUR OWN DATA: statistical premium is POSITIVE "
                    f"(+{r['mean_vrp_vol']:.4f} vol, {r['pct_pos']:.0%} of days) but the CONVEX TAIL already")
            tail = (f"made the actual P&L NEGATIVE in-sample (carry {r['carry_ann']:+.3f}/yr, Sharpe "
                    f"{r['sharpe']:+.1f}, skew {r['skew']:+.1f}). IV > RV almost every day, yet selling it LOST.")
        else:
            prem = f"premium NEGATIVE ({r['mean_vrp_vol']:+.4f} vol) -- realized exceeded implied, selling vol LOST"
            tail = f"(carry {r['carry_ann']:+.3f}/yr, skew {r['skew']:+.1f})"
        spikeflag = "" if r["spike"] >= SPIKE_FLAG else "  [!] NO vol spike in this window — smooth = survivorship, not safety"
        dial = ""
        if not np.isnan(r["pnl_p1"]) and not np.isnan(r["pnl_m1"]):
            if r["pnl_p1"] < r["pnl_m1"]:
                dial = (f"  gamma dial WORKS: losses concentrate on +1 short-gamma days "
                        f"(mean {r['pnl_p1']:+.4f} vs {r['pnl_m1']:+.4f}); worst day was regime {r['worst_regime']:+d}")
            else:
                dial = (f"  gamma dial WEAK here: +1 not worse than -1 "
                        f"({r['pnl_p1']:+.4f} vs {r['pnl_m1']:+.4f})")
        print(f"  {r['label']}:")
        print(f"     {prem}")
        if tail:
            print(f"     {tail}")
        print(f"    {dial}{spikeflag}")

    any_neg = any(r["mean_vrp_vol"] <= 0 for r in res)
    any_nospike = any(r["spike"] < SPIKE_FLAG for r in res)
    print("\n  BOTTOM LINE:")
    print("  The variance risk premium is the most durable structural edge in liquid markets, but it")
    print("  is INSURANCE, not alpha: you collect small carry most days and pay a convex tail on the")
    print("  rare ones. The numbers above quantify exactly that trade for your windows.")
    if any_nospike:
        print("  [!] At least one window contained NO vol spike. A smooth short-vol curve there is")
        print("      SURVIVORSHIP, not evidence of safety -- the disaster simply didn't occur in-sample.")
        print("      Do NOT extrapolate the Sharpe; size for a spike that ISN'T in this data (1987/2018/2020).")
    if any_neg:
        print("  [!] In at least one window the premium was NEGATIVE -- realized exceeded implied and")
        print("      selling vol LOST. The premium is an average, not a guarantee, even before the tail.")
    print("  Only viable harvest: DEFINED-RISK structures (spreads, not naked), sized for the worst")
    print("  day above, capital unleveraged enough to survive giving back N days of carry at once, and")
    print("  the gamma dial used to stand down on short-gamma days IF it flags the losses (see above).")
    print("==========================================")


def main():
    tokens = sys.argv[1:]
    if not tokens:
        print('usage: python vrp_short_vol_test.py "LABEL:INSTR_DIR:GAMMA_CACHE_DIR" [...]')
        return
    res = []
    for tok in tokens:
        label, instr_dir, gamma_dir = tok.split(":")
        print(f"[{label}] building chain IV from {gamma_dir} + streaming {instr_dir} (globex) ...")
        res.append(metrics(label, build(label, instr_dir, gamma_dir)))
    report(res)


if __name__ == "__main__":
    main()
