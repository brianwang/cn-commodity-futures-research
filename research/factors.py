"""Cross-sectional factor survey across Chinese commodity futures.

Same panel, same execution rules, same cost model for every factor, so the
comparison is fair. Each factor ranks varieties, goes long the top and short the
bottom, rebalances monthly, and is scored on the identical statistics.

Factors:
  mom_ts     time-series momentum (own 12m return sign)
  mom_xs     cross-sectional momentum (12-1m return rank)
  carry      roll yield: more backwardated = higher expected return
  basis      spot minus futures (needs akshare, optional)
  lowvol     low realised volatility
  reversal   short-term (1m) reversal
"""
import os, pickle
import numpy as np
import pandas as pd

from tsmom import build_panel, stats

HERE = os.path.dirname(os.path.abspath(__file__))
panel = build_panel()

# ---- carry panel: front adjacent spread, annualised -------------------------
cal = pickle.load(open(os.path.join(HERE, "data", "calendar.pkl"), "rb"))


def carry_panel():
    """One carry number per variety per day: the nearest liquid adjacent pair."""
    rows = []
    for (n, f), g in cal.groupby(["near", "far"]):
        pass
    # front pair = the pair whose near leg expires soonest on that date
    cal2 = cal.sort_values(["date", "near"])
    front = cal2.groupby("date").first().reset_index()
    # that gives the earliest-expiring near leg across ALL varieties -- rebuild per variety
    front = (cal.sort_values(["sym", "date", "near"])
                .groupby(["sym", "date"]).first().reset_index())
    p = front.pivot(index="date", columns="sym", values="carry_ann")
    return p


carry_p = carry_panel()


def rank_weights(sig, top=0.3):
    """Long top fraction, short bottom fraction, equal weight within each side."""
    r = sig.rank(axis=1, pct=True)
    w = pd.DataFrame(0.0, index=sig.index, columns=sig.columns)
    w[r >= 1 - top] = 1.0
    w[r <= top] = -1.0
    n = w.abs().sum(axis=1).replace(0, np.nan)
    return w.div(n, axis=0).fillna(0)


def run_factor(sig, ret, hold=21, cost_bp=3.0, top=0.3):
    sig = sig.reindex(index=ret.index, columns=ret.columns)
    w = rank_weights(sig, top)
    mask = (np.arange(len(w)) % hold == 0)[:, None] & np.ones((1, w.shape[1]), bool)
    w = w.where(mask).ffill().fillna(0)
    pos = w.shift(1).fillna(0)
    gross = (pos * ret).sum(axis=1)
    turn = pos.diff().abs().sum(axis=1)
    net = gross - turn * cost_bp / 1e4
    return net.dropna(), pos


def zsafe(df, win=252):
    ma = df.rolling(win, min_periods=60).mean()
    sd = df.rolling(win, min_periods=60).std()
    return (df - ma) / sd


def main():
    ret = panel
    idx = ret.index
    # signals (all computed from data at t, position taken at t+1)
    r1 = (1 + ret.fillna(0)).cumprod()
    signals = {
        "mom_xs (12-1月动量)": r1 / r1.shift(252) - 1 - (r1 / r1.shift(21) - 1),
        "mom_xs (6-1月动量)": r1 / r1.shift(126) - 1 - (r1 / r1.shift(21) - 1),
        "reversal (1月反转)": -(r1 / r1.shift(21) - 1),
        "lowvol (低波动)": -ret.rolling(60).std(),
        "carry (展期收益)": -carry_p.reindex(idx).ffill(),
    }

    print(f"面板 {ret.shape[1]} 品种, {idx.min()} -> {idx.max()}\n")
    print(f"{'因子':<22}{'年化':>8}{'波动':>7}{'Sharpe':>8}{'NW-t':>7}{'回撤':>9}{'累计':>8}")
    print("-" * 70)
    results = {}
    for name, sig in signals.items():
        net, pos = run_factor(sig, ret)
        s = stats(net)
        if s.get("n", 0) < 100:
            print(f"{name:<22} 数据不足")
            continue
        results[name] = (net, s)
        print(f"{name:<22}{s['ann']*100:>7.1f}%{s['vol']*100:>6.1f}%{s['sharpe']:>8.2f}"
              f"{s['t']:>7.2f}{s['maxdd']*100:>8.1f}%{s['total']*100:>7.1f}%")

    print("\n=== 分年度 (Sharpe 稳定的因子才有意义) ===")
    hdr = "因子".ljust(22)
    years = sorted({d[:4] for d in idx})
    print(hdr + "".join(f"{y:>7}" for y in years))
    for name, (net, _) in results.items():
        line = f"{name:<22}"
        for y in years:
            sub = net[net.index.str[:4] == y]
            line += f"{((1+sub).prod()-1)*100:>6.1f}%" if len(sub) > 5 else f"{'-':>7}"
        print(line)

    print("\n=== 前后两段 ===")
    mid = idx[len(idx) // 2]
    for name, (net, _) in results.items():
        a, b = net.loc[:mid], net.loc[mid:]
        sa, sb = stats(a), stats(b)
        print(f"  {name:<22} 前半 Sharpe {sa['sharpe']:>5.2f}  后半 {sb['sharpe']:>5.2f}")


if __name__ == "__main__":
    main()
