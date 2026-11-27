"""Two checks that decide whether the EB-L rule is real or fitted.

1. Variance ratio measured WITHIN a contract only, so roll splicing cannot create
   artificial reversion.
2. Parameter stability: if the edge only exists at one magic z-threshold, it is
   curve-fitted noise.
"""
import itertools
import numpy as np
import pandas as pd

from fetch import main_contract_spread
from screen import spread_frame, backtest, CACHE


def vr_within(a, b, q):
    """Pool each contract's own spread, compute VR there, average."""
    rows = main_contract_spread(a, b, CACHE)
    df = pd.DataFrame(rows)
    segs, cur = [], []
    prev = None
    for _, r in df.iterrows():
        if prev is not None and r.ca != prev:
            if len(cur) > q + 10:
                segs.append(np.array(cur))
            cur = []
        cur.append(r["pa"] - r["pb"])
        prev = r.ca
    if len(cur) > q + 10:
        segs.append(np.array(cur))

    def vr(x):
        d = np.diff(x)
        v1 = np.var(d, ddof=1)
        dq = pd.Series(d).rolling(q).sum().dropna().values
        return np.var(dq, ddof=1) / (q * v1) if v1 > 0 and len(dq) > 2 else np.nan

    vals = [vr(x) for x in segs]
    vals = [v for v in vals if not np.isnan(v)]
    return np.mean(vals) if vals else np.nan, len(vals)


def sweep(df):
    res = []
    for win, ent, ex, hold in itertools.product(
            [60, 90, 120, 180], [-1.5, -1.75, -2.0, -2.25, -2.5],
            [-0.25, -0.5, -0.75, 0.0], [30, 60, 90]):
        if len(df) < win + 100:
            continue
        trades, pnl, _ = backtest(df, win=win, entry=ent, exit_=ex, max_hold=hold)
        if not pnl:
            continue
        pnl = np.array(pnl)
        res.append(dict(win=win, ent=ent, ex=ex, hold=hold, n=len(pnl),
                        wr=(pnl > 0).mean(), tot=pnl.sum(), avg=pnl.mean()))
    return pd.DataFrame(res)


def main():
    for pair in [("EB", "L"), ("L", "PP"), ("SF", "SM"), ("RB", "HC")]:
        print(f"\n{'='*58}\n{pair[0]}-{pair[1]}")
        for q in (5, 10, 20):
            v, k = vr_within(*pair, q)
            print(f"  合约内 VR({q:>2}) = {v:>5.2f}  (n={k}个合约; <1均值回复, 1随机游走)")

    df = spread_frame("EB", "L")
    print(f"\n{'='*58}\nEB-L 参数稳定性 (共{len(df)}天)")
    r = sweep(df)
    print(f"  测试了 {len(r)} 组参数")
    print(f"  盈利组数: {(r.tot > 0).sum()}/{len(r)}  ({(r.tot>0).mean()*100:.0f}%)")
    print(f"  累计盈亏中位数: {r.tot.median():.0f}元   最好: {r.tot.max():.0f}   最差: {r.tot.min():.0f}")
    print(f"  交易笔数中位数: {r.n.median():.0f}")
    print("\n  按入场阈值汇总:")
    print(r.groupby("ent").agg(组数=("n", "size"), 盈利占比=("tot", lambda x: (x > 0).mean()),
                               累计中位=("tot", "median"), 笔数中位=("n", "median")).round(2))
    print("\n  按回看窗口汇总:")
    print(r.groupby("win").agg(组数=("n", "size"), 盈利占比=("tot", lambda x: (x > 0).mean()),
                               累计中位=("tot", "median"), 笔数中位=("n", "median")).round(2))

    print("\n  基准参数 (win=120, ent=-2.0, exit=-0.5, hold=60) 在全表中的排名:")
    base = r[(r.win == 120) & (r.ent == -2.0) & (r.ex == -0.5) & (r.hold == 60)]
    if len(base):
        b = base.iloc[0]
        rank = (r.tot > b.tot).sum() + 1
        print(f"    累计 {b.tot:.0f}元, 第 {rank}/{len(r)} 名 (前 {rank/len(r)*100:.0f}%)")

    print("\n  EB-L 逐笔:")
    trades, pnl, _ = backtest(df)
    for (a, b, d, h), p in zip(trades, pnl):
        print(f"    {a} → {b}  价差变动{d:>+6.0f}点  持有{h:>3}日  {p:>+7.0f}元")


if __name__ == "__main__":
    main()
