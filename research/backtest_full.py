"""Run every reliability test on the EB-L rule and print one verdict table."""
import numpy as np
import pandas as pd

from screen import spread_frame, CACHE
from engine import (engine, metrics, show, zscore_adjusted, zscore_within_contract,
                    TICK_VALUE, LOT_MULT)

CAPITAL = 50000.0
rng = np.random.default_rng(11)

PAIRS = [("EB", "L"), ("EB", "PP"), ("L", "PP"), ("RB", "HC"), ("Y", "P"), ("Y", "OI"),
         ("P", "OI"), ("M", "RM"), ("C", "CS"), ("SA", "FG"), ("SF", "SM"), ("JM", "J"),
         ("BU", "FU"), ("TA", "EG"), ("V", "PP")]


def prep(a, b):
    df = spread_frame(a, b)
    df = df.reset_index(drop=True)
    return df


def years_of(df):
    return (pd.to_datetime(df.d.iloc[-1]) - pd.to_datetime(df.d.iloc[0])).days / 365.25


def add_mae(tr, s):
    out = []
    for _, t in tr.iterrows():
        seg = s[int(t.name):]
        # indices are positional already
        out.append(t)
    return tr


def mae_stats(df, tr):
    s = df.s.values
    idx = {d: i for i, d in enumerate(df.d.values)}
    vals = []
    for _, t in tr.iterrows():
        i, j = idx[t.entry_date], idx[t.exit_date]
        seg = s[i:j + 1]
        if len(seg) < 1:
            continue
        vals.append((seg.min() - seg[0]))
    return np.array(vals)


def main():
    df = prep("EB", "L")
    s = df.s.values
    contracts = df.ca.values
    dates = df.d.values
    Y = years_of(df)

    print("=" * 96)
    print("A. 基准回测 (z<-2.0 入, z>-0.5 / 60日 / 换月 出, 成本40元/对, 本金5万)")
    print("=" * 96)
    z = zscore_adjusted(s, 120)
    tr = engine(s, z, contracts, dates=dates)
    m = metrics(tr, CAPITAL, Y)
    show("EB-L 基准", m)
    print("\n  逐笔明细:")
    print(f"  {'入场':<12}{'出场':<12}{'点数':>7}{'持有':>5}{'盈亏':>8}  原因")
    for _, t in tr.iterrows():
        print(f"  {t.entry_date}  {t.exit_date}  {t.points:>+7.0f}{t.hold:>5}"
              f"{t.pnl:>8.0f}  {t.reason}")

    print("\n" + "=" * 96)
    print("B. 无拼接版本 (每个合约用自身历史算 z, 完全不依赖换月调整)")
    print("=" * 96)
    z2 = zscore_within_contract(df.raw.values, contracts, 120, minobs=60)
    tr2 = engine(s, z2, contracts, dates=dates)
    m2 = metrics(tr2, CAPITAL, Y)
    show("EB-L 逐合约z", m2)
    for _, t in tr2.iterrows():
        print(f"    {t.entry_date} → {t.exit_date}  {t.points:>+6.0f}点 {t.pnl:>+7.0f}元  {t.reason}")

    print("\n" + "=" * 96)
    print("C. 成本敏感性 (其他条件不变)")
    print("=" * 96)
    for c in (0, 20, 40, 60, 80, 120, 200):
        t = engine(s, z, contracts, cost=c, dates=dates)
        mm = metrics(t, CAPITAL, Y)
        print(f"  成本{c:>4}元/对 → {mm['n']:>2}笔 累计{mm['total']:>7.0f}元 "
              f"单笔均值{mm['avg']:>+6.0f}元  {'仍盈利' if mm['total']>0 else '亏损'}")

    print("\n" + "=" * 96)
    print("D. 置换检验: 同样笔数、同样持有期分布, 但入场日期随机 (2000次)")
    print("=" * 96)
    n_tr = len(tr)
    holds = tr.hold.values
    actual = tr.pnl.sum()
    sims = []
    for _ in range(2000):
        tot = 0.0
        for _ in range(n_tr):
            i = rng.integers(120, len(s) - 60)
            h = int(rng.choice(holds))
            j = min(i + h, len(s) - 1)
            tot += (s[j] - s[i]) * LOT_MULT - 40
        sims.append(tot)
    sims = np.array(sims)
    pval = (sims >= actual).mean()
    print(f"  实际累计: {actual:>8.0f}元")
    print(f"  随机入场分布: 中位{np.median(sims):>8.0f}  5%分位{np.percentile(sims,5):>8.0f} "
          f"95%分位{np.percentile(sims,95):>8.0f}")
    print(f"  随机入场跑赢实际的概率 = {pval*100:>5.1f}%   (p={pval:.3f})")

    print("\n" + "=" * 96)
    print("E. 是不是只是'长期做多价差'的 beta? 同期买入持有对比")
    print("=" * 96)
    bh = (s[-1] - s[120]) * LOT_MULT
    print(f"  同期买入持有价差(第120天建仓,持到最后): {bh:>+8.0f}元")
    print(f"  策略累计: {actual:>+8.0f}元")
    print(f"  策略实际在场天数: {tr.hold.sum()} / {len(s)-120} 天 "
          f"({tr.hold.sum()/(len(s)-120)*100:.1f}%)")
    exp_bh = bh * tr.hold.sum() / (len(s) - 120)
    print(f"  若只是'按在场比例吃beta', 应得约 {exp_bh:>+8.0f}元")
    print(f"  择时贡献 ≈ {actual - exp_bh:>+8.0f}元")

    print("\n" + "=" * 96)
    print("F. 同一规则套到其他 14 对 (如果只有 EB-L 灵, 就是过拟合)")
    print("=" * 96)
    rows = []
    for a, b in PAIRS:
        d2 = prep(a, b)
        sd = d2.s.values
        zz = zscore_adjusted(sd, 120)
        tt = engine(sd, zz, d2.ca.values, dates=d2.d.values)
        mm = metrics(tt, CAPITAL, years_of(d2))
        show(f"{a}-{b}", mm)
        if mm.get("n"):
            rows.append((f"{a}-{b}", mm["total"], mm["n"], mm["winrate"]))
    pos = sum(1 for _, t, _, _ in rows if t > 0)
    print(f"\n  盈利: {pos}/{len(rows)} 对   (随机情况下约一半)")

    print("\n" + "=" * 96)
    print("G. 滚动前推 (walk-forward): 用前3年定参数, 下1年交易")
    print("=" * 96)
    grid = [(w, e) for w in (90, 120, 180) for e in (-1.75, -2.0, -2.25)]
    oos = []
    start = 250
    while start + 500 < len(s):
        ins = slice(0, start)
        oos_sl = slice(start, min(start + 250, len(s)))
        best, best_pnl = None, -1e18
        for w, e in grid:
            zz = zscore_adjusted(s, w)
            t = engine(s, zz, contracts, entry=e, dates=dates)
            t = t[pd.to_datetime(t.exit_date) < pd.to_datetime(dates[start])]
            if len(t) >= 2 and t.pnl.sum() > best_pnl:
                best_pnl, best = t.pnl.sum(), (w, e)
        if best:
            w, e = best
            zz = zscore_adjusted(s, w)
            t = engine(s, zz, contracts, entry=e, dates=dates)
            mask = (pd.to_datetime(t.entry_date) >= pd.to_datetime(dates[start])) & \
                   (pd.to_datetime(t.entry_date) < pd.to_datetime(dates[min(start + 250, len(s) - 1)]))
            seg = t[mask]
            oos.append((dates[start], w, e, len(seg), seg.pnl.sum() if len(seg) else 0))
        start += 250
    tot = sum(x[4] for x in oos)
    print(f"  {'起始':<12}{'选中窗口':>8}{'选中阈值':>8}{'笔数':>5}{'盈亏':>9}")
    for d, w, e, k, p in oos:
        print(f"  {d:<12}{w:>8}{e:>8}{k:>5}{p:>9.0f}")
    print(f"  样本外合计: {tot:.0f}元  ({sum(x[3] for x in oos)}笔)")

    print("\n" + "=" * 96)
    print("H. 最大不利偏移 (MAE), 即持仓期间最难受的时候")
    print("=" * 96)
    maes = mae_stats(df, tr)
    print(f"  单笔 MAE 中位 {np.median(maes):>+6.0f}点 = {np.median(maes)*LOT_MULT:>+7.0f}元")
    print(f"  最差 MAE {maes.min():>+6.0f}点 = {maes.min()*LOT_MULT:>+7.0f}元 "
          f"(占本金 {abs(maes.min()*LOT_MULT)/CAPITAL*100:.1f}%)")
    print(f"  保证金占用 {10105/CAPITAL*100:.0f}% 本金")


if __name__ == "__main__":
    main()
