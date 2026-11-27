"""阶段性（分批）建仓与平仓的检验。

信号在极端处更强：z∈[-2,-1.5) 之后 20 日价差中位 +36 点、胜率 56%；
z∈[-3,-2.5) 中位 +221 点、胜率 91%。因此把仓位分布在多个 z 阈值上，
比一次性在 z<-2 全仓更符合数据。

关键约束：期货最小交易单位是 1 手，分批建仓需要多对合约同时持有。
"""
import numpy as np
import pandas as pd

from screen import spread_frame
from engine import zscore_adjusted

LOT_VALUE = 5.0        # 元/点/手（5 吨/手 × 1 元/吨）
MARGIN = 10105.0       # 元/对
COST = 40.0            # 元/对/往返


def staged(s, z, contracts, dates, levels, exit_z=-0.5, max_hold=60,
           scale_out=None, cost=COST):
    """levels: 分批入场的 z 阈值（从浅到深），每档 1 对。"""
    n = len(s)
    tranches, used, ei = [], set(), None
    trades = []
    for i in range(n):
        if not tranches and not np.isnan(z[i]):
            for L in levels:
                if z[i] <= L and L not in used and i < n - 1:
                    tranches.append((s[i], i))
                    used.add(L)
        if tranches:
            if ei is None:
                ei = i
            roll = i > 0 and contracts[i] != contracts[i - 1]
            deep = i - min(t[1] for t in tranches) >= max_hold
            hit = False
            if scale_out:
                # 分批出场：z 回升到某档就平掉对应比例的仓位
                for k, (lvl, frac) in enumerate(scale_out):
                    if not tranches:
                        break
                    if z[i] > lvl and f"out{k}" not in used:
                        used.add(f"out{k}")
                        m = min(max(1, int(round(len(tranches) * frac))), len(tranches))
                        if m <= 0:
                            continue
                        closed = tranches[:m]
                        trades.append(dict(
                            entry=closed[0][0], exit=s[i], pairs=len(closed),
                            hold=i - closed[0][1],
                            pnl=sum(s[i] - e for e, _ in closed) * LOT_VALUE - cost * len(closed),
                            reason=f"scale@{lvl}"))
                        tranches = tranches[m:]
            if tranches and ((not np.isnan(z[i]) and z[i] > exit_z) or deep or roll):
                trades.append(dict(entry=tranches[0][0], exit=s[i], pairs=len(tranches),
                                   hold=i - tranches[0][1],
                                   pnl=sum(s[i] - e for e, _ in tranches) * LOT_VALUE
                                       - cost * len(tranches),
                                   reason="roll" if roll else ("time" if deep else "signal")))
                tranches, used, ei = [], set(), None
            elif not tranches:
                used = set()
                ei = None
    return pd.DataFrame(trades)


def report(name, tr, max_pairs):
    if len(tr) == 0:
        print(f"  {name:<28} 无交易")
        return
    p = tr.pnl.values
    eq = p.cumsum()
    dd = (eq - np.maximum.accumulate(eq)).min()
    cap = max_pairs * MARGIN
    # 每个"事件"= 一次完整开平仓
    print(f"  {name:<28}{len(tr):>4}次平仓  {tr.pairs.sum():>3}对·次  累计{p.sum():>+8.0f}元  "
          f"占本金{p.sum()/cap*100:>+6.1f}%  回撤{dd:>+7.0f}  最差{p.min():>+7.0f}")


def main():
    df = spread_frame("EB", "L").reset_index(drop=True)
    s, ca, ds = df.s.values, df.ca.values, df.d.values
    z = zscore_adjusted(s, 120)

    print("假设：每对保证金 10,105 元，成本 40 元/对；收益按 5 元/点计算\n")
    print(f"{'方案':<28}{'平仓次数':>6}{'对·次':>7}{'累计':>11}{'占本金':>10}{'最大回撤':>9}{'最差单次':>9}")
    print("-" * 92)

    plans = [
        ("① 一次性 z<-2.0（现状）", (-2.0,), 1, None),
        ("② 只做更深 z<-2.5", (-2.5,), 1, None),
        ("③ 两档 2.0/2.5", (-2.0, -2.5), 2, None),
        ("④ 三档 1.5/2.0/2.5", (-1.5, -2.0, -2.5), 3, None),
        ("⑤ 三档 + 分批出场", (-1.5, -2.0, -2.5), 3, ((-1.0, 0.5), (-0.5, 1.0))),
        ("⑥ 两档 + 分批出场", (-2.0, -2.5), 2, ((-1.0, 0.5), (-0.5, 1.0))),
    ]
    for name, levels, mp, so in plans:
        tr = staged(s, z, ca, ds, levels, scale_out=so)
        report(name, tr, mp)

    print("\n=== 每对·次的平均盈亏（资本效率）===")
    for name, levels, mp, so in plans:
        tr = staged(s, z, ca, ds, levels, scale_out=so)
        if len(tr):
            print(f"  {name:<28} 每对·次 {tr.pnl.sum()/tr.pairs.sum():>+7.0f}元   "
                  f"平均持有 {tr.hold.mean():>4.0f} 日   平均同时持有 {tr.pairs.mean():>3.1f} 对")

    print("\n=== 方案④的逐笔 ===")
    tr = staged(s, z, ca, ds, (-1.5, -2.0, -2.5))
    for _, t in tr.iterrows():
        print(f"  {t.pairs}对  持有{t.hold:>3}日  {t.pnl:>+7.0f}元  {t.reason}")


if __name__ == "__main__":
    main()
