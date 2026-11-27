"""双对并行组合：EB−L 与 EB−PP 同时跑同一套价差回归规则。

为什么这样做
------------
单对 EB−L 只有 23 笔交易，统计上分辨不出任何东西（置换检验 p≈0.07）。
把两条高度相关但并非完全相同的价差一起做，笔数翻倍，且两者的窗口敏感性
互相抵消一部分。

代价必须一并记住
----------------
两条价差相关性 0.91——同日平仓的 6 次里 100% 同向。所以这不是"两个策略"，
是"同一个赌注下注两次"。分散效果只来自剩下那 9% 的差异。
占用保证金 20,210 元（本金 40%）。

运行
----
    python3 research/portfolio.py
"""
import numpy as np
import pandas as pd
from scipy import stats

from screen import spread_frame
from engine import zscore_adjusted

CAPITAL = 50_000.0
MARGIN_PER_PAIR = 10_105.0
COST = 40.0          # 元/对/往返
LOT_VALUE = 5.0      # 元/点/对


def run_pair(a, b, entry=2.0, exit_z=0.5, win=120, max_hold=60, cost=COST):
    """同一套规则跑一条价差，返回逐笔记录。"""
    df = spread_frame(a, b).reset_index(drop=True)
    s, ca, ds = df.s.values, df.ca.values, df.d.values
    z = zscore_adjusted(s, win)
    rows, pos, ent, ei = [], 0, None, None
    for i in range(len(s)):
        if pos == 0:
            if i < len(s) - 1 and not np.isnan(z[i]):
                if z[i] < -entry:
                    pos, ent, ei = 1, s[i], i
                elif z[i] > entry:
                    pos, ent, ei = -1, s[i], i
        else:
            if abs(z[i]) < exit_z or (i - ei) >= max_hold or (i > 0 and ca[i] != ca[i - 1]):
                rows.append(dict(pair=f"{a}-{b}", din=ds[ei], dout=ds[i], side=pos,
                                 pts=(s[i] - ent) * pos, hold=i - ei,
                                 pnl=(s[i] - ent) * pos * LOT_VALUE - cost))
                pos = 0
    return pd.DataFrame(rows)


def combine(frames):
    """按出场日合并，得到真实的时间顺序（不能直接 concat，否则回撤会算错）。"""
    return pd.concat(frames).sort_values("dout").reset_index(drop=True)


def max_dd(pnl):
    eq = np.concatenate([[0.0], np.cumsum(pnl)])
    return (eq - np.maximum.accumulate(eq)).min()


def report(name, t, margin_pairs):
    p = t.pnl.values
    dd = max_dd(p)
    print(f"{name:<14}{len(p):>4}笔  胜率{(p>0).mean()*100:>3.0f}%  累计{p.sum():>+8.0f}  "
          f"单笔{p.mean():>+6.0f}  回撤{dd:>+7.0f}  收益/回撤{p.sum()/-dd:>5.2f}  "
          f"年化{p.sum()/CAPITAL/7.17*100:>5.2f}%  保证金{margin_pairs*MARGIN_PER_PAIR:>7,.0f}")


def permutation(trades_a, trades_b, n_iter=3000, seed=101):
    """保留相关性的零分布：在两条序列上各自随机入场，再相加。

    只用一条序列做零分布会低估方差，从而把 p 值算得过于乐观。
    """
    sA = spread_frame("EB", "L").reset_index(drop=True).s.values
    sB = spread_frame("EB", "PP").reset_index(drop=True).s.values
    rng = np.random.default_rng(seed)

    def rand_total(s, k):
        tot = 0.0
        for _ in range(k):
            i = rng.integers(121, len(s) - 61)
            j = min(i + int(rng.integers(5, 45)), len(s) - 1)
            d = 1 if rng.random() < 0.5 else -1
            tot += (s[j] - s[i]) * d * LOT_VALUE - COST
        return tot

    sims = np.array([rand_total(sA, len(trades_a)) + rand_total(sB, len(trades_b))
                     for _ in range(n_iter)])
    real = trades_a.sum() + trades_b.sum()
    return (sims >= real).mean(), sims


def deflated_sharpe(p, n_trials):
    sr = p.mean() / p.std(ddof=1)
    g, e = 0.5772156649, np.e
    emax = (1 - g) * stats.norm.ppf(1 - 1 / n_trials) + g * stats.norm.ppf(1 - 1 / (n_trials * e))
    sr0 = emax / np.sqrt(len(p) - 1)
    den = np.sqrt((1 - stats.skew(p) * sr + (stats.kurtosis(p, fisher=False) - 1) / 4 * sr ** 2)
                  / (len(p) - 1))
    return stats.norm.cdf((sr - sr0) / den) * 100


def main():
    print("=" * 96)
    print("双对并行组合  EB−L + EB−PP")
    print("=" * 96)
    print(f"{'方案':<14}{'笔数':>4}{'':>6}{'':>4}{'累计':>9}{'':>5}{'回撤':>8}{'':>5}{'':>4}{'保证金':>9}")
    print("-" * 96)

    A = run_pair("EB", "L")
    B = run_pair("EB", "PP")
    C = combine([A.assign(pair="EB-L"), B.assign(pair="EB-PP")])
    report("EB−L 单对", A, 1)
    report("EB−PP 单对", B, 1)
    report("两对并行", C, 2)

    print()
    print("相关性：")
    dA = A.set_index(pd.to_datetime(A.dout)).pnl.groupby(level=0).sum()
    dB = B.set_index(pd.to_datetime(B.dout)).pnl.groupby(level=0).sum()
    j = pd.concat([dA, dB], axis=1, keys=["L", "PP"]).dropna()
    print(f"  按出场日对齐的相关系数 = {dA.corr(dB):.2f}")
    print(f"  同日平仓 {len(j)} 次，其中同向 {int(((j.L>0)==(j.PP>0)).sum())} 次 "
          f"({((j.L>0)==(j.PP>0)).mean()*100:.0f}%)")
    print(f"  单日最大合计亏损 {j.sum(axis=1).min():+.0f} 元")

    print()
    print("显著性：")
    pval, sims = permutation(A.pnl.values, B.pnl.values)
    print(f"  合并累计 {C.pnl.sum():+.0f} 元")
    print(f"  相关性保留的零分布：中位 {np.median(sims):+.0f}，95% 分位 {np.percentile(sims,95):+.0f}")
    print(f"  置换检验 p = {pval:.3f}")
    print(f"  Deflated Sharpe（15 次试错）= {deflated_sharpe(C.pnl.values, 15):.1f}%")

    print()
    print("回看窗口敏感性（单对结果高度依赖窗口，合并后是否更稳）：")
    print(f"  {'窗口':>5}{'EB−L':>10}{'EB−PP':>10}{'合并':>10}")
    for w in (60, 90, 120, 150, 180, 250):
        a = run_pair("EB", "L", win=w).pnl.sum()
        b = run_pair("EB", "PP", win=w).pnl.sum()
        print(f"  {w:>5}{a:>+10.0f}{b:>+10.0f}{a+b:>+10.0f}")

    print()
    print("分年度：")
    C["y"] = pd.to_datetime(C.dout).dt.year
    for y, g in C.groupby("y"):
        print(f"  {y}: {len(g):>2}笔  {g.pnl.sum():>+8.0f} 元")

    print()
    print("成本敏感性（合并）：")
    for c in (40, 80, 120, 200):
        a = run_pair("EB", "L", cost=c).pnl.sum()
        b = run_pair("EB", "PP", cost=c).pnl.sum()
        print(f"  {c:>3} 元/对: 累计 {a+b:>+8.0f} 元  年化 {(a+b)/CAPITAL/7.17*100:>5.2f}%")


if __name__ == "__main__":
    main()
