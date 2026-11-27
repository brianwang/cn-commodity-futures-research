"""Significance layer: bootstrap CI, Deflated Sharpe, start-date sensitivity.

The rule was selected out of 15 candidate pairs, so an unadjusted p-value would be
dishonest. The Deflated Sharpe Ratio (Bailey & Lopez de Prado) discounts a result by
the number of trials it was chosen from.
"""
import numpy as np
import pandas as pd
from scipy import stats

from screen import spread_frame
from engine import engine, zscore_adjusted, metrics

CAPITAL = 50000.0
rng = np.random.default_rng(23)


def eq_curve(tr):
    eq = np.concatenate([[0.0], tr.pnl.cumsum().values])
    peak = np.maximum.accumulate(eq)
    return eq, eq - peak


def deflated_sharpe(sr, n_trades, n_trials, skew=0.0, kurt=3.0):
    """P(true SR > 0) after discounting for n_trials independent attempts."""
    if n_trades < 3 or n_trials < 1:
        return np.nan
    gamma = 0.5772156649
    e = np.e
    # expected max of n_trials standard normals
    emax = (1 - gamma) * stats.norm.ppf(1 - 1 / n_trials) + \
           gamma * stats.norm.ppf(1 - 1 / (n_trials * e))
    sr0 = emax / np.sqrt(max(n_trades - 1, 1))
    denom = np.sqrt((1 - skew * sr + (kurt - 1) / 4 * sr ** 2) / max(n_trades - 1, 1))
    if denom <= 0:
        return np.nan
    return float(stats.norm.cdf((sr - sr0) / denom))


def main():
    df = spread_frame("EB", "L").reset_index(drop=True)
    s, ca, ds = df.s.values, df.ca.values, df.d.values
    z = zscore_adjusted(s, 120)
    tr = engine(s, z, ca, dates=ds)
    p = tr.pnl.values

    eq, dd = eq_curve(tr)
    print("=== 权益曲线 ===")
    print(f"  累计盈亏: {p.sum():+.0f}元   (本金 {CAPITAL:.0f}, 收益 {p.sum()/CAPITAL*100:+.1f}%)")
    print(f"  最大回撤: {dd.min():+.0f}元  (含建仓前本金基准)")
    print(f"  单笔均值 {p.mean():+.0f}  标准差 {p.std(ddof=1):.0f}")

    print("\n=== 自举置信区间 (10笔重抽, 10000次) ===")
    boot = np.array([rng.choice(p, len(p), replace=True).sum() for _ in range(10000)])
    print(f"  累计盈亏 90%: [{np.percentile(boot,5):+.0f}, {np.percentile(boot,95):+.0f}]")
    print(f"  累计盈亏 95%: [{np.percentile(boot,2.5):+.0f}, {np.percentile(boot,97.5):+.0f}]")
    print(f"  亏损概率: {np.mean(boot<=0)*100:.1f}%")

    print("\n=== Deflated Sharpe (按从15对里挑选做过校正) ===")
    sr = p.mean() / p.std(ddof=1)
    sk = stats.skew(p)
    ku = stats.kurtosis(p, fisher=False)
    for trials in (1, 5, 15, 50):
        dsr = deflated_sharpe(sr, len(p), trials, sk, ku)
        print(f"  试错次数={trials:>2} → 真实SR>0 的概率 = {dsr*100:>5.1f}%")
    print(f"  (单笔SR={sr:.2f}, 偏度={sk:.2f}, 峰度={ku:.2f})")

    print("\n=== 起点敏感性: 换不同的开始日期 ===")
    tot = []
    for off in range(0, 121, 10):
        zz = zscore_adjusted(s, 120)
        t = engine(s, zz, ca, dates=ds)
        t = t[pd.to_datetime(t.entry_date) >= pd.to_datetime(ds[min(120 + off, len(s) - 1)])]
        tot.append((off, len(t), t.pnl.sum() if len(t) else 0))
    for off, n, v in tot:
        print(f"  延后{off:>3}天开始: {n:>2}笔  {v:>+7.0f}元  {'盈利' if v>0 else '亏损'}")
    vals = np.array([v for _, _, v in tot])
    print(f"  12个起点里盈利 {int((vals>0).sum())}/12")

    print("\n=== 分年度 ===")
    tr["year"] = pd.to_datetime(tr.exit_date).dt.year
    for y, g in tr.groupby("year"):
        print(f"  {y}: {len(g)}笔  {g.pnl.sum():>+7.0f}元  胜率{(g.pnl>0).mean()*100:>3.0f}%")

    print("\n=== 出场原因分布 ===")
    for r, g in tr.groupby("reason"):
        print(f"  {r:<7} {len(g):>2}笔  合计{g.pnl.sum():>+7.0f}元  均值{g.pnl.mean():>+6.0f}元")


if __name__ == "__main__":
    main()
