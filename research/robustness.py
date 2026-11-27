"""Reliability checks for the EB-L rule.

1. Monte Carlo null: what ADF t-stat does a pure random walk give at this sample size?
   If the observed per-expiry ADF distribution matches it, the spread is indistinguishable
   from a random walk and there is nothing to mean-revert.
2. Variance ratio: is the spread's variance sub-linear in horizon (true) or linear (random walk)?
3. Out-of-sample split of the actual rule, plus a bootstrap CI on the win rate.
"""
import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller

from screen import spread_frame, backtest

rng = np.random.default_rng(7)


def mc_null(n, trials=2000, T=110):
    ts = []
    for _ in range(trials):
        x = np.cumsum(rng.standard_normal(T))
        ts.append(adfuller(x, regression="c", autolag="AIC")[0])
    ts = np.array(ts)
    a = np.array([adfuller(np.cumsum(rng.standard_normal(n)), regression="c", autolag="AIC")[0]
                  for _ in range(trials)])
    return a


def variance_ratio(x, q):
    d = np.diff(np.log(np.maximum(x, 1e-9)))
    var1 = np.var(d, ddof=1)
    dq = pd.Series(d).rolling(q).sum().dropna().values
    varq = np.var(dq, ddof=1)
    return varq / (q * var1)


def wilson(k, n, z=1.96):
    if n == 0:
        return (0, 1)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def main():
    print("=== 1. 随机游走基准 (ADF, n=110, 2000次) ===")
    a = mc_null(110)
    for q in (1, 5, 10, 50):
        print(f"  随机游走 ADF 的 {q:>2}% 分位 = {np.percentile(a, q):>6.2f}")
    print(f"  → 观测到 ADF < -3.4 才算真的均值回复；随机游走也会有 {np.mean(a < -3.4)*100:.1f}% 假阳性")

    df = spread_frame("EB", "L")
    s = df.s.values

    print("\n=== 2. EB-L 价差方差比 (VR<1 = 均值回复, =1 = 随机游走) ===")
    for q in (5, 10, 20, 60):
        print(f"  VR({q:>2}) = {variance_ratio(s, q):>5.2f}")

    print("\n=== 3. 规则 B 全样本 / 分样本 ===")
    for label, sub in (("2019-2023", df[df.d < "2023-01-01"]),
                       ("2023-2026", df[df.d >= "2023-01-01"]),
                       ("全样本", df)):
        if len(sub) < 300:
            print(f"  {label}: 样本不足")
            continue
        trades, pnl, _ = backtest(sub.reset_index(drop=True))
        if not pnl:
            print(f"  {label}: 无交易")
            continue
        pnl = np.array(pnl)
        k = int((pnl > 0).sum())
        lo, hi = wilson(k, len(pnl))
        print(f"  {label}: {len(pnl)}笔  胜{k}  胜率CI95=[{lo*100:.0f}%,{hi*100:.0f}%]  "
              f"累计{pnl.sum():>7.0f}元  单笔均值{pnl.mean():>6.0f}")

    print("\n=== 4. 盈亏自举 (全样本, 10000次重抽) ===")
    trades, pnl, _ = backtest(df)
    pnl = np.array(pnl)
    if len(pnl):
        boot = np.array([rng.choice(pnl, len(pnl), replace=True).sum() for _ in range(10000)])
        print(f"  累计盈亏 90% 区间 = [{np.percentile(boot,5):.0f}, {np.percentile(boot,95):.0f}] 元")
        print(f"  亏损概率 = {np.mean(boot <= 0)*100:.0f}%   样本仅 {len(pnl)} 笔")

    print("\n=== 5. 价差水平的变化 (检验'苯乙烯必然更贵') ===")
    per = df.groupby(df.ca.str[-4:]).raw.mean()
    print("  各合约 EB-L 原始价差均值:")
    for suf, v in per.items():
        print(f"    {suf}: {v:>7.0f}")


if __name__ == "__main__":
    main()
