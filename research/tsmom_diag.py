"""Diagnostics for TSMOM: is the 0.43 Sharpe real, or one regime / one commodity?"""
import numpy as np
import pandas as pd

from tsmom import build_panel, tsmom, stats

panel = build_panel()
L, H = 252, 63


def by_year(r):
    return r.groupby(r.index.str[:4]).apply(lambda x: (1 + x).prod() - 1)


def main():
    net, gross, pos = tsmom(panel, lookback=L, hold=H)
    s = stats(net)
    print(f"基准 L={L} H={H}: 年化 {s['ann']*100:.1f}%  波动 {s['vol']*100:.1f}%  "
          f"Sharpe {s['sharpe']:.2f}  NW-t {s['t']:.2f}  最大回撤 {s['maxdd']*100:.1f}%")

    print("\n=== 分年度 ===")
    for y, v in by_year(net).items():
        print(f"  {y}: {v*100:>+6.1f}%  {'+' if v>0 else '-'}")

    print("\n=== 多空拆解 (是多头 beta 还是真的双向有效?) ===")
    long_r = (pos.clip(lower=0) * panel).mean(axis=1)
    short_r = (pos.clip(upper=0) * panel).mean(axis=1)
    for nm, x in (("只做多", long_r), ("只做空", short_r)):
        ss = stats(x.dropna())
        print(f"  {nm}: 年化 {ss['ann']*100:>+6.1f}%  Sharpe {ss['sharpe']:>5.2f}  NW-t {ss['t']:>5.2f}")

    print("\n=== 分品种贡献 (L=252 H=63, 信号 × 自身收益, 年化) ===")
    contrib = {}
    for c in panel.columns:
        r = (pos[c] * panel[c]).dropna()
        if len(r) < 200:
            continue
        contrib[c] = (r.mean() * 252, r.mean() / r.std(ddof=1) * np.sqrt(252) if r.std() > 0 else 0)
    for c, (a, sh) in sorted(contrib.items(), key=lambda x: -x[1][1]):
        print(f"  {c:<4} 年化 {a*100:>+6.1f}%  Sharpe {sh:>5.2f}")

    print("\n=== 成本敏感性 ===")
    for cb in (0, 1, 3, 5, 10):
        n2, _, _ = tsmom(panel, lookback=L, hold=H, cost_bp=cb)
        s2 = stats(n2)
        print(f"  单边 {cb:>2}bp: 年化 {s2['ann']*100:>+5.1f}%  Sharpe {s2['sharpe']:>5.2f}")

    print("\n=== 波动率目标 (年化 10%) ===")
    n3, _, _ = tsmom(panel, lookback=L, hold=H, vol_target=0.10)
    s3 = stats(n3)
    print(f"  年化 {s3['ann']*100:>+5.1f}%  波动 {s3['vol']*100:.1f}%  Sharpe {s3['sharpe']:.2f}  "
          f"NW-t {s3['t']:.2f}  最大回撤 {s3['maxdd']*100:.1f}%")

    print("\n=== 随机信号置换检验 (1000次, 同样的持有期和换手) ===")
    rng = np.random.default_rng(17)
    real = stats(net)["sharpe"]
    sims = []
    for _ in range(1000):
        fake = pd.DataFrame(
            rng.choice([-1.0, 1.0], size=panel.shape),
            index=panel.index, columns=panel.columns)
        mask = (np.arange(len(fake)) % H == 0)[:, None] & np.ones((1, len(fake.columns)), bool)
        fake = fake.where(mask).ffill()
        fake = fake.shift(1)
        r = (fake * panel).mean(axis=1).dropna()
        sims.append(r.mean() / r.std(ddof=1) * np.sqrt(252))
    sims = np.array(sims)
    print(f"  实际 Sharpe {real:.2f}; 随机信号分布 中位 {np.median(sims):.2f} "
          f"95%分位 {np.percentile(sims,95):.2f}")
    print(f"  随机跑赢实际的概率 = {(sims >= real).mean()*100:.1f}%")

    print("\n=== 前后两段 ===")
    mid = panel.index[len(panel) // 2]
    for nm, sub in (("前半段", panel.loc[:mid]), ("后半段", panel.loc[mid:])):
        n4, _, _ = tsmom(sub, lookback=L, hold=H)
        s4 = stats(n4)
        if s4.get("n", 0) > 60:
            print(f"  {nm} ({sub.index[0]}~{sub.index[-1]}): 年化 {s4['ann']*100:>+5.1f}%  "
                  f"Sharpe {s4['sharpe']:>5.2f}  NW-t {s4['t']:>5.2f}")


if __name__ == "__main__":
    main()
