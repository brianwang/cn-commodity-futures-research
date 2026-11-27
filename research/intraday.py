"""Hourly EB-L test.

Sina's getFewMinLine caps at 1023 bars regardless of granularity, so intraday
BUYS observation count but SELLS calendar span: hour bars = ~8 months, 5-min = ~3 weeks.
This measures what the hourly series actually says, and how much unique time it covers.
"""
import json, re, urllib.request
import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller

UA = {"Referer": "https://finance.sina.com.cn", "User-Agent": "Mozilla/5.0"}


def few(sym, typ=60):
    u = ("https://stock2.finance.sina.com.cn/futures/api/jsonp.php/var%20_x=/"
         f"InnerFuturesNewService.getFewMinLine?symbol={sym}&type={typ}")
    r = urllib.request.Request(u, headers=UA)
    t = urllib.request.urlopen(r, timeout=25).read().decode("utf-8", "ignore")
    m = re.search(r"=\s*\((\[.*\])\)", t)
    return json.loads(m.group(1)) if m else []


def frame(a, b, typ=60):
    da = {r["d"]: float(r["c"]) for r in few(a, typ)}
    db = {r["d"]: float(r["c"]) for r in few(b, typ)}
    common = sorted(set(da) & set(db))
    return pd.DataFrame({
        "t": pd.to_datetime(common),
        "pa": [da[t] for t in common],
        "pb": [db[t] for t in common],
    }).assign(s=lambda d: d.pa - d.pb)


def adf(x):
    x = np.asarray(x, float)
    return adfuller(x, regression="c", autolag="AIC")[0] if len(x) > 60 else np.nan


def vr(x, q):
    d = np.diff(x)
    v1 = np.var(d, ddof=1)
    dq = pd.Series(d).rolling(q).sum().dropna().values
    return np.var(dq, ddof=1) / (q * v1) if v1 > 0 else np.nan


def run(df, win, entry=-2.0, exit_=-0.5, hold=24, cost=40.0):
    s = df.s.values
    z = (s - pd.Series(s).rolling(win).mean().values) / pd.Series(s).rolling(win).std().values
    trades, inpos, ent, ei = [], False, None, None
    for i in range(len(s)):
        if not inpos:
            if i < len(s) - 1 and not np.isnan(z[i]) and z[i] < entry:
                inpos, ent, ei = True, s[i], i
        else:
            if (not np.isnan(z[i]) and z[i] > exit_) or (i - ei >= hold):
                trades.append((df.t.iloc[ei], df.t.iloc[i], s[i] - ent, i - ei))
                inpos = False
    pnl = np.array([t[2] * 5 - cost for t in trades])
    return trades, pnl


def main():
    df = frame("EB2701", "L2701", 60)
    print(f"小时线 EB2701-L2701: {len(df)} 根, {df.t.iloc[0]} → {df.t.iloc[-1]}")
    days = (df.t.iloc[-1] - df.t.iloc[0]).days
    print(f"覆盖日历天: {days} 天 ({days/365.25:.2f} 年)   独立交易日: {df.t.dt.date.nunique()}")
    print(f"日均bar数: {len(df)/df.t.dt.date.nunique():.1f}")

    print(f"\n价差: 均值{df.s.mean():.0f} SD{df.s.std():.0f} 范围[{df.s.min():.0f}, {df.s.max():.0f}]")
    print(f"ADF(全序列) = {adf(df.s.values):.2f}")
    for q in (4, 12, 24, 48):
        print(f"  VR({q:>2} bar) = {vr(df.s.values, q):.2f}")

    print("\n=== 同样的规则, 不同回看窗口 (持有上限=24 bar) ===")
    print(f"{'窗口':>6}{'笔数':>5}{'胜率':>6}{'累计':>9}{'单笔':>8}{'每笔平均bar':>12}")
    for win in (24, 48, 120, 240):
        tr, p = run(df, win)
        if len(p) == 0:
            print(f"{win:>6}{0:>5}      -         -       -")
            continue
        print(f"{win:>6}{len(p):>5}{(p>0).mean()*100:>5.0f}%{p.sum():>9.0f}{p.mean():>8.0f}"
              f"{np.mean([t[3] for t in tr]):>12.0f}")

    print("\n=== 和日线对比: 单位时间内的交易机会 ===")
    print(f"  小时线 8个月 = {len(run(df,120)[0])} 笔 (窗口120bar)")
    print(f"  折成年: {len(run(df,120)[0])/(days/365.25):.1f} 笔/年")

    print("\n=== 覆盖的合约 (小时线这段只在 EB2701 生命周期内) ===")
    print("  样本内只经历了 1 个合约月, 无法检验跨合约稳定性")

    print("\n=== 不同粒度能拿到的历史 (接口硬上限 1023 bar) ===")
    for typ, label in ((60, "60分钟"), (30, "30分钟"), (15, "15分钟"), (5, "5分钟")):
        d = few("EB2701", typ)
        if d:
            span = (pd.to_datetime(d[-1]["d"]) - pd.to_datetime(d[0]["d"])).days
            print(f"  {label:>6}: {len(d)} bar, 仅覆盖 {span} 天 ({span/30:.1f} 个月)")


if __name__ == "__main__":
    main()
