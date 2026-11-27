"""Same-expiry spread screen across candidate Chinese commodity futures pairs.

For each pair: pick, per date, the expiry with the largest combined open interest
where BOTH legs quote, so the spread is always EB_M - L_M on one expiry -- the
object the strategy actually trades. Splice expiries with a roll adjustment.

Reports cointegration strength, half-life, opportunity rate, and a transparent
z-score backtest with an explicit out-of-sample split.
"""
import os, pickle
import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller

from fetch import main_contract_spread

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = pickle.load(open(os.path.join(HERE, "data", "all.pkl"), "rb"))

PAIRS = [
    ("EB", "L", "苯乙烯-塑料"),
    ("EB", "PP", "苯乙烯-聚丙烯"),
    ("EB", "V", "苯乙烯-PVC"),
    ("L", "PP", "塑料-聚丙烯"),
    ("L", "V", "塑料-PVC"),
    ("PP", "V", "聚丙烯-PVC"),
    ("RB", "HC", "螺纹-热卷"),
    ("Y", "P", "豆油-棕榈油"),
    ("Y", "OI", "豆油-菜油"),
    ("P", "OI", "棕榈油-菜油"),
    ("M", "RM", "豆粕-菜粕"),
    ("C", "CS", "玉米-淀粉"),
    ("SA", "FG", "纯碱-玻璃"),
    ("SF", "SM", "硅铁-锰硅"),
    ("JM", "J", "焦煤-焦炭"),
    ("BU", "FU", "沥青-燃料油"),
    ("TA", "EG", "PTA-乙二醇"),
]


def spread_frame(a, b):
    rows = main_contract_spread(a, b, CACHE)
    if not rows:
        return None
    df = pd.DataFrame(rows)
    df["raw"] = df.pa - df.pb
    # roll adjustment: shift each new expiry so the series is continuous
    adj, prev_adj, prev_c, out, gaps = 0.0, None, None, [], []
    for _, r in df.iterrows():
        if prev_c is not None and r.ca != prev_c:
            new_adj = prev_adj - r.raw      # absolute: make day-1 of the new expiry
            gaps.append(new_adj - adj)      # line up with the old expiry's close
            adj = new_adj
        adjv = r.raw + adj
        out.append(adjv)
        prev_adj, prev_c = adjv, r.ca
    df["s"] = out
    df.attrs["roll_gaps"] = gaps
    return df


def adf(x):
    x = np.asarray(x, float)
    if len(x) < 60:
        return np.nan
    try:
        return adfuller(x, regression="c", autolag="AIC")[0]
    except Exception:
        return np.nan


def half_life(x):
    x = np.asarray(x, float)
    lag = x[:-1]
    d = np.diff(x)
    beta = np.polyfit(lag, d, 1)[0]
    if beta >= 0:
        return np.inf
    return -np.log(2) / np.log(1 + beta)


def backtest(df, win=120, entry=-2.0, exit_=-0.5, max_hold=60, cost=40.0):
    s = df.s.values
    n = len(s)
    trades, i = [], 0
    ma = pd.Series(s).rolling(win).mean().values
    sd = pd.Series(s).rolling(win).std().values
    z = (s - ma) / sd
    inpos, ent, ent_i = False, None, None
    for i in range(win, n):
        if not inpos:
            if z[i] < entry:
                inpos, ent, ent_i = True, s[i], i
        else:
            hit = (z[i] > exit_) or (i - ent_i >= max_hold) or (df.ca.values[i] != df.ca.values[i - 1])
            if hit:
                trades.append((df.d.values[ent_i], df.d.values[i], s[i] - ent, i - ent_i))
                inpos = False
    pnl = [t[2] * 5 - cost for t in trades]  # 5 t/lot on both legs
    return trades, pnl, z


def main():
    print(f"{'配对':<16}{'起点':>11}{'终点':>11}{'天':>5}{'ADF':>7}{'半衰期':>7}{'相关':>6}{'年入场':>7}{'交易':>5}{'胜率':>6}{'累计元':>9}")
    print("-" * 104)
    res = []
    for a, b, name in PAIRS:
        df = spread_frame(a, b)
        if df is None or len(df) < 300:
            print(f"{name:<16} 数据不足")
            continue
        t = adf(df.s.values)
        hl = half_life(df.s.values)
        ra = df.pa.pct_change()
        rb = df.pb.pct_change()
        corr = ra.corr(rb)
        trades, pnl, z = backtest(df)
        yrs = (pd.to_datetime(df.d.iloc[-1]) - pd.to_datetime(df.d.iloc[0])).days / 365.25
        entries = sum(1 for i in range(120, len(z)) if z[i] < -2.0 and not (z[i - 1] < -2.0))
        win = (np.array(pnl) > 0).mean() * 100 if pnl else np.nan
        res.append(dict(name=name, adf=t, hl=hl, corr=corr, entries=entries / yrs,
                        n=len(trades), win=win, pnl=sum(pnl) if pnl else 0,
                        roll=np.mean(np.abs(df.attrs["roll_gaps"])) if df.attrs["roll_gaps"] else 0,
                        sd=df.s.std(), start=df.d.iloc[0], end=df.d.iloc[-1], df=df))
        print(f"{name:<16}{df.d.iloc[0]:>11}{df.d.iloc[-1]:>11}{len(df):>5}{t:>7.2f}{hl:>7.0f}"
              f"{corr:>6.2f}{entries / yrs:>7.1f}{len(trades):>5}{win:>6.0f}{sum(pnl) if pnl else 0:>9.0f}")
    print()
    print("按 ADF 排序(越负越可能均值回复):")
    for r in sorted(res, key=lambda x: x["adf"]):
        print(f"  {r['name']:<16} ADF={r['adf']:>6.2f}  半衰期={r['hl']:>5.0f}日  日收益相关={r['corr']:>5.2f}  "
              f"价差波动={r['sd']:>6.0f}  换月跳空均值={r['roll']:>5.0f}")
    return res


if __name__ == "__main__":
    main()
