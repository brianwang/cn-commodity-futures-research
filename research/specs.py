"""Is the 1:1 difference the problem? Test alternative spread specifications.

1. raw difference EB - L (current)
2. ratio EB / L
3. log spread
4. rolling-beta residual (hedge ratio estimated on a trailing window, never forward)
"""
import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller

from screen import spread_frame


def adf(x):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) < 100:
        return np.nan
    return adfuller(x, regression="c", autolag="AIC")[0]


def rolling_beta_resid(pa, pb, win=120):
    """Residual of pa on pb using ONLY trailing data, so no look-ahead."""
    pa, pb = np.asarray(pa, float), np.asarray(pb, float)
    out = np.full(len(pa), np.nan)
    for i in range(win, len(pa)):
        y, x = pa[i - win:i], pb[i - win:i]
        b = np.polyfit(x, y, 1)
        out[i] = pa[i] - (b[0] * pb[i] + b[1])
    return out


def report(name, x):
    t = adf(x)
    v = np.asarray(x, float)
    v = v[~np.isnan(v)]
    d = np.diff(v)
    hl = np.inf
    beta = np.polyfit(v[:-1], d, 1)[0] if len(d) > 10 else 0
    if beta < 0:
        hl = -np.log(2) / np.log(1 + beta)
    print(f"  {name:<26} ADF={t:>6.2f}   半衰期={hl:>6.0f}日   SD={v.std():>6.0f}")
    return t


def main():
    for a, b in [("EB", "L"), ("SF", "SM"), ("RB", "HC"), ("L", "PP")]:
        df = spread_frame(a, b)
        print(f"\n{a}-{b}")
        report("差值 (现方案)", df.raw.values)
        report("比值 x1000", (df.pa / df.pb * 1000).values)
        report("对数差 x1000", (np.log(df.pa) - np.log(df.pb)).values * 1000)
        for w in (60, 120, 250):
            report(f"滚动beta残差 win={w}", rolling_beta_resid(df.pa.values, df.pb.values, w))


if __name__ == "__main__":
    main()
