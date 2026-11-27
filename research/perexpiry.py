"""Per-expiry cointegration test: no roll splicing, no back-adjustment artifact.

For each expiry M, take the full overlapping life of EB_M and L_M and test whether
the spread mean-reverts inside that one contract. This is the cleanest test of the
actual thesis, and it cannot be manufactured by roll adjustment.
"""
import os, pickle
import numpy as np
from statsmodels.tsa.stattools import adfuller

from fetch import series

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = pickle.load(open(os.path.join(HERE, "data", "all.pkl"), "rb"))

PAIRS = [("EB", "L"), ("EB", "PP"), ("L", "PP"), ("SF", "SM"), ("Y", "OI"),
         ("JM", "J"), ("C", "CS"), ("RB", "HC"), ("M", "RM"), ("SA", "FG"),
         ("TA", "EG"), ("BU", "FU"), ("Y", "P"), ("P", "OI"), ("V", "PP")]


def adf(x):
    x = np.asarray(x, float)
    if len(x) < 80:
        return None
    try:
        return adfuller(x, regression="c", autolag="AIC")[0]
    except Exception:
        return None


def per_expiry(a, b):
    out = []
    for c in sorted(CACHE):
        if not c.startswith(a):
            continue
        suf = c[len(a):]
        if len(suf) != 4 or not suf.isdigit():
            continue
        cb = b + suf
        if cb not in CACHE or len(CACHE[cb]) < 80 or len(CACHE[c]) < 80:
            continue
        common = sorted(set(CACHE[c]) & set(CACHE[cb]))
        if len(common) < 100:
            continue
        # only the liquid stretch: drop days where either leg trades thin
        keep = [d for d in common if CACHE[c][d][2] > 2000 and CACHE[cb][d][2] > 2000]
        if len(keep) < 80:
            continue
        sp = np.array([CACHE[c][d][0] - CACHE[cb][d][0] for d in keep])
        t = adf(sp)
        if t is None:
            continue
        out.append((suf, t, len(keep), sp.mean(), sp.std()))
    return out


def main():
    print(f"{'配对':<10}{'合约数':>6}{'ADF中位':>9}{'最小ADF':>9}{'显著<5%':>9}{'价差均值':>9}{'价差SD':>8}")
    print("-" * 62)
    for a, b in PAIRS:
        rows = per_expiry(a, b)
        if not rows:
            print(f"{a}-{b:<8} 数据不足")
            continue
        ts = np.array([r[1] for r in rows])
        sig = int((ts < -3.4).sum())
        print(f"{a}-{b:<8}{len(rows):>6}{np.median(ts):>9.2f}{ts.min():>9.2f}{sig:>6}/{len(rows):<3}"
              f"{np.mean([r[3] for r in rows]):>9.0f}{np.mean([r[4] for r in rows]):>8.0f}")
    print("\n逐合约明细 EB-L:")
    for suf, t, n, m, sd in per_expiry("EB", "L"):
        flag = "显著" if t < -3.4 else ("弱" if t < -2.0 else "")
        print(f"  EB{suf}-L{suf}  n={n:>3}  ADF={t:>6.2f}  价差均值={m:>7.0f}  SD={sd:>5.0f}  {flag}")


if __name__ == "__main__":
    main()
