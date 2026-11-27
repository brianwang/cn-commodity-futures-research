"""Build the adjacent-expiry calendar-spread dataset from cached contract series.

For every variety and every trading day, form the calendar spreads that were
actually tradeable that day: consecutive expiries where BOTH legs had real
open interest. Records prices, OI, volume, expiry gap, and the carry implied
by the spread -- both as an absolute 元/吨 number and annualised.

Absolute carry is the natural unit here: it is directly comparable to storage
cost (元/吨/天) plus financing, which is the whole point of the trade.
"""
import os, pickle
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = pickle.load(open(os.path.join(HERE, "data", "all.pkl"), "rb"))

# prefixes must be matched exactly, or "P" swallows "PP2101"
SYMBOLS = ["EB", "L", "PP", "V", "RB", "HC", "Y", "P", "OI", "M", "RM", "C",
           "CS", "JM", "J", "SA", "FG", "SF", "SM", "BU", "FU", "TA", "EG"]

MIN_OI = 5000        # both legs must carry real open interest
MIN_VOL = 100        # and actually trade


def contracts_of(sym):
    out = []
    for c in CACHE:
        if not c.startswith(sym):
            continue
        suf = c[len(sym):]
        if len(suf) == 4 and suf.isdigit():
            if len(CACHE[c]) >= 30:
                out.append(c)
    return sorted(out, key=lambda c: int(c[len(sym):]))


def expiry_int(c, sym):
    return int(c[len(sym):])   # YYMM, sorts correctly across centuries enough for our span


def gap_days(a, b, sym):
    """Approximate calendar days between two expiries (30.44 d/month)."""
    return (expiry_int(b, sym) - expiry_int(a, sym)) * 30.44


def build():
    rows = []
    for sym in SYMBOLS:
        cs = contracts_of(sym)
        if len(cs) < 2:
            continue
        # all dates this variety trades
        alldates = sorted(set().union(*[set(CACHE[c]) for c in cs]))
        for d in alldates:
            live = []
            for c in cs:
                if d not in CACHE[c]:
                    continue
                p, oi, vol = CACHE[c][d]
                if oi < MIN_OI or vol < MIN_VOL:
                    continue
                live.append((c, p, oi, vol))
            if len(live) < 2:
                continue
            live.sort(key=lambda x: expiry_int(x[0], sym))
            for (ca, pa, oa, va), (cb, pb, ob, vb) in zip(live, live[1:]):
                g = gap_days(ca, cb, sym)
                if g <= 0 or g > 400:
                    continue
                rows.append(dict(
                    sym=sym, date=d, near=ca, far=cb,
                    p_near=pa, p_far=pb, oi_near=oa, oi_far=ob,
                    vol_near=va, vol_far=vb, days=g,
                    carry=pb - pa,                       # 元/吨
                    carry_pct=pb / pa - 1,               # 期间收益率
                    carry_ann=(pb / pa - 1) * 365.25 / g,  # 年化
                ))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    df = build()
    out = os.path.join(HERE, "data", "calendar.pkl")
    pickle.dump(df, open(out, "wb"))
    print(f"calendar spreads: {len(df):,} rows -> {out}")
    print(f"品种 {df.sym.nunique()}: {sorted(df.sym.unique())}")
    print(f"日期 {df.date.min()} -> {df.date.max()}")
    print(f"不同合约对 {df.groupby(['near','far']).ngroups}")
    print()
    g = df.groupby("sym").agg(
        行数=("carry", "size"), 合约对=("near", lambda s: 0),
        carry均值=("carry", "mean"), carry标差=("carry", "std"),
        carry最小=("carry", "min"), carry最大=("carry", "max"),
        年化均值=("carry_ann", "mean"),
    )
    g["合约对"] = df.groupby("sym").apply(lambda d: d.groupby(["near", "far"]).ngroups,
                                          include_groups=False)
    print(g.round(2).to_string())
