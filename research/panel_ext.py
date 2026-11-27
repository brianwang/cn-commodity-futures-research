"""Build the extended daily panel: exchange data (SHFE/CZCE, long) + Sina (DCE, 2018+).

Returns are computed WITHIN a contract and only then chained, so roll gaps never
enter the series -- same discipline as tsmom.py, and the reason the eastmoney
main-continuous series was rejected.
"""
import os, pickle, re
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")

MIN_OI = 5000
MIN_VOL = 100


def parse_sym(sym, date, market):
    """'CU1501'(SHFE) / 'CF501' or 'CF1501'(CZCE) -> (variety, expiry YYMM int)."""
    m = re.match(r"^([A-Za-z]+)(\d+)$", str(sym).strip())
    if not m:
        return None, None
    var, dig = m.group(1).upper(), m.group(2)
    y = int(str(date)[:4])
    if len(dig) == 4:
        yy, mm = int(dig[:2]), int(dig[2:])
        yr = 2000 + yy
    elif len(dig) == 3:
        last, mm = int(dig[0]), int(dig[1:])
        # pick the year in [y-1, y+2] whose last digit matches
        cand = [c for c in range(y - 1, y + 3) if c % 10 == last]
        if not cand:
            return None, None
        yr = min(cand, key=lambda c: abs(c - y))
    else:
        return None, None
    if not (1 <= mm <= 12):
        return None, None
    return var, yr * 100 + mm


def load_exchange():
    frames = []
    for mk in ("SHFE", "CZCE"):
        fp = os.path.join(DATA, f"exch_{mk}.pkl")
        if not os.path.exists(fp):
            continue
        d = pd.read_pickle(fp)
        d["market"] = mk
        frames.append(d)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def load_sina_dce(varieties):
    cache = pickle.load(open(os.path.join(DATA, "all.pkl"), "rb"))
    rows = []
    for c, series in cache.items():
        if not series:
            continue
        var = None
        for v in varieties:
            if c.startswith(v) and len(c[len(v):]) == 4 and c[len(v):].isdigit():
                var = v
                break
        if var is None:
            continue
        for d, (p, oi, vol) in series.items():
            rows.append(dict(symbol=c, date=d.replace("-", ""), close=p,
                             open_interest=oi, volume=vol, variety=var, market="DCE"))
    return pd.DataFrame(rows)


def main_contract_returns(df, hysteresis=1.10):
    """One return series per variety, computed within-contract."""
    out = {}
    for var, g in df.groupby("variety"):
        g = g.dropna(subset=["close"])
        g = g[(g.open_interest >= MIN_OI) & (g.volume >= MIN_VOL)]
        if len(g) < 500:
            continue
        # pick main contract per date with hysteresis, forward-only
        piv = g.pivot_table(index="date", columns="symbol", values="open_interest", aggfunc="max")
        px = g.pivot_table(index="date", columns="symbol", values="close", aggfunc="max")
        dates = piv.index.tolist()
        cur, recs = None, []
        for d in dates:
            row = piv.loc[d].dropna()
            if row.empty:
                continue
            if cur is None or cur not in row.index:
                cur = row.idxmax()
            else:
                better = [c for c in row.index
                          if c != cur and row[c] > row[cur] * hysteresis]
                if better:
                    cur = max(better, key=lambda c: row[c])
            p = px.loc[d].get(cur)
            if pd.notna(p):
                recs.append((d, cur, p))
        if len(recs) < 500:
            continue
        s = pd.DataFrame(recs, columns=["date", "contract", "price"])
        r = np.where(s.contract.values[1:] == s.contract.values[:-1],
                     s.price.values[1:] / s.price.values[:-1] - 1, np.nan)
        ser = pd.Series(np.concatenate([[np.nan], r]), index=s.date.values)
        out[var] = ser
    return pd.DataFrame(out)


def build():
    ex = load_exchange()
    dce_vars = ["EB", "L", "PP", "V", "M", "Y", "P", "C", "CS", "J", "JM", "EG"]
    frames = []
    if len(ex):
        parsed = [parse_sym(r.symbol, r.date, r.market) for r in ex.itertuples()]
        ex["variety"] = [p[0] for p in parsed]
        ex = ex[ex.variety.notna()]
        # keep only the varieties we care about
        keep = {"RB", "HC", "BU", "FU", "TA", "FG", "SA", "SF", "SM", "RM", "OI"}
        ex = ex[ex.variety.isin(keep)]
        frames.append(ex[["symbol", "date", "close", "open_interest", "volume", "variety", "market"]])
    frames.append(load_sina_dce(dce_vars))
    allc = pd.concat(frames, ignore_index=True)
    allc["close"] = pd.to_numeric(allc["close"], errors="coerce")
    allc["open_interest"] = pd.to_numeric(allc["open_interest"], errors="coerce")
    allc["volume"] = pd.to_numeric(allc["volume"], errors="coerce")
    allc = allc.dropna(subset=["close", "open_interest"])
    print(f"合约记录: {len(allc):,}  品种 {allc.variety.nunique()}  日期 {allc.date.min()} -> {allc.date.max()}")
    panel = main_contract_returns(allc)
    panel.index = pd.to_datetime(panel.index)
    return panel.sort_index()


if __name__ == "__main__":
    p = build()
    p.to_pickle(os.path.join(DATA, "panel_ext.pkl"))
    print(f"\n面板: {p.shape[1]} 品种 x {len(p)} 天")
    print(f"{p.index.min().date()} -> {p.index.max().date()}")
    print("\n各品种有效天数 / 起始:")
    for c in p.columns:
        s = p[c].dropna()
        print(f"  {c:<4} {len(s):>5} 天  {s.index[0].date()}  ({len(s)/244:.1f} 年)")
