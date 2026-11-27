"""Pull per-contract daily data from the exchanges (via akshare) for SHFE and CZCE.

DCE is excluded: its site serves a JS challenge (HTTP 412) and defeating that
would mean circumventing their anti-bot protection. DCE varieties keep using the
Sina data we already have (2018+).

Writes research/data/exch_<MARKET>.pkl
"""
import os, sys, time
import pandas as pd
import akshare as ak

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "data")

PLAN = {
    "SHFE": range(2009, 2027),
    "CZCE": range(2012, 2027),
}


def pull(market, years):
    fp = os.path.join(OUT, f"exch_{market}.pkl")
    done = pd.read_pickle(fp) if os.path.exists(fp) else pd.DataFrame()
    have = set(done.date.unique()) if len(done) else set()
    for y in years:
        for m0, m1 in ((1, 4), (4, 7), (7, 10), (10, 13)):
            s = f"{y}{m0:02d}01"
            e = f"{y}{m1:02d}01" if m1 <= 12 else f"{y}1231"
            try:
                d = ak.futures_daily(start_date=s, end_date=e, market=market)
            except Exception as ex:
                print(f"  {market} {s}-{e}: {type(ex).__name__} {str(ex)[:60]}", flush=True)
                time.sleep(1.0)
                continue
            if len(d) == 0:
                continue
            d = d[~d.date.isin(have)]
            if len(d):
                d["market"] = market
                done = pd.concat([done, d], ignore_index=True)
                have |= set(d.date.unique())
                done.to_pickle(fp)
            print(f"  {market} {s}-{e}: +{len(d):>5} 行 (总 {len(done):,})", flush=True)
    print(f"{market} 完成: {len(done):,} 行, {done.date.min()} -> {done.date.max()}", flush=True)


if __name__ == "__main__":
    for mk in (sys.argv[1:] or ["SHFE", "CZCE"]):
        print(f"=== {mk} ===", flush=True)
        pull(mk, PLAN[mk])
