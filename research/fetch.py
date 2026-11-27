"""Fetch per-contract daily klines from Sina and build same-month spread series.

Why per-contract: the strategy trades EB_M - L_M on the SAME expiry. A continuous
series like EB0 splices different months and its spread carries roll noise that
does not exist in the traded object. Expired contracts are still served by Sina,
so the whole history can be rebuilt leg-by-leg.
"""
import json, os, re, pickle, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

DATA = os.path.join(os.path.dirname(__file__), "data")
os.makedirs(DATA, exist_ok=True)

UA = {"Referer": "https://finance.sina.com.cn", "User-Agent": "Mozilla/5.0"}


def fetch(sym):
    fp = os.path.join(DATA, f"{sym}.pkl")
    if os.path.exists(fp):
        return pickle.load(open(fp, "rb"))
    url = (f"https://stock2.finance.sina.com.cn/futures/api/jsonp.php/var%20_{sym}=/"
           f"InnerFuturesNewService.getDailyKLine?symbol={sym}")
    out = []
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers=UA)
            txt = urllib.request.urlopen(req, timeout=25).read().decode("utf-8", "ignore")
            m = re.search(r"=\s*\((\[.*\])\)", txt)
            if m:
                out = json.loads(m.group(1))
            break
        except Exception:
            time.sleep(1 + attempt)
    pickle.dump(out, open(fp, "wb"))
    return out


def series(sym):
    """{date: (close, oi, volume)}"""
    return {r["d"]: (float(r["c"]), float(r.get("p") or 0), float(r.get("v") or 0))
            for r in fetch(sym)}


def contracts(symbol, years, months=(1, 5, 9)):
    return [f"{symbol}{y % 100:02d}{m:02d}" for y in years for m in months]


def build_all(symbols, years, months_by_symbol):
    jobs = []
    for s in symbols:
        jobs += contracts(s, years, months_by_symbol.get(s, (1, 5, 9)))
    jobs = list(dict.fromkeys(jobs))
    print(f"fetching {len(jobs)} contract series ...")
    with ThreadPoolExecutor(max_workers=8) as ex:
        list(ex.map(fetch, jobs))
    return {c: series(c) for c in jobs}


def main_contract_spread(leg_a, leg_b, cache, hysteresis=1.10):
    """Per date, hold one expiry until another expiry's open interest clears it by
    `hysteresis`, and only ever roll FORWARD. Without the hysteresis the main
    contract flickers around the OI crossover and the roll adjustment explodes."""
    by_date = {}
    for c in cache:
        if not c.startswith(leg_a):
            continue
        suffix = c[len(leg_a):]
        if len(suffix) != 4 or not suffix.isdigit():  # "P" must not match "PP2101"
            continue
        cb = leg_b + suffix
        if cb not in cache:
            continue
        for d, (pa, oa, va) in cache[c].items():
            if d not in cache[cb]:
                continue
            pb, ob, vb = cache[cb][d]
            if oa <= 0 or ob <= 0 or va <= 0 or vb <= 0:
                continue
            by_date.setdefault(d, {})[suffix] = (oa + ob, c, cb, pa, pb, va, vb)

    rows = []
    cur = None
    for d in sorted(by_date):
        cands = by_date[d]
        if cur is None or cur not in cands:
            cur = max(cands, key=lambda k: cands[k][0])
        else:
            cur_oi = cands[cur][0]
            better = [k for k, v in cands.items() if int(k) > int(cur) and v[0] > cur_oi * hysteresis]
            if better:
                cur = max(better, key=lambda k: cands[k][0])
        oi, ca, cb, pa, pb, va, vb = cands[cur]
        rows.append({"d": d, "ca": ca, "cb": cb, "pa": pa, "pb": pb,
                     "v": min(va, vb), "oi": oi})
    return rows


if __name__ == "__main__":
    YEARS = range(2016, 2028)
    SHFE = {"RB", "HC", "BU", "FU", "NI", "SS", "AG", "AU"}
    months = {s: (1, 5, 10) if s in SHFE else (1, 5, 9) for s in
              ["EB", "L", "PP", "V", "RB", "HC", "Y", "P", "OI", "M", "RM", "C",
               "CS", "JM", "J", "SA", "FG", "SF", "SM", "BU", "FU", "TA", "EG"]}
    symbols = list(months)
    cache = build_all(symbols, YEARS, months)
    pickle.dump(cache, open(os.path.join(DATA, "all.pkl"), "wb"))
    ok = sum(1 for v in cache.values() if v)
    print(f"cached {ok}/{len(cache)} non-empty contract series")
