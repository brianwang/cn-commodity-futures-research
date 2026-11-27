"""Time-series momentum across Chinese commodity futures.

Splicing discipline (the mistake that poisoned the earlier work): returns are
computed WITHIN a contract and only then chained. When the main contract rolls,
the next return is the new contract's own return, so no artificial jump ever
enters the return series. Prices are never spliced.

Signal: sign of the trailing L-day cumulative return, held H days.
Execution: signal at close of t, position earned from t+1.
"""
import os, pickle
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = pickle.load(open(os.path.join(HERE, "data", "all.pkl"), "rb"))

SYMBOLS = ["EB", "L", "PP", "V", "RB", "HC", "Y", "P", "OI", "M", "RM", "C", "CS",
           "JM", "J", "SA", "FG", "SF", "SM", "BU", "FU", "TA", "EG"]
MIN_OI = 5000


def contracts_of(sym):
    out = []
    for c in CACHE:
        if c.startswith(sym):
            suf = c[len(sym):]
            if len(suf) == 4 and suf.isdigit() and len(CACHE[c]) >= 30:
                out.append(c)
    return out


def main_contract_path(sym, hysteresis=1.10):
    """Forward-only, hysteresis main-contract selection. Returns [(date, contract, price)]."""
    cs = contracts_of(sym)
    if not cs:
        return []
    by_date = {}
    for c in cs:
        for d, (p, oi, vol) in CACHE[c].items():
            if oi < MIN_OI or vol <= 0:
                continue
            by_date.setdefault(d, {})[c] = (p, oi)
    out, cur = [], None
    for d in sorted(by_date):
        cands = by_date[d]
        if cur is None or cur not in cands:
            cur = max(cands, key=lambda k: cands[k][1])
        else:
            better = [k for k, v in cands.items()
                      if int(k[len(sym):]) > int(cur[len(sym):]) and v[1] > cands[cur][1] * hysteresis]
            if better:
                cur = max(better, key=lambda k: cands[k][1])
        out.append((d, cur, cands[cur][0]))
    return out


def return_series(sym):
    """Daily returns computed within-contract; NaN on the roll day itself."""
    path = main_contract_path(sym)
    if len(path) < 100:
        return None
    df = pd.DataFrame(path, columns=["date", "contract", "price"])
    prev_c = df.contract.shift(1)
    prev_p = df.price.shift(1)
    r = np.where(df.contract.values == prev_c.values, df.price.values / prev_p.values - 1, np.nan)
    df["ret"] = r
    return df.set_index("date")[["contract", "price", "ret"]]


def build_panel():
    rets = {}
    for s in SYMBOLS:
        d = return_series(s)
        if d is not None and d.ret.notna().sum() > 250:
            rets[s] = d.ret
    return pd.DataFrame(rets).sort_index()


def tsmom(prices_ret, lookback=252, hold=21, vol_target=None, cost_bp=3.0):
    """Position = sign of trailing cumulative return, refreshed every `hold` days."""
    idx = prices_ret.index
    out = pd.DataFrame(index=idx, columns=prices_ret.columns, dtype=float)
    for c in prices_ret.columns:
        r = prices_ret[c]
        cum = (1 + r.fillna(0)).cumprod()
        mom = cum / cum.shift(lookback) - 1
        sig = np.sign(mom)
        # hold: refresh the signal only every `hold` days to cut turnover
        sig_held = sig.where(np.arange(len(sig)) % hold == 0).ffill()
        out[c] = sig_held
    pos = out.shift(1)                       # trade on next bar
    if vol_target is not None:
        vol = prices_ret.rolling(60).std() * np.sqrt(252)
        scale = (vol_target / vol).clip(upper=3.0)
        pos = pos * scale
    gross = (pos * prices_ret).mean(axis=1)  # equal weight across live varieties
    turn = pos.diff().abs().mean(axis=1)
    net = gross - turn * cost_bp / 1e4
    return net.dropna(), gross.dropna(), pos


def stats(r, ann=252):
    r = r.dropna()
    if len(r) < 60:
        return dict(n=len(r))
    sharpe = r.mean() / r.std(ddof=1) * np.sqrt(ann)
    eq = (1 + r).cumprod()
    dd = (eq / eq.cummax() - 1).min()
    # Newey-West t-stat on the mean
    x = r.values - r.values.mean()
    L = int(np.floor(4 * (len(r) / 100) ** (2 / 9)))
    g0 = (x * x).mean()
    s = g0
    for l in range(1, L + 1):
        gl = (x[l:] * x[:-l]).mean()
        s += 2 * (1 - l / (L + 1)) * gl
    se = np.sqrt(max(s, 1e-12) / len(r))
    t = r.mean() / se if se > 0 else np.nan
    return dict(n=len(r), ann=r.mean() * ann, vol=r.std(ddof=1) * np.sqrt(ann),
                sharpe=sharpe, t=t, maxdd=dd, total=eq.iloc[-1] - 1)


if __name__ == "__main__":
    panel = build_panel()
    print(f"面板: {panel.shape[1]} 个品种, {panel.index.min()} -> {panel.index.max()}, {len(panel)} 天")
    print(f"有效品种数(有数据的列): {panel.notna().sum().to_dict()}\n")

    print(f"{'回看':>5}{'持有':>5}{'年化':>8}{'波动':>7}{'Sharpe':>8}{'NW-t':>7}{'最大回撤':>9}{'累计':>8}")
    print("-" * 58)
    rows = []
    for L in (63, 126, 252, 504):
        for H in (21, 63):
            net, gross, pos = tsmom(panel, lookback=L, hold=H)
            s = stats(net)
            if s.get("n", 0) < 60:
                continue
            rows.append((L, H, s))
            print(f"{L:>5}{H:>5}{s['ann']*100:>7.1f}%{s['vol']*100:>6.1f}%{s['sharpe']:>8.2f}"
                  f"{s['t']:>7.2f}{s['maxdd']*100:>8.1f}%{s['total']*100:>7.1f}%")
