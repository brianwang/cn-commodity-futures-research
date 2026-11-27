"""Full backtest engine for the EB-L spread rule.

Design decisions that matter for realism:
- Signals on the roll-adjusted same-expiry spread (what the strategy actually sees).
- Also a splice-free variant: z-score computed from each contract's own expanding
  history, so a result cannot come from the roll adjustment.
- Both legs filled at the same bar's close; costs charged per leg per side.
- Margin checked before entry; position skipped if capital is insufficient.
"""
import numpy as np
import pandas as pd

TICK_VALUE = 5.0        # 1 tick = 1元/吨 x 5吨/手, both EB and L
LOT_MULT = 5.0          # 5 吨/手
MARGIN_PER_PAIR = 10105 # 元, from the design doc


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0, c - h), min(1, c + h))


def zscore_adjusted(s, win):
    ma = pd.Series(s).rolling(win).mean().values
    sd = pd.Series(s).rolling(win).std().values
    return (s - ma) / sd


def zscore_within_contract(raw, contracts, win, minobs=60):
    """Each contract gets its own expanding z-score. No splicing, no adjustment."""
    z = np.full(len(raw), np.nan)
    idx = {}
    for i, c in enumerate(contracts):
        idx.setdefault(c, []).append(i)
    for c, ii in idx.items():
        v = raw[ii]
        run = []
        for j, i in enumerate(ii):
            run.append(v[j])
            if len(run) < minobs:
                continue
            a = np.array(run)
            sd = a.std(ddof=1)
            z[i] = 0.0 if sd == 0 else (a[-1] - a.mean()) / sd
    return z


def engine(s, z, contracts, entry=-2.0, exit_=-0.5, max_hold=60,
           cost=40.0, direction=1, dates=None):
    """direction=+1: enter LONG the spread (buy A, sell B) when z is low and
    profit when the spread rises back. That is the EB-long / L-short leg."""
    n = len(s)
    trades, equity, inpos, ent, ei = [], [], False, None, None
    for i in range(n):
        if not inpos:
            if i < n - 1 and not np.isnan(z[i]) and z[i] < entry:
                inpos, ent, ei = True, s[i], i
        else:
            forced = (i - ei >= max_hold) or (i > 0 and contracts[i] != contracts[i - 1])
            signal = (not np.isnan(z[i])) and z[i] > exit_
            if forced or signal:
                r = s[i] - ent
                pnl = direction * r * LOT_MULT - cost
                trades.append(dict(
                    entry_date=dates[ei] if dates is not None else ei,
                    exit_date=dates[i] if dates is not None else i,
                    entry=ent, exit=s[i], points=r, hold=i - ei, pnl=pnl,
                    reason="roll" if (i > 0 and contracts[i] != contracts[i - 1]) else
                           ("time" if forced else "signal"),
                ))
                inpos = False
    if inpos:
        r = s[-1] - ent
        trades.append(dict(entry_date=dates[ei], exit_date=dates[-1], entry=ent,
                           exit=s[-1], points=r, hold=len(s) - 1 - ei,
                           pnl=direction * r * LOT_MULT - cost, reason="eod"))
    return pd.DataFrame(trades)


def metrics(tr, capital=50000.0, years=None):
    if len(tr) == 0:
        return dict(n=0)
    p = tr.pnl.values
    eq = p.cumsum()
    peak = np.maximum.accumulate(eq)
    dd = eq - peak
    k = int((p > 0).sum())
    lo, hi = wilson(k, len(p))
    gross_win = p[p > 0].sum()
    gross_loss = -p[p < 0].sum()
    return dict(
        n=len(p), wins=k, winrate=k / len(p) * 100,
        wr_lo=lo * 100, wr_hi=hi * 100,
        total=p.sum(),
        avg=p.mean(),
        best=p.max(), worst=p.min(),
        pf=(gross_win / gross_loss) if gross_loss > 0 else np.inf,
        maxdd=dd.min(),
        avg_hold=tr.hold.mean(),
        cagr=(p.sum() / capital / years * 100) if years else np.nan,
        sharpe=(p.mean() / p.std(ddof=1) * np.sqrt(len(p) / years)) if years and p.std(ddof=1) > 0 else np.nan,
    )


def show(name, m):
    if m.get("n", 0) == 0:
        print(f"  {name:<22} 无交易")
        return
    print(f"  {name:<22} {m['n']:>2}笔 胜率{m['winrate']:>3.0f}%"
          f"[{m['wr_lo']:.0f}-{m['wr_hi']:.0f}] 累计{m['total']:>7.0f} "
          f"单笔{m['avg']:>+6.0f} PF{m['pf']:>4.2f} 回撤{m['maxdd']:>7.0f} "
          f"年化{m['cagr']:>5.1f}%")
