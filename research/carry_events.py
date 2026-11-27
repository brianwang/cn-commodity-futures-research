"""Event study: when a calendar spread is abnormally wide, does it converge?

Control is INTERNAL: for each contract pair we compare the forward change of the
spread on event days against the same pair's own unconditional forward change over
the same horizon. That removes both the mechanical passage-of-time decay and any
per-pair level effect, without needing to know the storage fee.

Sign convention: carry = F_far - F_near (元/吨). "Wide" = far unusually expensive.
Trading a wide spread means SHORT the spread (sell far, buy near), which profits
when carry falls.
"""
import os, pickle
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
df = pickle.load(open(os.path.join(HERE, "data", "calendar.pkl"), "rb"))
rng = np.random.default_rng(31)


def forward_changes(df, horizon):
    """Per contract pair, the change in carry `horizon` trading rows ahead."""
    out = []
    for (n, f), g in df.groupby(["near", "far"]):
        g = g.sort_values("date")
        v = g.carry.values
        fc = np.full(len(v), np.nan)
        if len(v) > horizon:
            fc[:-horizon] = v[horizon:] - v[:-horizon]
        h = g.copy()
        h["fwd"] = fc
        out.append(h)
    return pd.concat(out, ignore_index=True)


def zscore_within_pair(g, win=60, minobs=30):
    g = g.sort_values("date").copy()
    s = g.carry
    ma = s.rolling(win, min_periods=minobs).mean()
    sd = s.rolling(win, min_periods=minobs).std()
    g["z"] = (s - ma) / sd
    return g


def study(horizon=10, z_entry=2.0, cooldown=5):
    d = forward_changes(df, horizon)
    d = d.dropna(subset=["fwd"])
    parts = []
    for (n, f), g in d.groupby(["near", "far"]):
        h = zscore_within_pair(g)
        h["near"], h["far"] = n, f
        parts.append(h)
    d = pd.concat(parts, ignore_index=True).dropna(subset=["z"])

    rows = []
    for (n, f), g in d.groupby(["near", "far"]):
        g = g.sort_values("date")
        base = g.fwd.values
        if len(base) < 40:
            continue
        for side, cond in (("wide", g.z.values >= z_entry), ("narrow", g.z.values <= -z_entry)):
            idx, last = [], -10**9
            for i, c in enumerate(cond):
                if c and i - last >= cooldown:
                    idx.append(i)
                    last = i
            if not idx:
                continue
            ev = base[idx]
            # short the spread when wide -> profit = -fwd ; long when narrow -> +fwd
            pnl = -ev if side == "wide" else ev
            rows.append(dict(pair=f"{n}-{f}", side=side, n=len(idx),
                             ev_mean=pnl.mean(), base_mean=(-base.mean() if side == "wide"
                                                            else base.mean()),
                             excess=pnl.mean() - (-base.mean() if side == "wide" else base.mean()),
                             pnl=pnl))
    return rows


def summarise(rows, label):
    if not rows:
        print(f"{label}: 无事件")
        return
    allp = np.concatenate([r["pnl"] for r in rows])
    excess = np.array([r["excess"] for r in rows])
    n_pair = len(rows)
    n_ev = sum(r["n"] for r in rows)
    boot = np.array([rng.choice(allp, len(allp), replace=True).mean() for _ in range(5000)])
    lo, hi = np.percentile(boot, [2.5, 97.5])
    pos = int((excess > 0).sum())
    # sign test on independent-ish groups
    from scipy import stats
    p_sign = stats.binomtest(pos, n_pair, 0.5, alternative="greater").pvalue
    sig = "" if lo <= 0 <= hi else "  ← CI 不含0"
    print(f"{label}")
    print(f"    {n_pair}组 / {n_ev}事件 | pooled 均值 {allp.mean():+7.1f}元/吨 "
          f"[95% {lo:+7.1f}, {hi:+7.1f}]{sig}")
    print(f"    组均 {excess.mean():+7.1f} | 正超额组 {pos}/{n_pair} (符号检验 p={p_sign:.3f})")


def sym_of(pair):
    from calspread import SYMBOLS
    for s in sorted(SYMBOLS, key=len, reverse=True):
        if pair.startswith(s):
            return s
    return pair[:2]


def main():
    print("carry 单位 = 元/吨; 超额 = 事件日前瞻变化 − 同一合约对的无条件前瞻变化\n")
    for h in (5, 10, 20):
        for z in (1.5, 2.0, 2.5):
            rows = study(horizon=h, z_entry=z)
            summarise([r for r in rows if r["side"] == "wide"], f"H={h:<2} z>={z:<3} 宽价差 → 做空价差")
            summarise([r for r in rows if r["side"] == "narrow"], f"H={h:<2} z<=-{z:<3} 窄价差 → 做多价差")
            print()

    print("=" * 78)
    print("按品种拆解 (H=10, z>=2.0, 宽价差做空)")
    rows = [r for r in study(horizon=10, z_entry=2.0) if r["side"] == "wide"]
    by = {}
    for r in rows:
        by.setdefault(sym_of(r["pair"]), []).append(r)
    print(f"{'品种':<6}{'组数':>5}{'事件':>6}{'组均超额':>10}{'正组':>8}")
    for sym, rs in sorted(by.items(), key=lambda x: -np.mean([r["excess"] for r in x[1]])):
        ex = np.array([r["excess"] for r in rs])
        print(f"{sym:<6}{len(rs):>5}{sum(r['n'] for r in rs):>6}{ex.mean():>10.1f}"
              f"{int((ex>0).sum()):>5}/{len(rs):<3}")


if __name__ == "__main__":
    main()
