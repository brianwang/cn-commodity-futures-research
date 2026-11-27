"""Equity curve + spread + z."""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

for cand in ["Maple Mono NF CN", "方正粗宋简体", "仿宋_GB2312", "AR PL UMing TW MBE"]:
    try:
        font_manager.findfont(font_manager.FontProperties(family=cand), fallback_to_default=False)
        plt.rcParams["font.family"] = cand
        break
    except Exception:
        continue
plt.rcParams["axes.unicode_minus"] = False

from screen import spread_frame
from engine import engine, zscore_adjusted

df = spread_frame("EB", "L").reset_index(drop=True)
raw = df.raw.values
s, ca, ds = df.s.values, df.ca.values, df.d.values
dates = pd.to_datetime(ds)

z = zscore_adjusted(s, 120)
tr = engine(s, z, ca, dates=ds)

x = np.arange(len(s))
b = np.polyfit(x, s, 1)
detr = s - np.polyval(b, x)
tr_d = engine(detr, zscore_adjusted(detr, 120), ca, dates=ds)

rolls = [dates[i] for i in range(1, len(ca)) if ca[i] != ca[i - 1]]

fig, ax = plt.subplots(3, 1, figsize=(13, 11.5),
                       gridspec_kw={"height_ratios": [2, 1.3, 1.5]})

ax[0].plot(dates, raw, lw=1.1, color="#333", label="EB-L 同月价差(原始, 未调整)")
for r in rolls:
    ax[0].axvline(r, color="#bbb", lw=.6, ls=":")
for _, t in tr.iterrows():
    c = "#0a8f3c" if t.pnl > 0 else "#c62828"
    ax[0].scatter(pd.to_datetime(t.entry_date), df.raw.iloc[df.d[df.d == t.entry_date].index[0]]
                  if (df.d == t.entry_date).any() else np.nan, marker="^", s=85, color=c, zorder=5)
    ax[0].scatter(pd.to_datetime(t.exit_date), df.raw.iloc[df.d[df.d == t.exit_date].index[0]]
                  if (df.d == t.exit_date).any() else np.nan, marker="v", s=85, color=c, zorder=5)
ax[0].axhline(0, color="k", lw=.8)
ax[0].set_title("EB-L 同月价差 (▲入场 ▼出场; 绿=盈利 红=亏损; 竖点线=换月)", fontsize=12)
ax[0].legend(fontsize=9, loc="upper left")
ax[0].grid(alpha=.25)

ax[1].plot(dates, z, lw=1, color="#1565c0")
ax[1].axhline(-2, color="#0a8f3c", ls="--", lw=1.1, label="入场 z=-2.0")
ax[1].axhline(-0.5, color="#ef6c00", ls="--", lw=1.1, label="出场 z=-0.5")
ax[1].set_title("z 值 (120日均值/标准差)", fontsize=12)
ax[1].legend(fontsize=9)
ax[1].grid(alpha=.25)

eq_d = [dates[0]] + list(pd.to_datetime(tr.exit_date))
eq_v = np.concatenate([[0], tr.pnl.cumsum().values])
eq_d2 = [dates[0]] + list(pd.to_datetime(tr_d.exit_date))
eq_v2 = np.concatenate([[0], tr_d.pnl.cumsum().values])
ax[2].step(eq_d, eq_v, where="post", lw=1.8, color="#c62828", label=f"原策略 终值 {tr.pnl.sum():+.0f}元")
ax[2].step(eq_d2, eq_v2, where="post", lw=1.8, color="#1565c0",
           label=f"去掉价差趋势后 终值 {tr_d.pnl.sum():+.0f}元")
ax[2].axhline(0, color="k", lw=.8)
ax[2].set_title("累计盈亏 (元, 本金5万, 1对)", fontsize=12)
ax[2].legend(fontsize=9, loc="upper left")
ax[2].grid(alpha=.25)

plt.tight_layout()
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "eb_l_backtest.png")
plt.savefig(out, dpi=130)
print("saved", out, "趋势斜率 %.0f点/年" % (b[0] * 252))
