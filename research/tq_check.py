"""Probe what a 天勤 free-tier account actually provides.

Credentials come from ~/.tq_auth (line 1 = 手机号, line 2 = 密码), never printed.
Answers the only question that matters: how many years of daily history does the
free tier give, and is it enough to replace the 8.5-year Sina sample.
"""
import os, sys
import pandas as pd
from tqsdk import TqApi, TqAuth

p = os.path.expanduser("~/.tq_auth")
if not os.path.exists(p):
    print("缺少 ~/.tq_auth。请先写入：printf '%s\\n%s' '手机号' '密码' > ~/.tq_auth && chmod 600 ~/.tq_auth")
    sys.exit(1)
lines = [x.strip() for x in open(p).read().splitlines() if x.strip()]
if len(lines) < 2:
    print("~/.tq_auth 需要两行：第一行手机号，第二行密码")
    sys.exit(1)
user, pwd = lines[0], lines[1]
print(f"账号 {user[:3]}****{user[-2:]}，密码长度 {len(pwd)}\n")

api = TqApi(auth=TqAuth(user, pwd))

PROBES = [
    ("KQ.m@DCE.m",   86400, "豆粕主连 日线"),
    ("KQ.m@DCE.m",   3600,  "豆粕主连 60分钟"),
    ("KQ.m@SHFE.rb", 86400, "螺纹主连 日线"),
    ("KQ.m@CZCE.TA", 86400, "PTA主连 日线"),
    ("KQ.i@DCE.m",   86400, "豆粕指数 日线"),
    ("DCE.m2501",    86400, "豆粕2501 日线(分合约)"),
]

print(f"{'标的':<16}{'周期':<8}{'bars':>7}{'起始':>13}{'结束':>13}{'年数':>7}")
print("-" * 68)
for sym, dur, label in PROBES:
    try:
        k = api.get_kline_serial(sym, dur, data_length=10000)
        api.wait_update()
        t = pd.to_datetime(k.datetime, unit="ns")
        valid = k["close"].notna().sum()
        yrs = (t.iloc[-1] - t.iloc[0]).days / 365.25
        print(f"{label:<16}{'-':<8}{valid:>7}{str(t.iloc[0])[:10]:>13}{str(t.iloc[-1])[:10]:>13}{yrs:>7.1f}")
    except Exception as e:
        print(f"{label:<16}{'-':<8}{'FAIL':>7}  {type(e).__name__}: {str(e)[:70]}")

api.close()
print("\n完成。若日线起始早于 2015，免费版就足以替换现有样本。")
