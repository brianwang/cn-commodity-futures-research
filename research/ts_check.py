"""Verify a Tushare Pro token and report exactly what futures data it unlocks.

Token is read from the TS_TOKEN environment variable or ~/.tushare_token.
It is never printed back.
"""
import os
import sys

import pandas as pd
import tushare as ts

tok = os.environ.get("TS_TOKEN")
if not tok:
    p = os.path.expanduser("~/.tushare_token")
    if os.path.exists(p):
        tok = open(p).read().strip()
if not tok:
    print("没有找到 token。用法: TS_TOKEN=xxxx python3 ts_check.py  或写入 ~/.tushare_token")
    sys.exit(1)

ts.set_token(tok)
pro = ts.pro_api()


def tryit(label, fn):
    try:
        d = fn()
        return True, d
    except Exception as e:
        return False, f"{type(e).__name__}: {str(e)[:200]}"


print(f"token 长度 {len(tok)}，已载入\n")

ok, d = tryit("fut_basic", lambda: pro.fut_basic(exchange="DCE", fut_type="1"))
if not ok:
    print("fut_basic 失败：", d)
    print("\n→ token 无效，或积分不足以调用期货接口。")
    sys.exit(2)
print(f"fut_basic(DCE) OK: {len(d)} 个合约")
print(d.head(3).to_string())

ok2, d2 = tryit("fut_daily RB", lambda: pro.fut_daily(ts_code="RB.SHF",
                                                       start_date="20090101",
                                                       end_date="20261231"))
if ok2 and len(d2):
    d2 = d2.sort_values("trade_date")
    print(f"\nfut_daily(RB.SHF 加权指数) OK: {len(d2)} 行  "
          f"{d2.trade_date.iloc[0]} -> {d2.trade_date.iloc[-1]}")
else:
    print(f"\nfut_daily 失败/为空: {d2}")

# per-contract history depth
for code in ["RB1810.SHF", "RB2010.SHF", "M1801.DCE", "SR1801.ZCE", "C1801.DCE"]:
    ok3, d3 = tryit(code, lambda c=code: pro.fut_daily(ts_code=c, start_date="20000101",
                                                       end_date="20261231"))
    if ok3 and len(d3):
        d3 = d3.sort_values("trade_date")
        print(f"  {code:<12} {len(d3):>5} 行  {d3.trade_date.iloc[0]} -> {d3.trade_date.iloc[-1]}")
    else:
        print(f"  {code:<12} 空/失败 {str(d3)[:80]}")
