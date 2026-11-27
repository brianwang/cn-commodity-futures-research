#!/usr/bin/env python3
"""下载 KQ.m@SHFE.rb 的 1 分钟 K 线（2025-01-01 ~ 2025-03-01）并做完整性检查。

用法
----
    printf '%s\\n%s' '手机号' '密码' > ~/.tq_auth && chmod 600 ~/.tq_auth
    python3 research/tq_download_rb_1min.py

时区（实测修正）
--------------
`get_kline_serial` 返回的 `datetime` 是**真 UTC epoch 纳秒**，不是北京时间。
直接 `pd.to_datetime(x, unit='ns')` 得到的是 UTC，会把整条时间轴偏移 8 小时。
实测证据：原始小时分布是 {01,02,03,05,06,13,14}，+8 后正好对应螺纹钢的
09:00-11:30 / 13:30-15:00 / 21:00-23:00 三个时段。
正确做法：
    pd.to_datetime(x, unit='ns', utc=True).dt.tz_convert('Asia/Shanghai').dt.tz_localize(None)

主连 (KQ.m@) 的含义
-------------------
`KQ.m@SHFE.rb` 不是某一个真实合约，而是「当日主力合约」拼接出来的连续序列。
主力切换时序列会在新合约的价格上继续，**不做复权**，因此换月当天会出现价格跳空，
这个跳空不是真实盈亏。要研究策略收益必须自己处理（在合约内算收益再串联），
或者改用具体合约（如 SHFE.rb2505）或指数（KQ.i@SHFE.rb）。

无交易时段不算缺失
------------------
螺纹钢的交易时段（北京时间）是：
    夜盘 21:00-23:00，上午 09:00-10:15 / 10:30-11:30，下午 13:30-15:00
每个完整交易日应有 120+75+60+90 = 345 根 1 分钟 K 线。
夜盘、周末、法定节假日**本来就没有数据**，一律不计入缺失。
"""
import os
import sys
import time
from datetime import date

import pandas as pd

SYMBOL = "KQ.m@SHFE.rb"
DUR_SEC = 60
START = date(2025, 1, 1)
END = date(2025, 3, 1)
CSV_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rb_1min_2025Q1.csv")

# (名称, 起始含, 结束不含, 该时段应有的 1 分钟 bar 数)
SESSIONS = [
    ("夜盘", "21:00", "23:00", 120),
    ("上午一", "09:00", "10:15", 75),
    ("上午二", "10:30", "11:30", 60),
    ("下午", "13:30", "15:00", 90),
]
BARS_PER_DAY = sum(s[3] for s in SESSIONS)   # 345


# ---------------------------------------------------------------- 认证
def load_auth():
    p = os.path.expanduser("~/.tq_auth")
    if not os.path.exists(p):
        sys.exit("缺少 ~/.tq_auth。请运行：\n"
                 "  printf '%s\\n%s' '手机号' '密码' > ~/.tq_auth && chmod 600 ~/.tq_auth")
    lines = [x.strip() for x in open(p).read().splitlines() if x.strip()]
    if len(lines) < 2:
        sys.exit("~/.tq_auth 需要两行：第一行手机号，第二行密码")
    return lines[0], lines[1]


# ---------------------------------------------------------------- 权限预检
def check_permission(api, dur=DUR_SEC):
    """下载之前先确认账号能拿到该标的的 1 分钟数据，以及能回溯到多早。

    免费版不提供长历史的任意周期 K 线，所以这一步必须先跑：
    如果最早可得数据晚于 START，后面的下载会静默地只拿到一部分。
    """
    print("[1/4] 权限与数据可用性预检 ...")
    try:
        k = api.get_kline_serial(SYMBOL, dur, data_length=8964)
        # 裸 wait_update() 会无限阻塞；用 deadline 做有界等待
        t0 = time.time()
        while time.time() - t0 < 30 and k["close"].notna().sum() == 0:
            api.wait_update(deadline=time.time() + 2)
    except Exception as e:
        sys.exit(f"  ✗ 无法订阅 {SYMBOL} 的 {dur}s K线：{type(e).__name__}: {e}")

    valid = k["close"].notna()
    if not valid.any():
        sys.exit(f"  ✗ 订阅成功但没有任何有效数据，账号可能无该品种行情权限")

    t = pd.to_datetime(k.datetime[valid.values], unit="ns")
    earliest, latest = t.iloc[0], t.iloc[-1]
    print(f"  标的      : {SYMBOL}（主连，不复权）")
    print(f"  可回溯至  : {earliest}")
    print(f"  最新一根  : {latest}")
    print(f"  本次请求  : {START} ~ {END}")

    if earliest.date() > END:
        print(f"  ✗ 账号最早只能到 {earliest.date()}，晚于请求区间的结束日 {END}。")
        print(f"    免费版的分钟线只保留最近约 1 个月（约 8964 根上限）。")
        print(f"    请求区间内没有任何可得数据，下载会得到空文件——已中止。")
        print(f"    若要长历史，只能改用日线（免费版日线可回溯到 2016 年）。")
        return "out_of_range"
    if earliest.date() > START:
        print(f"  ⚠ 账号最早只能到 {earliest.date()}，早于该日的部分将没有数据。")
        print(f"    这通常是免费版的历史权限限制；继续下载，但结论里要按实际覆盖区间解读。")
        return "partial"
    print("  ✓ 请求区间在可回溯范围内")
    return "ok"


# ---------------------------------------------------------------- 下载
def download(api, dur=DUR_SEC):
    from tqsdk.tools import DataDownloader

    print(f"\n[2/4] 开始下载 -> {CSV_PATH}")
    try:
        dl = DataDownloader(api, symbol_list=SYMBOL, dur_sec=dur,
                            start_dt=START, end_dt=END, csv_file_name=CSV_PATH)
    except Exception as e:
        if "不支持下载历史数据" in str(e):
            print("  ⚠ 免费版不支持 DataDownloader（付费功能），降级为订阅最近可得数据")
            return download_via_serial(api, dur)
        raise
    t0 = time.time()
    last = -1.0
    while not dl.is_finished():
        api.wait_update(deadline=time.time() + 2)
        p = dl.get_progress()
        if p - last >= 1.0:                      # 每 1% 打一次，避免刷屏
            print(f"\r  进度 {p:5.1f}%  已用 {time.time()-t0:5.0f}s", end="", flush=True)
            last = p
    print(f"\r  进度 100.0%  用时 {time.time()-t0:.0f}s          ")
    if not os.path.exists(CSV_PATH):
        sys.exit("  ✗ 下载结束但没有生成文件")
    print(f"  ✓ 完成，文件 {os.path.getsize(CSV_PATH)/1024:.0f} KB")


def download_via_serial(api, dur):
    """免费版降级路径：订阅最近 8964 根 bar 并自行落盘。

    与 DataDownloader 的区别：只能拿到最近约 8964 根，不能指定任意历史区间。
    """
    k = api.get_kline_serial(SYMBOL, dur, data_length=8964)
    t0 = time.time()
    while time.time() - t0 < 60 and k["close"].notna().sum() == 0:
        api.wait_update(deadline=time.time() + 2)
    df = pd.DataFrame(k)
    df["datetime"] = df["datetime"].astype("int64")
    df["symbol"] = SYMBOL
    dt = (pd.to_datetime(df["datetime"], unit="ns", utc=True)
          .dt.tz_convert("Asia/Shanghai").dt.tz_localize(None))
    lo = pd.Timestamp(START)
    hi = pd.Timestamp(END) + pd.Timedelta(days=1)
    df = df[(dt >= lo) & (dt < hi)].sort_values("datetime").reset_index(drop=True)
    cols = ["symbol", "datetime", "open", "high", "low", "close",
            "volume", "open_oi", "close_oi"]
    for c in cols:
        if c not in df.columns:
            df[c] = None
    df[cols].to_csv(CSV_PATH, index=False)
    print(f"  ✓ 已写 {len(df):,} 行 -> {CSV_PATH}")
    return True


# ---------------------------------------------------------------- 检查
def read_csv(path):
    """读 CSV 并统一成北京时间的 naive datetime。

    datetime 列可能是整数时间戳，也可能是格式化字符串。整数的时间单位不能想当然
    按纳秒处理——pandas 3.x 起 datetime64 的默认分辨率不再是固定的 ns，
    误判会让整条时间轴偏移 1000 倍。这里按数值量级推断单位。
    """
    df = pd.read_csv(path)
    col = "datetime" if "datetime" in df.columns else df.columns[1]
    if pd.api.types.is_numeric_dtype(df[col]):
        v = pd.to_numeric(df[col], errors="coerce")
        mag = abs(v.dropna().median())
        if mag > 1e17:
            unit = "ns"
        elif mag > 1e14:
            unit = "us"
        elif mag > 1e11:
            unit = "ms"
        else:
            unit = "s"
        print(f"  datetime 为整数时间戳，按 {unit} 解析（量级 {mag:.3g}）")
        # 实测：原始值是 UTC 真 epoch（小时分布 01/02/03/05/06/13/14，+8 后正好是
        # 09-11 / 13-14 / 21-22 的交易时段）。必须转成北京时间再判定时段。
        df["dt"] = (pd.to_datetime(v, unit=unit, utc=True)
                    .dt.tz_convert("Asia/Shanghai").dt.tz_localize(None))
    else:
        df["dt"] = pd.to_datetime(df[col])
        if getattr(df["dt"].dt, "tz", None) is not None:
            df["dt"] = df["dt"].dt.tz_convert("Asia/Shanghai").dt.tz_localize(None)
    return df.sort_values("dt").reset_index(drop=True)


def session_of(ts):
    """返回该时间点所属时段名，不属于任何时段则 None。"""
    hm = ts.strftime("%H:%M")
    for name, s, e, _n in SESSIONS:
        if s <= hm < e:
            return name
    return None


def analyze(df):
    """完整性检查：时间范围 / 重复 / 缺失（按时段判定，不把休市当缺失）。

    日盘与夜盘分开统计，因为**夜盘属于下一个交易日**（周五 21:00 的夜盘算周一）。
    按日历日归组会把夜盘记到前一个交易日头上，所以这里只用日历日看夜盘窗口，
    用"当日有日盘"来认定交易日。
    """
    print(f"\n[3/4] 完整性检查")
    print(f"  行数        : {len(df):,}")
    print(f"  时间范围    : {df.dt.min()}  ~  {df.dt.max()}")
    print(f"  日历跨度    : {(df.dt.max()-df.dt.min()).days} 天")

    dup = df.dt.duplicated(keep=False)
    n_dup = int(df.dt.duplicated().sum())
    print(f"  重复时间戳  : {n_dup} 条" + ("" if n_dup == 0 else "  ← 需要去重后再用"))
    if n_dup:
        print(f"    例: {df.loc[dup, 'dt'].head(5).tolist()}")

    df = df.assign(session=df.dt.map(session_of))
    outside = df[df.session.isna()]
    print(f"  时段外数据  : {len(outside)} 条" + ("" if len(outside) == 0 else "  ← 异常，需人工核对"))
    if len(outside):
        print(f"    例: {outside.dt.head(5).tolist()}")

    ins = df.dropna(subset=["session"]).copy()
    # 重复行会让某个时段"超满"，把缺失算成负数。计数前先去重；重复本身已单独报告。
    ins = ins.drop_duplicates(subset=["dt"])
    ins["d"] = ins.dt.dt.date
    cnt = ins.groupby(["d", "session"]).size().unstack(fill_value=0)

    day_sessions = [s for s in SESSIONS if s[0] != "夜盘"]
    night = [s for s in SESSIONS if s[0] == "夜盘"][0]
    trading_days = sorted({d for d in cnt.index
                           if any(cnt.loc[d].get(s[0], 0) > 0 for s in day_sessions)})

    # ---- 日盘：交易日必须三个时段都满
    partial, missing_day = [], 0
    exp_day = sum(s[3] for s in day_sessions)
    got_day = 0
    for d in trading_days:
        row = cnt.loc[d]
        for name, _s, _e, expect in day_sessions:
            got = int(row.get(name, 0))
            got_day += got
            if got != expect:
                partial.append((d, name, got, expect))
                missing_day += expect - got
    exp_day_total = len(trading_days) * exp_day

    # ---- 夜盘：只检查"本来就有夜盘数据"的日历日；整日没有的单独列出，不算缺失
    night_days = [d for d in cnt.index if cnt.loc[d].get(night[0], 0) > 0]
    missing_night, night_partial = 0, []
    for d in night_days:
        got = int(cnt.loc[d].get(night[0], 0))
        if got != night[3]:
            night_partial.append((d, got, night[3]))
            missing_night += night[3] - got
    exp_night_total = len(night_days) * night[3]
    got_night = sum(int(cnt.loc[d].get(night[0], 0)) for d in night_days)

    print(f"\n  交易日数    : {len(trading_days)} 天（以当日有日盘数据为准）")
    print(f"  -- 日盘 --")
    print(f"    应有      : {exp_day_total:,} 根 ({len(trading_days)} 天 × {exp_day})")
    print(f"    实际      : {got_day:,} 根")
    print(f"    缺失      : {missing_day:,} 根"
          + (f"  ({missing_day/exp_day_total*100:.2f}%)" if exp_day_total else ""))
    print(f"  -- 夜盘 --")
    print(f"    有夜盘的日历日: {len(night_days)} 天")
    print(f"    应有      : {exp_night_total:,} 根 ({len(night_days)} 天 × {night[3]})")
    print(f"    实际      : {got_night:,} 根")
    print(f"    缺失      : {missing_night:,} 根"
          + (f"  ({missing_night/exp_night_total*100:.2f}%)" if exp_night_total else ""))

    if partial or night_partial:
        print(f"\n  不完整时段  : 日盘 {len(partial)} 处, 夜盘 {len(night_partial)} 处")
        for d, name, got, expect in partial[:10]:
            print(f"    {d} {name:<5} {got:>3}/{expect} 根")
        for d, got, expect in night_partial[:5]:
            print(f"    {d} 夜盘   {got:>3}/{expect} 根")
        rest = len(partial) + len(night_partial) - 15
        if rest > 0:
            print(f"    ... 另有 {rest} 处")
    else:
        print("  不完整时段  : 无，每个出现过的时段都是满的")

    # ---- 明确说明哪些是"休市，不是缺失"
    all_days = pd.date_range(df.dt.min().date(), df.dt.max().date(), freq="D").date
    idle = [d for d in all_days if d not in set(trading_days)]
    no_night = [d for d in idle if d not in set(night_days)]
    print(f"\n  休市/无数据日: {len(idle)} 天（周末与法定节假日），**不计入缺失**")
    print(f"    其中整日无任何数据: {len(no_night)} 天")
    if idle:
        print(f"    区间: {idle[0]} ~ {idle[-1]}，共 {len(idle)} 天")
    return dict(n=len(df), dup=n_dup, trading_days=len(trading_days),
                missing=missing_day + missing_night,
                partial=len(partial) + len(night_partial),
                exp=exp_day_total + exp_night_total)


def main():
    global SYMBOL, START, END, CSV_PATH
    import argparse
    ap = argparse.ArgumentParser(description="下载期货 K 线并做完整性检查")
    ap.add_argument("--symbol", default=SYMBOL, help="合约代码，如 KQ.m@SHFE.rb")
    ap.add_argument("--start", help="起始日期 YYYY-MM-DD")
    ap.add_argument("--end", help="结束日期 YYYY-MM-DD")
    ap.add_argument("--out", help="输出 CSV 路径")
    ap.add_argument("--dur", type=int, default=DUR_SEC, help="周期秒数，60=1分钟")
    a = ap.parse_args()
    if a.symbol: SYMBOL = a.symbol
    if a.start: START = date.fromisoformat(a.start)
    if a.end: END = date.fromisoformat(a.end)
    if a.out: CSV_PATH = a.out
    dur = a.dur

    user, pwd = load_auth()
    from tqsdk import TqApi, TqAuth
    api = TqApi(auth=TqAuth(user, pwd))
    try:
        status = check_permission(api, dur)
        if status == "out_of_range":
            sys.exit("\n已中止：请求区间不在可回溯范围内，没有可下载的数据。")
        download(api, dur)
    finally:
        api.close()

    print(f"\n[4/4] 结果解读")
    df = read_csv(CSV_PATH)
    res = analyze(df)
    print(f"\n  小结: {res['trading_days']} 个交易日, {res['n']:,} 行, "
          f"重复 {res['dup']} 条, 时段内缺失 {res['missing']} 根, "
          f"{res['partial']} 个不完整时段")


if __name__ == "__main__":
    main()
