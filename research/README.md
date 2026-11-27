# research/ — 脚本说明

按研究阶段排列。所有脚本都从 `data/` 读缓存，缓存由 `fetch.py` / `exch_fetch.py` 生成
（**不进仓库**，见 `.gitignore`）。

## 数据获取

| 脚本 | 作用 | 输出 |
|---|---|---|
| `fetch.py` | 新浪分合约日线（2018+），含前推换月规则与同日价差构建 | `data/all.pkl` |
| `exch_fetch.py` | 交易所官网历史行情（SHFE 2009+ / CZCE 2012+）| `data/exch_*.pkl` |
| `panel_ext.py` | 三源合并成统一日线面板（**合约内算收益再串联**）| `data/panel_ext.pkl` |
| `tq_check.py` | 天勤账号权限与历史深度探测 | 终端输出 |
| `tq_download_rb_1min.py` | 1 分钟 K 线下载 + 完整性检查 | CSV |
| `ts_check.py` | Tushare Pro token 权限探测 | 终端输出 |

## 跨品种价差

| 脚本 | 作用 |
|---|---|
| `screen.py` | 17 个配对的同月份价差筛选（ADF / 半衰期 / 机会频率）|
| `perexpiry.py` | **逐合约独立协整检验**（无拼接，最可信的口径）|
| `robustness.py` | 随机游走基准 + 自举 + 分样本 |
| `stability.py` | 合约内方差比 + 240 组参数扫描 |
| `specs.py` | 替代价差形式（比值 / 对数 / 滚动 beta）|
| `significance.py` | 自举置信区间 + Deflated Sharpe + 起点敏感性 |
| `backtest_full.py` | 完整回测：置换检验 / 成本敏感性 / 跨品种迁移 / walk-forward |
| `engine.py` | 回测引擎（逐笔记录、双边成本、权益曲线、MAE）|
| `intraday.py` | 小时线检验 |
| `staged.py` | 分批建仓 / 分批出场 / 入场阈值敏感性 |

## 跨期与因子

| 脚本 | 作用 |
|---|---|
| `calspread.py` | 日历价差数据集（23 品种 / 361 合约对 / 38,028 行）|
| `carry_events.py` | 跨期事件研究（内部控制，不依赖仓储费）|
| `factors.py` | 六因子截面检验（动量 / 反转 / 低波 / carry）|
| `tsmom.py` | 时序动量 |
| `tsmom_diag.py` | 多空拆解 / 分年度 / 成本敏感性 / 参数置换 |
| `portfolio.py` | 双对并行组合（EB−L + EB−PP）：相关性、置换检验、窗口敏感性 |

## 绘图

| 脚本 | 作用 |
|---|---|
| `plot.py` | 价差曲线 + 信号 + 权益曲线（含"去掉趋势"对照）|

## 运行顺序

```bash
python3 fetch.py            # 约 15 秒
python3 exch_fetch.py SHFE CZCE   # 约 60 分钟，可断点续传
python3 perexpiry.py        # 协整
python3 backtest_full.py    # 置换检验，约 10 分钟
python3 significance.py
python3 staged.py           # 分批方案对比
python3 calspread.py
python3 carry_events.py     # 约 10 分钟
python3 factors.py
python3 tsmom_diag.py
python3 portfolio.py       # 双对并行组合
```

## 依赖外部凭据的脚本

`tq_*.py` 读 `~/.tq_auth`（两行：手机号、密码），`ts_check.py` 读 `~/.tushare_token`。
**两者都在 `.gitignore` 里，不会入库。**
