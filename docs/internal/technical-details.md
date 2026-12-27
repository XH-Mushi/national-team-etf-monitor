# 国家队 ETF 行为监控与统计回测系统（V1）— 技术说明

基于免费公开数据（上交所/深交所官方每日 ETF 份额 + 新浪/腾讯免费日线与分钟级行情），实现：

1. **国家队四类行为定量分类**（T+0 盘中分钟级放量预警 + T+1 盘后份额确认）；
2. **2020 年至今真实历史数据统计回测**（T+1/3/5/10/20 指数表现与大小盘/成长价值结构指标）；
3. **自动推送与看板接口**（支持 Server酱、企业微信、飞书、PushPlus，并输出标准 JSON 供后续网页看板读取）。

## 目录结构

```
./
├── config.py          # 10只核心宽基ETF池、分类阈值、推送环境变量配置
├── data_fetcher.py    # 免费公开行情与交易所ETF份额抓取（含本地缓存与并发重试）
├── classifier.py      # T+1盘后份额分类 + T+0盘中分钟极值放量簇分类引擎
├── backtest.py        # 2020-2026全量统计回测，导出 backtest_summary.json / backtest_report.md
├── notifier.py        # Server酱 / 企业微信 / 飞书 / PushPlus 推送与历史统计挂载
├── monitor.py         # 实时监控入口（--mode intraday / --mode eod / --dry-run）
├── io_utils.py        # 原子写入工具（临时文件 + os.replace）
├── sina_klc_decode.js # 新浪日线解码脚本（与 akshare 相同，供主线程串行解码）
├── precursor_features.py # 严格无前视的滚动预兆特征工程
├── precursor_scorer.py   # 预兆打分、盘中分层与「明日三类观察热度」
├── tests/             # 单元与回归测试（unittest）
├── requirements.txt   # Python 依赖
├── data/              # 本地 CSV 缓存（指数日线、ETF日线、官方每日ETF份额）
└── output/            # 回测结果与看板标准 JSON（latest_state.json, signals_history.json）
```

## 快速开始

### 1. 安装依赖

```bash
cd <repo-dir>
uv venv .venv && uv pip install --python .venv/bin/python -r requirements.txt
```

### 2. 运行历史回测（生成历史统计基线）

```bash
.venv/bin/python backtest.py
```

输出文件：`output/backtest_summary.json`、`output/backtest_report.md`、`output/backtest_events.csv`。

### 3. 配置免费推送通道（任选其一或多个）

```bash
# 方式 A：Server酱 Turbo（微信直接收消息，免费版每日 5 条）
export SERVERCHAN_KEY="SCTxxxxxxxxxxxxxxxx"

# 方式 B：企业微信群机器人（免费无条数限制，适合盘中高频预警）
export WECOM_WEBHOOK="https://qyapi.weixin.qq.com/cgi-bin/webhook/send?key=xxxx"

# 方式 C：飞书群机器人
export FEISHU_WEBHOOK="https://open.feishu.cn/open-apis/bot/v2/hook/xxxx"

# 方式 D：PushPlus 微信推送
export PUSHPLUS_TOKEN="xxxxxxxxxxxxxxxx"
```

### 4. 本地干跑验证（不发外部请求）

```bash
.venv/bin/python monitor.py --mode eod --dry-run
.venv/bin/python monitor.py --mode intraday --dry-run
```

其他可选参数（不影响上述命令的行为与输出格式）：

- `--refresh`：盘后模式智能刷新行情缓存。缓存已覆盖最新交易日且为收盘后写入时直接跳过下载；否则补齐缺口（中证全指按起始日期增量获取，其余指数与 ETF 日线并行重取原始全量，结果与原口径逐位一致）。
- `--full-refresh`：忽略缓存，用原始数据源整体重建指数与 ETF 日线缓存。
- `--timing` / `--verbose`：在 stderr 输出各阶段耗时汇总 / 调试日志。

### 5. 定时任务部署（Linux Crontab，北京时间 UTC+8）

```cron
# 盘中每 5 分钟扫描分钟级放量簇（交易日 9:35-11:30, 13:05-14:55）
35-59/5 9 * * 1-5 cd <repo-dir> && .venv/bin/python monitor.py --mode intraday >> output/cron.log 2>&1
*/5 10-11 * * 1-5 cd <repo-dir> && .venv/bin/python monitor.py --mode intraday >> output/cron.log 2>&1
*/5 13-14 * * 1-5 cd <repo-dir> && .venv/bin/python monitor.py --mode intraday >> output/cron.log 2>&1

# 盘后与次晨确认交易所官方 ETF 份额（上交所/深交所通常在盘后 19:00 后或次晨 09:00 前更新）
15 19 * * 1-5 cd <repo-dir> && .venv/bin/python monitor.py --mode eod --refresh >> output/cron.log 2>&1
15 9 * * 1-5 cd <repo-dir> && .venv/bin/python monitor.py --mode eod --refresh >> output/cron.log 2>&1
```

### 6. 运行测试

```bash
.venv/bin/python -m unittest discover -s tests -v
```

## 扩展网页看板接口说明

每次运行 `monitor.py` 都会自动更新：

- `output/latest_state.json`：包含 `eod` 与 `intraday` 最新判定、涉及 ETF 明细与同步管理人列表；
- `output/signals_history.json`：最近 500 条历史预警流水；
- `output/backtest_summary.json`：2020–2026 四类行为完整统计基线。

前端（如静态 HTML + ECharts 或 Next.js）直接读取这三个 JSON 文件即可零后端渲染实时监控看板。

## 滚动预兆分（零前视）接入

- `precursor_features.py` / `precursor_scorer.py`：基于本地 `data/` 盘后缓存，按研究口径滚动计算防守托底 / 进攻性买入 / 高位减持三类预兆分（严格只用截至目标日之前的信息）。
- **盘中**（`monitor.py --mode intraday`）：在原有放量预警上附加置信度分层字段——`base_alert_level`（规则原始等级）、`precursor_alert_level`（预兆分层后的展示等级）、以及高位减持风险标记 `sell_risk_flag`；推送正文会写明「预兆分置信度分层」说明。原有 `alert_level` 键保持不变。
- **盘后**（`--mode eod`）：信号附加 `next_day_precursor`，推送末行输出「明日三类观察热度」（截至当日收盘，给下一交易日的三类热度分位）。
- 研究报告见 `output/precursor_features/feature_report.md` 与 `alert_uplift_report.md`。缺本地缓存时预兆分会优雅降级为不可用，不影响原监控流程。

## 性能优化与架构说明

- **网络**：进程内共享 `requests.Session`（连接池、自动重试退避、连接/读取超时）。盘中模式的 10 只 ETF 分时由线程池并行拉取（最多 6 并发），腾讯分时失败时自动回退新浪 1 分钟 K 线；实时快照仍为一次批量请求，腾讯失败时回退新浪批量行情。
- **缓存刷新**：`--refresh` 先用一次批量快照判断最新交易日；若指数与 ETF 日线缓存已覆盖该交易日、且缓存文件写入时间晚于该日收盘，则不再下载历史行情。需要补数据时，新浪日线的 HTTP 报文并行下载，解码在主线程串行完成（akshare 使用的 V8 解码器非线程安全，多线程并发会崩溃），解码脚本与 akshare 相同。中证全指（腾讯源，原先逐年翻页约 19 秒）改为从缓存末日附近开始增量获取并去重合并。
- **计算**：盘后分类的逐日 `groupby.apply` 与逐行 `apply` 改为分组聚合与 NumPy 向量化判断；回测的前瞻收益与前后窗口统计改为预计算矩阵加整数位置索引，窗口均值用前缀和计算。
- **可靠性**：状态 JSON、回测结果与数据缓存均先写临时文件再原子替换，运行中断不会留下半截文件。

### 第三轮优化

计时口径为从启动到进程完全退出的墙钟时间，每条命令用 `timeout 30` 包裹，每项运行 3 次取中位数，单位秒。第三轮前后在同一时段先后测量：

| 命令 | 第三轮优化前 | 第三轮优化后 |
| :--- | :---: | :---: |
| `monitor.py --mode intraday --dry-run` | 1.819 | 1.876 |
| `monitor.py --mode eod --dry-run`（读缓存） | 0.452 | 0.453 |
| `monitor.py --mode eod --refresh --dry-run`（缓存已是最新） | 0.470 | 0.463 |
| `backtest.py` | 0.486 | 0.494 |
| `monitor.py --mode eod --refresh --dry-run`（副本缓存截断到 2026-12-22，需补齐缺失交易日） | 3.785 | 3.202 |

第三轮只让需要补齐缺失交易日的刷新变快（约 1.18 倍）。其余四项前后差异在测量波动范围内，没有变化：

- 盘后读缓存、缓存已最新的盘后刷新和回测的耗时，大部分花在导入 pandas（约 0.27 秒）；解释器本身启动约 0.01 秒，导入之后的实际工作约 0.10–0.12 秒。缓存路径不会导入 akshare 或 JS 解码器。
- 盘中预警的耗时主要是网络等待：实时快照与 10 只 ETF 分时并行获取，约 1.3 秒。

补齐缺失交易日时的改动：

- 中证全指的腾讯日 K 增量请求改为直接请求并按 akshare 相同口径解析，不再为此导入 akshare（导入约 0.45 秒）。直连解析失败时仍回退到 akshare，未全量重建的逻辑不变。已在多个起始日期上核对，直连结果与 akshare 逐位一致。
- 腾讯增量请求放到后台线程，与新浪指数报文下载同时进行；处理顺序和输出顺序不变。
- 后台预取的 ETF 日线报文如果已经全部返回，就在等待腾讯指数请求期间提前解码。解码仍在主线程串行进行，顺序不变，日志仍在原来的位置输出。

补齐后重建的 8 个缓存文件与完整缓存逐字节一致。回测输出 `backtest_summary.json`、`backtest_events.csv`、`backtest_report.md` 与第三轮优化前逐字节一致。

### 优化前后耗时对比

下表为第二轮优化前后的对比。计时口径为从启动到进程完全退出的墙钟时间（包含解释器启动与退出清理），同一台机器、同一份本地缓存，每项运行 3 次取中位数，单位秒。每条命令都用 `timeout 30` 包裹，超时记为进程未退出。

| 命令 | 第二轮优化前 | 第二轮优化后 | 加速比 |
| :--- | :---: | :---: | :---: |
| `monitor.py --mode intraday --dry-run` | 2.668 | 2.003 | 1.33× |
| `monitor.py --mode eod --dry-run`（读缓存） | 0.589 | 0.476 | 1.24× |
| `monitor.py --mode eod --refresh --dry-run`（缓存已是最新） | 1.743 | 0.484 | 3.60× |
| `backtest.py` | 0.653 | 0.511 | 1.28× |
| `monitor.py --mode eod --refresh --dry-run`（副本缓存截断到 2026-12-22，需补齐缺失交易日） | 进程未退出（30 秒超时） | 3.668 | — |

补齐缺失交易日时，优化前的进程在约 4–5 秒内完成计算并打印结果，但之后一直不退出；原因是新浪日线解码所用的 py_mini_racer（V8）解码器对象一直缓存到解释器关闭阶段才被回收，其析构会等待内部事件循环线程，此时可能永久阻塞。现在进程结束前会主动关闭该解码器，并释放可能未被取用的后台预取线程池，因此补齐缺失交易日和 `--full-refresh` 都能在工作完成后立即退出。补齐后重建的 8 个缓存文件与完整缓存逐字节一致。

第二轮的其他改动：

- `--refresh` 在本地缓存末日已覆盖“按日历推算最近可能已收盘的交易日”（忽略法定节假日，只会偏晚）且缓存为收盘后写入时，直接跳过网络快照；
- 缓存可能落后时，在刷新指数日线的同时后台预取 10 只 ETF 的新浪日线原始报文；
- 盘中模式把实时快照与 10 只 ETF 分时放到同一线程池并行获取；
- `requests` 改为仅在真正发起网络请求或推送时导入；
- 按日分组求和改为只重排一次数组，逐组 `np.sum` 的结果不变。

回测输出 `backtest_summary.json`、`backtest_events.csv`、`backtest_report.md` 与第二轮优化前代码在同一份数据上的运行结果逐字节一致。

第一轮优化（相对最初版本）的记录：盘中预警 11.230 → 2.536 秒，盘后读缓存 2.403 → 0.551 秒，缓存已最新的盘后刷新 28.183 → 1.503 秒，全量回测 3.993 → 0.628 秒。第一轮数字与上表的计时批次不同，机器负载不同，不宜直接跨表比较。
