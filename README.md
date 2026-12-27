# 国家队 ETF 行为监控与统计回测系统（V1）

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

### 6. 运行测试
```bash
.venv/bin/python -m unittest discover -s tests -v
```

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

## 扩展网页看板接口说明
每次运行 `monitor.py` 都会自动更新：
- `output/latest_state.json`：包含 `eod` 与 `intraday` 最新判定、涉及 ETF 明细与同步管理人列表；
- `output/signals_history.json`：最近 500 条历史预警流水；
- `output/backtest_summary.json`：2020–2026 四类行为完整统计基线。
前端（如静态 HTML + ECharts 或 Next.js）直接读取这三个 JSON 文件即可零后端渲染实时监控看板。

## 性能优化与架构说明
- **网络**：进程内共享 `requests.Session`（连接池、自动重试退避、连接/读取超时）。盘中模式的 10 只 ETF 分时由线程池并行拉取（最多 6 并发），腾讯分时失败时自动回退新浪 1 分钟 K 线；实时快照仍为一次批量请求，腾讯失败时回退新浪批量行情。
- **缓存刷新**：`--refresh` 先用一次批量快照判断最新交易日；若指数与 ETF 日线缓存已覆盖该交易日、且缓存文件写入时间晚于该日收盘，则不再下载历史行情。需要补数据时，新浪日线的 HTTP 报文并行下载，解码在主线程串行完成（akshare 使用的 V8 解码器非线程安全，多线程并发会崩溃），解码脚本与 akshare 相同。中证全指（腾讯源，原先逐年翻页约 19 秒）改为从缓存末日附近开始增量获取并去重合并。
- **计算**：盘后分类的逐日 `groupby.apply` 与逐行 `apply` 改为分组聚合与 NumPy 向量化判断；回测的前瞻收益与前后窗口统计改为预计算矩阵加整数位置索引，窗口均值用前缀和计算。
- **可靠性**：状态 JSON、回测结果与数据缓存均先写临时文件再原子替换，运行中断不会留下半截文件。

### 优化前后耗时对比
同一台机器、同一份本地缓存，每项运行 3 次取中位数（盘后刷新优化前为 2 次），单位秒：

| 命令 | 优化前 | 优化后 | 加速比 |
| :--- | :---: | :---: | :---: |
| `monitor.py --mode intraday --dry-run` | 11.230 | 2.536 | 4.43× |
| `monitor.py --mode eod --dry-run`（读缓存） | 2.403 | 0.551 | 4.36× |
| `monitor.py --mode eod --refresh --dry-run`（缓存已是最新） | 28.183 | 1.503 | 18.75× |
| `backtest.py` | 3.993 | 0.628 | 6.36× |

另测：把缓存人为截断到 3 个交易日之前再执行 `--refresh`，优化后约 4.9 秒完成补齐，且重建出的 8 个缓存文件与刷新前逐字节一致。

回测输出 `backtest_summary.json`、`backtest_events.csv`、`backtest_report.md` 与优化前代码在同一份当前数据上的运行结果逐字节一致。
