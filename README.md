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
