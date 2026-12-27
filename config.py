"""
国家队 ETF 行为监控与回测系统 - 核心配置
"""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "output"
DATA_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 回测起止日期
BACKTEST_START = "2020-01-02"
BACKTEST_END = "2026-12-25"

# 10 只核心国家队重仓宽基 ETF 池（覆盖 5 家头部基金管理人、6 大核心宽基指数）
CORE_ETFS = [
    {"code": "510300", "sina": "sh510300", "exchange": "SSE", "name": "沪深300ETF华泰柏瑞", "manager": "华泰柏瑞", "index_group": "沪深300"},
    {"code": "510330", "sina": "sh510330", "exchange": "SSE", "name": "沪深300ETF华夏", "manager": "华夏", "index_group": "沪深300"},
    {"code": "510310", "sina": "sh510310", "exchange": "SSE", "name": "沪深300ETF易方达", "manager": "易方达", "index_group": "沪深300"},
    {"code": "159919", "sina": "sz159919", "exchange": "SZSE", "name": "沪深300ETF嘉实", "manager": "嘉实", "index_group": "沪深300"},
    {"code": "510050", "sina": "sh510050", "exchange": "SSE", "name": "上证50ETF华夏", "manager": "华夏", "index_group": "上证50"},
    {"code": "510500", "sina": "sh510500", "exchange": "SSE", "name": "中证500ETF南方", "manager": "南方", "index_group": "中证500"},
    {"code": "512100", "sina": "sh512100", "exchange": "SSE", "name": "中证1000ETF南方", "manager": "南方", "index_group": "中证1000"},
    {"code": "159845", "sina": "sz159845", "exchange": "SZSE", "name": "中证1000ETF华夏", "manager": "华夏", "index_group": "中证1000"},
    {"code": "588000", "sina": "sh588000", "exchange": "SSE", "name": "科创50ETF华夏", "manager": "华夏", "index_group": "科创50"},
    {"code": "159915", "sina": "sz159915", "exchange": "SZSE", "name": "创业板ETF易方达", "manager": "易方达", "index_group": "创业板指"},
]

ETF_MAP = {item["code"]: item for item in CORE_ETFS}
SSE_CODES = [item["code"] for item in CORE_ETFS if item["exchange"] == "SSE"]
SZSE_CODES = [item["code"] for item in CORE_ETFS if item["exchange"] == "SZSE"]

# 市场基准与风格代理指数
MARKET_INDICES = {
    "sh000001": {"name": "上证指数", "source": "sina"},
    "sh000300": {"name": "沪深300", "source": "sina"},
    "sz399006": {"name": "创业板指", "source": "sina"},
    "sh000688": {"name": "科创50", "source": "sina"},
    "sh000985": {"name": "中证全指(万得全A代理)", "source": "tx"},
    "sh000852": {"name": "中证1000(小盘/量化代理)", "source": "sina"},
}

# T+1 盘后份额行为分类定量阈值
EOD_THRESHOLDS = {
    "zscore_window": 60,           # 60日滚动 Z-score 窗口
    "buy_min_flow_yi": 30.0,       # 买入型最低合计净申购额（亿元）
    "buy_min_zscore": 2.0,         # 买入型常规 Z-score 阈值
    "buy_super_flow_yi": 80.0,     # 超大额买入兜底阈值（亿元）
    "buy_super_zscore": 1.5,       # 超大额买入时的最低 Z-score
    "sell_max_flow_yi": -30.0,     # 减持型最大合计净赎回额（亿元）
    "sell_max_zscore": -2.0,       # 减持型常规 Z-score 阈值
    "sell_super_flow_yi": -80.0,   # 超大额减持兜底阈值（亿元）
    "sell_super_zscore": -1.5,     # 超大额减持时的最高 Z-score
    "single_etf_sync_yi": 2.0,     # 单只 ETF 计入“同步显著申赎”的最低绝对金额（亿元）
    "min_sync_managers": 3,        # 跨基金管理人同步数下限（共5家）
    "min_sync_etfs": 4,            # 同步核心 ETF 数量下限（共10只）
    "rotation_min_abs_yi": 15.0,   # 常态化调仓/结构轮动型的最低合计净流绝对值（亿元）
    "rotation_divergence_yi": 8.0, # 池内多空分歧阈值：最大买入>=8亿 且 最大卖出<=-8亿
    "cooldown_days": 5,            # 独立事件去重冷却期（交易日）
}

# T+0 盘中分钟级成交量异动预警阈值
INTRADAY_THRESHOLDS = {
    "minute_spike_ratio": 3.0,     # 单分钟成交额 >= 当日分钟中位数 3 倍视为极值分钟
    "cluster_minutes": 3,          # 连续极值分钟数 >= 3 视为“极值放量簇”
    "vol_ratio_alert": 2.0,        # 当日累计成交额相对近20日日均同进度 >= 2.0 倍
    "min_sync_managers": 3,        # 盘中至少 3 家管理人同步异动
    "min_sync_etfs": 4,            # 盘中至少 4 只核心 ETF 同步异动
    "hs300_defense_pct": -0.3,     # 沪深300盘中跌幅 <= -0.3% 偏防守托底
    "hs300_offense_pct": 0.3,      # 沪深300盘中涨幅 >= +0.3% 偏进攻加仓
}

# 免费推送通道配置（通过环境变量注入）
NOTIFY_CONFIG = {
    "serverchan_key": os.getenv("SERVERCHAN_KEY", "").strip(),
    "wecom_webhook": os.getenv("WECOM_WEBHOOK", "").strip(),
    "feishu_webhook": os.getenv("FEISHU_WEBHOOK", "").strip(),
    "pushplus_token": os.getenv("PUSHPLUS_TOKEN", "").strip(),
}
