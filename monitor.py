"""
国家队 ETF 行为实时监控主入口
支持模式：
  - --mode intraday : 盘中分钟级成交量异动扫描（T+0 预警）
  - --mode eod      : 盘后/次晨交易所 ETF 份额确认（T+1 实证）
  - --dry-run       : 干跑验证模式（打印推送内容，不发外部请求）
  - --force-notify  : 即使为常规平静日也强制生成/预览推送
并将最新状态写入 output/latest_state.json 与 output/signals_history.json，供后续网页看板直接读取。
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
from typing import Dict

import pandas as pd

from classifier import (
    BEHAVIOR_DEFENSE,
    BEHAVIOR_OFFENSE,
    BEHAVIOR_REDUCE,
    build_daily_panel,
    classify_intraday,
)
from config import CORE_ETFS, DATA_DIR, OUTPUT_DIR
from data_fetcher import (
    fetch_etf_price_history,
    fetch_etf_shares_history,
    fetch_index_history,
    fetch_intraday_minute_qq,
    fetch_spot_quotes_qq,
)
from notifier import send_notifications

ALERT_BEHAVIORS = {BEHAVIOR_DEFENSE, BEHAVIOR_OFFENSE, BEHAVIOR_REDUCE}


def save_dashboard_state(signal: dict) -> None:
    """持久化最新状态与信号历史，为后续 Web 看板预留标准 JSON 接口。"""
    latest_path = OUTPUT_DIR / "latest_state.json"
    history_path = OUTPUT_DIR / "signals_history.json"

    state = {}
    if latest_path.exists():
        try:
            state = json.loads(latest_path.read_text(encoding="utf-8"))
        except Exception:
            state = {}

    mode = signal.get("mode", "unknown")
    signal_with_ts = dict(signal)
    signal_with_ts["updated_at"] = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    state[mode] = signal_with_ts
    state["last_updated"] = signal_with_ts["updated_at"]
    latest_path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")

    history = []
    if history_path.exists():
        try:
            history = json.loads(history_path.read_text(encoding="utf-8"))
        except Exception:
            history = []
    history.append({
        "updated_at": signal_with_ts["updated_at"],
        "mode": mode,
        "trade_date": signal.get("trade_date", ""),
        "behavior": signal.get("behavior", ""),
        "triggered": bool(signal.get("triggered", False)),
        "summary": signal.get("summary", ""),
    })
    history = history[-500:]
    history_path.write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")


def run_eod(dry_run: bool = False, force_notify: bool = False, refresh: bool = False) -> dict:
    """执行盘后/次晨 T+1 ETF 份额确认分析。"""
    indices = fetch_index_history(force_refresh=refresh)
    prices = fetch_etf_price_history(force_refresh=refresh)
    hs300 = indices["sh000300"]
    trading_dates = hs300[hs300["date"] >= "2020-01-02"]["date"].tolist()
    shares = fetch_etf_shares_history(trading_dates, force_refresh=False)

    daily, etf_detail, _ = build_daily_panel(shares, prices, hs300)
    latest = daily.iloc[-1]
    latest_date = str(latest["date"])

    day_etfs = etf_detail[etf_detail["date"] == latest_date].copy()
    day_etfs["abs_flow"] = day_etfs["flow_yi"].abs()
    details = []
    for _, r in day_etfs.sort_values("abs_flow", ascending=False).iterrows():
        details.append({
            "code": str(r["code"]),
            "name": str(r["name"]),
            "manager": str(r["manager"]),
            "flow_yi": round(float(r["flow_yi"]), 2),
            "amount_yi": round(float(r["amount"]) / 1e8, 2),
        })

    behavior = str(latest["behavior"])
    triggered = behavior in ALERT_BEHAVIORS
    hs300_ret = float(latest["hs300_ret1"]) if pd.notna(latest["hs300_ret1"]) else 0.0
    summary = (
        f"{latest_date} 盘后确认：【{behavior}】，核心10只宽基ETF合计净申赎 "
        f"{float(latest['total_flow_yi']):+.2f} 亿元（Z={float(latest['flow_zscore']):+.2f}），"
        f"沪深300 {hs300_ret:+.2f}%"
    )

    signal = {
        "mode": "eod",
        "trade_date": latest_date,
        "behavior": behavior,
        "triggered": triggered,
        "summary": summary,
        "total_flow_yi": round(float(latest["total_flow_yi"]), 2),
        "flow_zscore": round(float(latest["flow_zscore"]), 2),
        "hs300_pct_chg": round(hs300_ret, 2),
        "buy_mgr_cnt": int(latest["buy_mgr_cnt"]),
        "buy_etf_cnt": int(latest["buy_etf_cnt"]),
        "sell_mgr_cnt": int(latest["sell_mgr_cnt"]),
        "sell_etf_cnt": int(latest["sell_etf_cnt"]),
        "etf_details": details,
    }

    save_dashboard_state(signal)
    if triggered or force_notify or dry_run:
        send_notifications(signal, dry_run=dry_run)
    else:
        print(f"[eod] {summary}（未触发高优先级告警）")
    return signal


def run_intraday(dry_run: bool = False, force_notify: bool = False) -> dict:
    """执行盘中 T+0 分钟级成交量异动扫描（非交易时间自动兼容最近交易日分时）。"""
    prices_file = DATA_DIR / "etf_prices_daily.csv"
    hist_avg_map: Dict[str, float] = {}
    if prices_file.exists():
        p = pd.read_csv(prices_file, dtype={"code": str})
        for code, g in p.sort_values("date").groupby("code"):
            hist_avg_map[str(code).zfill(6)] = float(g["amount"].tail(20).mean())

    sina_syms = [item["sina"] for item in CORE_ETFS] + ["sh000300"]
    spot_map = fetch_spot_quotes_qq(sina_syms)

    minute_map: Dict[str, pd.DataFrame] = {}
    for item in CORE_ETFS:
        try:
            minute_map[item["code"]] = fetch_intraday_minute_qq(item["sina"])
        except Exception as e:
            print(f"[intraday_warn] {item['code']} 分时拉取失败: {e}")

    signal = classify_intraday(minute_map, spot_map, hist_avg_map)
    save_dashboard_state(signal)

    if signal["triggered"] or force_notify or dry_run:
        send_notifications(signal, dry_run=dry_run)
    else:
        print(f"[intraday] {signal['summary']}")
    return signal


def main() -> None:
    parser = argparse.ArgumentParser(description="国家队 ETF 行为实时监控与自动推送")
    parser.add_argument("--mode", choices=["eod", "intraday"], required=True, help="eod=盘后份额确认, intraday=盘中分钟级预警")
    parser.add_argument("--dry-run", action="store_true", help="仅本地预览推送内容，不发外部请求")
    parser.add_argument("--force-notify", action="store_true", help="无论是否触发告警均强制推送")
    parser.add_argument("--refresh", action="store_true", help="盘后模式下强制刷新指数与ETF行情缓存")
    args = parser.parse_args()

    if args.mode == "eod":
        run_eod(dry_run=args.dry_run, force_notify=args.force_notify, refresh=args.refresh)
    else:
        run_intraday(dry_run=args.dry_run, force_notify=args.force_notify)


if __name__ == "__main__":
    main()