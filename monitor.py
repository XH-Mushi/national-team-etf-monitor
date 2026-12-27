"""
国家队 ETF 行为实时监控主入口
支持模式：
  - --mode intraday : 盘中分钟级成交量异动扫描（T+0 预警）
  - --mode eod      : 盘后/次晨交易所 ETF 份额确认（T+1 实证）
  - --dry-run       : 干跑验证模式（打印推送内容，不发外部请求）
  - --refresh       : 盘后模式智能刷新缓存（已是最新则短路，否则增量补齐）
  - --full-refresh  : 盘后模式忽略缓存，用原始数据源整体重建指数与 ETF 行情缓存
  - --timing        : 结束时输出各阶段耗时汇总
  - --verbose       : 输出调试日志（含阶段耗时）
  - --force-notify  : 即使为常规平静日也强制生成/预览推送
并将最新状态写入 output/latest_state.json 与 output/signals_history.json，供后续网页看板直接读取。
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import datetime as dt
import json
import logging
import sys
import time
from contextlib import contextmanager
from typing import Dict, Iterator, List, Tuple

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
    fetch_intraday_minutes,
    fetch_spot_quotes_qq,
    start_etf_price_prefetch,
    shutdown_etf_price_prefetch,
    close_sina_decoder,
)
from io_utils import atomic_write_json
from precursor_scorer import compute_next_day_precursor, normalize_date, stratify_intraday_signal

logger = logging.getLogger("ntm.monitor")
_STAGE_TIMES: List[Tuple[str, float]] = []


@contextmanager
def stage(name: str) -> Iterator[None]:
    """记录一个阶段的耗时，供 --timing / --verbose 汇总输出。"""
    t0 = time.perf_counter()
    try:
        yield
    finally:
        elapsed = time.perf_counter() - t0
        _STAGE_TIMES.append((name, elapsed))
        logger.debug("[timing] %s: %.3fs", name, elapsed)


def print_timing_summary(total: float) -> None:
    lines = ["---------- [阶段耗时汇总] ----------"]
    for name, sec in _STAGE_TIMES:
        lines.append(f"  {name:<28s} {sec:8.3f}s")
    lines.append(f"  {'总计':<28s} {total:8.3f}s")
    lines.append("------------------------------------")
    print("\n".join(lines), file=sys.stderr)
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
    atomic_write_json(latest_path, state)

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
    atomic_write_json(history_path, history)


def attach_next_day_precursor(signal: dict) -> dict:
    """盘后信号附加 next_day_precursor（用截至 trade_date 收盘的盘后数据给下一交易日打分）。失败不影响原流程。"""
    try:
        trade_date = normalize_date(signal.get("trade_date"))
        nd = compute_next_day_precursor(DATA_DIR)
        if nd.get("available") and trade_date and nd.get("as_of_eod_date", "") > trade_date:
            # 数据目录里出现了晚于本次盘后交易日的数据时，严格截到 trade_date
            nd = compute_next_day_precursor(DATA_DIR, as_of_before_date=_next_calendar_day(trade_date))
    except Exception as e:  # 预兆分只是附加信息，任何异常都不能影响原有盘后流程
        nd = {"available": False, "reason": f"{type(e).__name__}: {e}", "as_of_eod_date": "",
              "scores": {}, "outlook_line": f"明日三类观察热度：暂不可用（{type(e).__name__}: {e}）"}
    signal["next_day_precursor"] = nd
    return signal


def _next_calendar_day(d: str) -> str:
    return (pd.Timestamp(d) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")


def attach_intraday_precursor(signal: dict) -> dict:
    """盘中信号附加预兆分层。严格只用盘中交易日之前（date < trade_date）的盘后数据。"""
    try:
        trade_date = normalize_date(signal.get("trade_date"))
        if not trade_date:
            # 没有分时交易日时，用当天日期兜底，仍然排除当日盘后数据
            trade_date = dt.date.today().strftime("%Y-%m-%d")
        pre = compute_next_day_precursor(DATA_DIR, as_of_before_date=trade_date)
        return stratify_intraday_signal(signal, pre)
    except Exception as e:
        pre = {"available": False, "reason": f"{type(e).__name__}: {e}", "as_of_eod_date": "", "scores": {}}
        try:
            return stratify_intraday_signal(signal, pre)
        except Exception:
            return signal


def run_eod(
    dry_run: bool = False,
    force_notify: bool = False,
    refresh: bool = False,
    full_refresh: bool = False,
) -> dict:
    """执行盘后/次晨 T+1 ETF 份额确认分析。"""
    if (refresh or full_refresh) and not full_refresh:
        # 指数刷新期间后台预取 ETF 日线报文，缩短有缺口时的刷新耗时
        start_etf_price_prefetch()
    with stage("加载/刷新指数日线"):
        indices = fetch_index_history(force_refresh=refresh or full_refresh, full_refresh=full_refresh)
    with stage("加载/刷新ETF日线"):
        prices = fetch_etf_price_history(force_refresh=refresh or full_refresh, full_refresh=full_refresh)
    hs300 = indices["sh000300"]
    trading_dates = hs300[hs300["date"] >= "2020-01-02"]["date"].tolist()
    with stage("加载/增量更新ETF份额"):
        shares = fetch_etf_shares_history(trading_dates, force_refresh=False)

    with stage("构建面板与行为分类"):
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

    with stage("计算明日预兆分"):
        attach_next_day_precursor(signal)

    with stage("写入看板状态与推送"):
        save_dashboard_state(signal)
        if triggered or force_notify or dry_run:
            send_notifications(signal, dry_run=dry_run)
        else:
            print(f"[eod] {summary}（未触发高优先级告警）")
            print(signal.get("next_day_precursor", {}).get("outlook_line", ""))
    return signal


def run_intraday(dry_run: bool = False, force_notify: bool = False) -> dict:
    """执行盘中 T+0 分钟级成交量异动扫描（非交易时间自动兼容最近交易日分时）。"""
    prices_file = DATA_DIR / "etf_prices_daily.csv"
    hist_avg_map: Dict[str, float] = {}
    with stage("读取近20日均成交额"):
        if prices_file.exists():
            p = pd.read_csv(prices_file, dtype={"code": str}, usecols=["date", "code", "amount"])
            p["code"] = p["code"].astype(str).str.zfill(6)
            tail = p.sort_values("date").groupby("code", sort=False).tail(20)
            hist_avg_map = {str(k): float(v) for k, v in tail.groupby("code")["amount"].mean().items()}

    sina_syms = [item["sina"] for item in CORE_ETFS] + ["sh000300"]
    # 快照与分时互不依赖，放在同一线程池里同时进行（两者都是网络等待）
    with stage("并行获取实时快照与10只ETF分时"):
        with ThreadPoolExecutor(max_workers=2) as ex:
            fut_spot = ex.submit(fetch_spot_quotes_qq, sina_syms)
            fut_min = ex.submit(fetch_intraday_minutes, [item["sina"] for item in CORE_ETFS])
            spot_map = fut_spot.result()
            by_sym = fut_min.result()
    minute_map: Dict[str, pd.DataFrame] = {
        item["code"]: by_sym[item["sina"]] for item in CORE_ETFS if item["sina"] in by_sym
    }

    with stage("盘中分类与写入状态"):
        signal = classify_intraday(minute_map, spot_map, hist_avg_map)
    with stage("计算盘中预兆分层"):
        signal = attach_intraday_precursor(signal)
    with stage("写入盘中看板状态"):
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
    parser.add_argument("--refresh", action="store_true", help="盘后模式下智能刷新指数与ETF行情缓存（已是最新则跳过下载，否则增量补齐）")
    parser.add_argument("--full-refresh", action="store_true", help="盘后模式下忽略缓存，用原始数据源整体重建指数与ETF行情缓存")
    parser.add_argument("--timing", action="store_true", help="结束时在 stderr 输出各阶段耗时汇总")
    parser.add_argument("--verbose", action="store_true", help="输出调试日志")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        stream=sys.stderr,
    )
    t0 = time.perf_counter()
    if args.mode == "eod":
        run_eod(
            dry_run=args.dry_run,
            force_notify=args.force_notify,
            refresh=args.refresh,
            full_refresh=args.full_refresh,
        )
    else:
        run_intraday(dry_run=args.dry_run, force_notify=args.force_notify)
    if args.timing or args.verbose:
        print_timing_summary(time.perf_counter() - t0)


def _release_background_resources() -> None:
    """退出前释放后台预取线程池与 V8 解码器，保证进程在工作完成后立即退出。"""
    shutdown_etf_price_prefetch()
    close_sina_decoder()


if __name__ == "__main__":
    try:
        main()
    finally:
        _release_background_resources()
