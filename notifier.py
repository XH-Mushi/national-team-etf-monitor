"""
国家队 ETF 行为监控系统 - 免费自动推送模块
支持：
  1. Server酱 Turbo（环境变量 SERVERCHAN_KEY）
  2. 企业微信群机器人（环境变量 WECOM_WEBHOOK）
  3. 飞书群机器人（环境变量 FEISHU_WEBHOOK）
  4. PushPlus 微信推送（环境变量 PUSHPLUS_TOKEN）
推送内容自动读取 output/backtest_summary.json，附带历史同类事件的后续统计。
"""
from __future__ import annotations

import json
from typing import Optional

# requests 仅在真正向外部推送通道发送时导入；dry-run 不承担该导入开销
requests = None  # type: ignore[assignment]


def _load_requests():
    global requests
    if requests is None:
        import requests as _rq
        requests = _rq
    return requests

from config import NOTIFY_CONFIG, OUTPUT_DIR


def load_backtest_stats(behavior: str) -> Optional[dict]:
    path = OUTPUT_DIR / "backtest_summary.json"
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data.get("behaviors", {}).get(behavior)
    except Exception:
        return None


def format_signal_markdown(signal: dict) -> tuple[str, str]:
    """将盘中/盘后判定结果格式化为 (title, markdown_body)。"""
    mode_label = "盘后份额确认(T+1)" if signal.get("mode") == "eod" else "盘中放量预警(T+0)"
    behavior = signal.get("behavior", "未知")
    trade_date = signal.get("trade_date", "")
    title = f"[国家队监控·{mode_label}] {trade_date} {behavior}"

    lines = [
        f"### {title}",
        f"- **判定结论**：{signal.get('summary', behavior)}",
        f"- **沪深300当日涨跌幅**：{signal.get('hs300_pct_chg', 0.0):+.2f}%",
    ]

    if signal.get("mode") == "eod":
        lines.append(
            f"- **核心池合计估算净申赎**：**{signal.get('total_flow_yi', 0.0):+.2f} 亿元**"
            f"（60日 Z-score: {signal.get('flow_zscore', 0.0):+.2f}）"
        )
        lines.append(
            f"- **跨管理人同步性**：买入 {signal.get('buy_mgr_cnt', 0)}家/{signal.get('buy_etf_cnt', 0)}只 | "
            f"卖出 {signal.get('sell_mgr_cnt', 0)}家/{signal.get('sell_etf_cnt', 0)}只"
        )
        lines.append("")
        lines.append("#### 涉及核心 ETF 明细（按净申赎绝对值 Top 6）")
        for item in signal.get("etf_details", [])[:6]:
            lines.append(
                f"- [{item['code']}] {item['name']}（{item['manager']}）："
                f"**{item['flow_yi']:+.2f} 亿**（成交额 {item['amount_yi']:.2f} 亿）"
            )
    else:
        lines.append(
            f"- **最新分钟**：{signal.get('latest_minute', '')} | "
            f"**核心池累计成交额**：{signal.get('total_intraday_amount_yi', 0.0):.2f} 亿元"
        )
        mgrs = ", ".join(signal.get("sync_managers", [])) or "无"
        lines.append(
            f"- **同步异动**：{len(signal.get('sync_managers', []))}家管理人（{mgrs}） / "
            f"{signal.get('sync_etf_count', 0)}只核心ETF"
        )
        lines.append("")
        lines.append("#### 核心 ETF 盘中放量明细（Top 6）")
        for item in signal.get("etf_details", [])[:6]:
            flag = " [触发]" if item.get("triggered") else ""
            lines.append(
                f"- [{item['code']}] {item['name']}：量比 **{item['vol_ratio_20d']:.2f}x** | "
                f"最长极值簇 {item['max_spike_cluster_mins']}分钟 | 成交 {item['cum_amount_yi']:.2f}亿 | "
                f"涨跌 {item['pct_chg']:+.2f}%{flag}"
            )

    if signal.get("mode") != "eod" and isinstance(signal.get("precursor"), dict):
        pre = signal["precursor"]
        lines.append("")
        lines.append("#### 预兆分置信度分层（只用前一交易日及更早的盘后数据）")
        lines.append(f"- {pre.get('summary_line', pre.get('note', ''))}")
        if pre.get("sell_risk_flag") and pre.get("sell_risk_line"):
            lines.append(f"- **{pre['sell_risk_line']}**")

    hist = load_backtest_stats(behavior)
    if hist:
        indep = hist.get("independent_stats", {})
        horizons = indep.get("horizons", {})
        struct = indep.get("structure", {})
        lines.append("")
        lines.append(f"#### 历史同类事件后续表现（2020–2026 独立事件 n={hist.get('independent_events', 0)}）")
        for sym, label in [("sh000001", "上证"), ("sz399006", "创业板"), ("sh000688", "科创50"), ("sh000985", "中证全指")]:
            t1 = horizons.get("T+1", {}).get(sym, {})
            t5 = horizons.get("T+5", {}).get(sym, {})
            t20 = horizons.get("T+20", {}).get(sym, {})
            if t1.get("mean_pct") is not None:
                lines.append(
                    f"- **{label}**：T+1 {t1['mean_pct']:+.2f}%（胜率{t1['win_rate_pct']:.0f}%）| "
                    f"T+5 {t5['mean_pct']:+.2f}%（胜率{t5['win_rate_pct']:.0f}%）| "
                    f"T+20 {t20['mean_pct']:+.2f}%（胜率{t20['win_rate_pct']:.0f}%）"
                )
        s5 = struct.get("csi1000_minus_hs300_5d_pct", {}).get("mean_pct")
        s20 = struct.get("csi1000_minus_hs300_20d_pct", {}).get("mean_pct")
        if s5 is not None and s20 is not None:
            lines.append(f"- **大小盘风格（中证1000−沪深300）**：T+5 均值 {s5:+.2f}% | T+20 均值 {s20:+.2f}%")

    if signal.get("mode") == "eod" and isinstance(signal.get("next_day_precursor"), dict):
        nd = signal["next_day_precursor"]
        lines.append("")
        lines.append(nd.get("outlook_line") or "明日三类观察热度：暂不可用")

    return title, "\n".join(lines)


def send_notifications(signal: dict, dry_run: bool = False) -> dict:
    """按已配置的环境变量渠道发送推送；dry_run=True 时仅打印不发出网络请求。"""
    title, body = format_signal_markdown(signal)
    results = {"title": title, "body": body, "sent": []}

    if dry_run:
        print("========== [DRY-RUN 推送预览] ==========")
        print(body)
        print("========================================")
        results["sent"].append({"channel": "dry_run", "ok": True})
        return results

    _load_requests()

    sc_key = NOTIFY_CONFIG.get("serverchan_key")
    if sc_key:
        try:
            url = f"https://sctapi.ftqq.com/{sc_key}.send"
            r = requests.post(url, data={"title": title, "desp": body}, timeout=10)
            results["sent"].append({"channel": "serverchan", "ok": r.status_code == 200, "status": r.status_code})
        except Exception as e:
            results["sent"].append({"channel": "serverchan", "ok": False, "error": str(e)})

    wecom = NOTIFY_CONFIG.get("wecom_webhook")
    if wecom:
        try:
            r = requests.post(wecom, json={"msgtype": "markdown", "markdown": {"content": body}}, timeout=10)
            results["sent"].append({"channel": "wecom", "ok": r.status_code == 200, "status": r.status_code})
        except Exception as e:
            results["sent"].append({"channel": "wecom", "ok": False, "error": str(e)})

    feishu = NOTIFY_CONFIG.get("feishu_webhook")
    if feishu:
        try:
            r = requests.post(feishu, json={"msg_type": "text", "content": {"text": body}}, timeout=10)
            results["sent"].append({"channel": "feishu", "ok": r.status_code == 200, "status": r.status_code})
        except Exception as e:
            results["sent"].append({"channel": "feishu", "ok": False, "error": str(e)})

    pp_token = NOTIFY_CONFIG.get("pushplus_token")
    if pp_token:
        try:
            r = requests.post(
                "https://www.pushplus.plus/send",
                json={"token": pp_token, "title": title, "content": body, "template": "markdown"},
                timeout=10,
            )
            results["sent"].append({"channel": "pushplus", "ok": r.status_code == 200, "status": r.status_code})
        except Exception as e:
            results["sent"].append({"channel": "pushplus", "ok": False, "error": str(e)})

    if not results["sent"]:
        print("[notifier] 未配置任何推送环境变量（SERVERCHAN_KEY / WECOM_WEBHOOK / FEISHU_WEBHOOK / PUSHPLUS_TOKEN），仅本地输出：")
        print(body)

    return results