"""
国家队 ETF 行为 2020-2026 真实历史统计回测脚本
运行后会生成:
  - output/backtest_summary.json（供实时推送 notifier.py 自动读取历史统计）
  - output/backtest_events.csv（全部触发日与独立事件清单）
  - output/backtest_report.md（完整中文统计报表）
"""
from __future__ import annotations

import json
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from classifier import (
    BEHAVIOR_DEFENSE,
    BEHAVIOR_NORMAL,
    BEHAVIOR_OFFENSE,
    BEHAVIOR_REDUCE,
    BEHAVIOR_ROTATION,
    build_daily_panel,
)
from io_utils import atomic_write_csv, atomic_write_json, atomic_write_text
from config import BACKTEST_END, BACKTEST_START, CORE_ETFS, EOD_THRESHOLDS, OUTPUT_DIR
from data_fetcher import fetch_etf_price_history, fetch_etf_shares_history, fetch_index_history

HORIZONS = [1, 3, 5, 10, 20]
TARGET_BEHAVIORS = [BEHAVIOR_DEFENSE, BEHAVIOR_OFFENSE, BEHAVIOR_REDUCE, BEHAVIOR_ROTATION]


def dedupe_events(dates: List[str], trading_calendar: List[str], cooldown: int = 5) -> List[str]:
    """按交易日冷却期对连续触发日去重，提取独立事件起点。"""
    pos_map = {d: i for i, d in enumerate(trading_calendar)}
    selected = []
    last_pos = -9999
    for d in sorted(dates):
        p = pos_map.get(d)
        if p is None:
            continue
        if p - last_pos > cooldown:
            selected.append(d)
            last_pos = p
    return selected


INDEX_COLS = {
    "sh000001": "上证指数",
    "sz399006": "创业板指",
    "sh000688": "科创50",
    "sh000985": "中证全指(万得全A代理)",
}


def _window_mean(csum: np.ndarray, counts: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """由前缀和计算区间 [lo, hi) 的均值（与 pandas Series.mean 一致：跳过 NaN）。"""
    total = csum[hi] - csum[lo]
    cnt = counts[hi] - counts[lo]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(cnt > 0, total / np.where(cnt > 0, cnt, 1), np.nan)


def _prefix(arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    valid = ~np.isnan(arr)
    csum = np.concatenate([[0.0], np.cumsum(np.where(valid, arr, 0.0))])
    counts = np.concatenate([[0], np.cumsum(valid.astype(np.int64))])
    return csum, counts


def _summarize(arr: np.ndarray, rate_key: str) -> dict:
    if arr.size:
        return {
            "mean_pct": round(float(np.mean(arr)), 2),
            "median_pct": round(float(np.median(arr)), 2),
            rate_key: round(float(np.mean(arr > 0) * 100.0), 1),
        }
    return {"mean_pct": None, "median_pct": None, rate_key: None}


def compute_forward_metrics(
    event_dates: List[str],
    idx_close: pd.DataFrame,
    idx_vol: pd.DataFrame,
    core_amt: pd.Series,
) -> dict:
    """
    计算给定事件日期集合在 T+1/3/5/10/20 的指数表现与结构指标统计。
    向量化实现：预先把指数收盘价/成交量转为 numpy 矩阵，用整数位置索引一次性取出
    所有事件的前瞻收益与前后窗口均值，替代逐事件、逐列的 iloc 循环。
    """
    cal = idx_close.index
    n_cal = len(cal)
    pos_arr = cal.get_indexer(pd.Index(list(event_dates)))
    pos_arr = pos_arr[pos_arr >= 0].astype(np.int64)

    close = {c: idx_close[c].to_numpy(dtype=float) for c in idx_close.columns}

    horizon_stats = {}
    for h in HORIZONS:
        h_key = f"T+{h}"
        horizon_stats[h_key] = {}
        ok = pos_arr + h < n_cal
        p = pos_arr[ok]
        for col, label in INDEX_COLS.items():
            c = close[col]
            c0 = c[p]
            ch = c[p + h]
            mask = ~np.isnan(c0) & ~np.isnan(ch) & (c0 > 0)
            rets = (ch[mask] / c0[mask] - 1.0) * 100.0
            if rets.size:
                st = {
                    "name": label,
                    "n": int(rets.size),
                    "mean_pct": round(float(np.mean(rets)), 2),
                    "median_pct": round(float(np.median(rets)), 2),
                    "win_rate_pct": round(float(np.mean(rets > 0) * 100.0), 1),
                }
            else:
                st = {"name": label, "n": 0, "mean_pct": None, "median_pct": None, "win_rate_pct": None}
            horizon_stats[h_key][col] = st

    # 结构指标统计（口径与原实现一致）：
    # 1) 核心ETF池成交额变化率（后5日/后10日均额 vs 前5日均额）
    # 2) 上证指数成交量变化率（后5日/后10日均量 vs 前5日均量，作为大盘量能代理）
    # 3) 大小盘风格分化：中证1000 - 沪深300（T+5, T+10, T+20）
    # 4) 成长 vs 价值：创业板指 - 上证指数、科创50 - 上证指数（T+5, T+10, T+20）
    amt_cs, amt_cn = _prefix(core_amt.to_numpy(dtype=float))
    vol_cs, vol_cn = _prefix(idx_vol["sh000001"].to_numpy(dtype=float))

    p_all = pos_arr[pos_arr >= 5]
    struct: Dict[str, np.ndarray] = {}

    pre5_amt = _window_mean(amt_cs, amt_cn, p_all - 5, p_all)
    pre5_vol = _window_mean(vol_cs, vol_cn, p_all - 5, p_all)
    for h, cs, cn, pre, key in [
        (5, amt_cs, amt_cn, pre5_amt, "core_etf_amt_chg_5d_pct"),
        (10, amt_cs, amt_cn, pre5_amt, "core_etf_amt_chg_10d_pct"),
        (5, vol_cs, vol_cn, pre5_vol, "sh_vol_chg_5d_pct"),
        (10, vol_cs, vol_cn, pre5_vol, "sh_vol_chg_10d_pct"),
    ]:
        sel = (p_all + h < n_cal) & (pre > 0)
        pp = p_all[sel]
        post = _window_mean(cs, cn, pp + 1, pp + 1 + h)
        struct[key] = (post / pre[sel] - 1.0) * 100.0

    def fwd(sym: str, p: np.ndarray, h: int) -> np.ndarray:
        c = close[sym]
        return (c[p + h] / c[p] - 1.0) * 100.0

    for h in [5, 10, 20]:
        pp = p_all[p_all + h < n_cal]
        r_1000 = fwd("sh000852", pp, h)
        r_300 = fwd("sh000300", pp, h)
        r_cyb = fwd("sz399006", pp, h)
        r_sh = fwd("sh000001", pp, h)
        m1 = ~np.isnan(r_1000) & ~np.isnan(r_300)
        struct[f"csi1000_minus_hs300_{h}d_pct"] = (r_1000 - r_300)[m1]
        m2 = ~np.isnan(r_cyb) & ~np.isnan(r_sh)
        struct[f"cyb_minus_sh_{h}d_pct"] = (r_cyb - r_sh)[m2]
        if h in (5, 20):
            r_star = fwd("sh000688", pp, h)
            m3 = ~np.isnan(r_star) & ~np.isnan(r_sh)
            struct[f"star50_minus_sh_{h}d_pct"] = (r_star - r_sh)[m3]

    order = [
        "core_etf_amt_chg_5d_pct", "core_etf_amt_chg_10d_pct",
        "sh_vol_chg_5d_pct", "sh_vol_chg_10d_pct",
        "csi1000_minus_hs300_5d_pct", "csi1000_minus_hs300_10d_pct", "csi1000_minus_hs300_20d_pct",
        "cyb_minus_sh_5d_pct", "cyb_minus_sh_10d_pct", "cyb_minus_sh_20d_pct",
        "star50_minus_sh_5d_pct", "star50_minus_sh_20d_pct",
    ]
    struct_summary = {k: _summarize(np.asarray(struct[k], dtype=float), "positive_rate_pct") for k in order}
    return {"horizons": horizon_stats, "structure": struct_summary}


def run_backtest() -> dict:
    indices = fetch_index_history()
    prices = fetch_etf_price_history()
    hs300 = indices["sh000300"]
    trading_dates = hs300[(hs300["date"] >= BACKTEST_START) & (hs300["date"] <= BACKTEST_END)]["date"].tolist()
    shares = fetch_etf_shares_history(trading_dates)

    daily, etf_detail, cleaned_actions = build_daily_panel(shares, prices, hs300)
    daily = daily[(daily["date"] >= BACKTEST_START) & (daily["date"] <= BACKTEST_END)].reset_index(drop=True)

    # 构建对齐的指数收盘价与成交量矩阵
    idx_close = pd.DataFrame({"date": trading_dates}).set_index("date")
    idx_vol = pd.DataFrame({"date": trading_dates}).set_index("date")
    for sym, df in indices.items():
        sub = df.set_index("date")
        idx_close[sym] = sub["close"].reindex(trading_dates)
        idx_vol[sym] = sub["volume"].reindex(trading_dates)

    core_amt = daily.set_index("date")["core_amount_yi"].reindex(trading_dates).fillna(0.0)

    cooldown = EOD_THRESHOLDS["cooldown_days"]
    behaviors_out = {}

    for beh in TARGET_BEHAVIORS:
        sub = daily[daily["behavior"] == beh]
        all_dates = sub["date"].tolist()
        indep_dates = dedupe_events(all_dates, trading_dates, cooldown=cooldown)

        metrics_indep = compute_forward_metrics(indep_dates, idx_close, idx_vol, core_amt)
        metrics_all = compute_forward_metrics(all_dates, idx_close, idx_vol, core_amt)

        # 典型代表事件（按绝对净流排序取 Top 5）
        top_examples = []
        sub_indep = sub[sub["date"].isin(indep_dates)].copy()
        sub_indep["abs_flow"] = sub_indep["total_flow_yi"].abs()
        for _, r in sub_indep.sort_values("abs_flow", ascending=False).head(5).iterrows():
            top_examples.append({
                "date": r["date"],
                "total_flow_yi": round(float(r["total_flow_yi"]), 2),
                "zscore": round(float(r["flow_zscore"]), 2),
                "hs300_ret1_pct": round(float(r["hs300_ret1"]), 2) if pd.notna(r["hs300_ret1"]) else 0.0,
                "buy_mgr_cnt": int(r["buy_mgr_cnt"]),
                "sell_mgr_cnt": int(r["sell_mgr_cnt"]),
            })

        behaviors_out[beh] = {
            "total_trigger_days": int(len(all_dates)),
            "independent_events": int(len(indep_dates)),
            "avg_flow_yi": round(float(sub["total_flow_yi"].mean()), 2) if not sub.empty else 0.0,
            "median_flow_yi": round(float(sub["total_flow_yi"].median()), 2) if not sub.empty else 0.0,
            "independent_stats": metrics_indep,
            "all_days_stats": metrics_all,
            "top_examples": top_examples,
        }

    summary = {
        "meta": {
            "start_date": daily["date"].iloc[0],
            "end_date": daily["date"].iloc[-1],
            "total_trading_days": int(len(daily)),
            "normal_days": int((daily["behavior"] == BEHAVIOR_NORMAL).sum()),
            "cooldown_days": cooldown,
            "core_etf_count": len(CORE_ETFS),
            "cleaned_corporate_actions": cleaned_actions,
        },
        "behaviors": behaviors_out,
    }

    # 保存 JSON 与事件明细 CSV
    json_path = OUTPUT_DIR / "backtest_summary.json"
    atomic_write_json(json_path, summary)

    atomic_write_csv(OUTPUT_DIR / "backtest_events.csv", daily)

    # 生成中文 Markdown 统计报表
    md_lines = [
        f"# 国家队 ETF 行为 2020–2026 真实历史统计回测报告",
        f"",
        f"- **回测区间**：{summary['meta']['start_date']} 至 {summary['meta']['end_date']}（共 {summary['meta']['total_trading_days']} 个交易日）",
        f"- **独立事件去重口径**：{cooldown} 个交易日冷却期",
        f"- **数据清洗记录**：自动识别并剔除 {len(cleaned_actions)} 次 ETF 份额合并/拆分伪申赎事件",
        f"",
        f"## 一、各类行为触发频次与资金规模",
        f"| 行为类型 | 总触发交易日数 | 独立事件数(5日冷却) | 日均净申赎(亿元) | 中位数净申赎(亿元) |",
        f"| :--- | :---: | :---: | :---: | :---: |",
    ]
    for beh in TARGET_BEHAVIORS:
        b = behaviors_out[beh]
        md_lines.append(
            f"| {beh} | {b['total_trigger_days']} | {b['independent_events']} | {b['avg_flow_yi']:+.2f} | {b['median_flow_yi']:+.2f} |"
        )
    md_lines.append(f"| {BEHAVIOR_NORMAL} | {summary['meta']['normal_days']} | - | - | - |")

    md_lines.extend(["", "## 二、独立事件后续各指数表现（均值 / 中位数 / 胜率）"])
    for beh in TARGET_BEHAVIORS:
        b = behaviors_out[beh]
        md_lines.append(f"\n### {beh}（独立事件 n={b['independent_events']}）")
        md_lines.append("| 指数 | T+1 | T+3 | T+5 | T+10 | T+20 |")
        md_lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
        hs = b["independent_stats"]["horizons"]
        for sym, label in [
            ("sh000001", "上证指数"),
            ("sz399006", "创业板指"),
            ("sh000688", "科创50"),
            ("sh000985", "中证全指(万得全A代理)"),
        ]:
            cells = []
            for h in HORIZONS:
                st = hs[f"T+{h}"][sym]
                if st["mean_pct"] is None:
                    cells.append("-")
                else:
                    cells.append(f"{st['mean_pct']:+.2f}% / {st['median_pct']:+.2f}% / {st['win_rate_pct']:.0f}%")
            md_lines.append(f"| {label} | " + " | ".join(cells) + " |")

        st = b["independent_stats"]["structure"]
        md_lines.append("")
        md_lines.append("**结构指标变化（均值 / 中位数）**：")
        md_lines.append(
            f"- 核心ETF池成交额变化（后5日vs前5日）：{st['core_etf_amt_chg_5d_pct']['mean_pct']:+.2f}% / {st['core_etf_amt_chg_5d_pct']['median_pct']:+.2f}%；"
            f"后10日vs前5日：{st['core_etf_amt_chg_10d_pct']['mean_pct']:+.2f}% / {st['core_etf_amt_chg_10d_pct']['median_pct']:+.2f}%"
        )
        md_lines.append(
            f"- 上证成交量变化（后5日vs前5日）：{st['sh_vol_chg_5d_pct']['mean_pct']:+.2f}% / {st['sh_vol_chg_5d_pct']['median_pct']:+.2f}%"
        )
        md_lines.append(
            f"- 大小盘分化（中证1000 − 沪深300，小盘/量化代理）：T+5 {st['csi1000_minus_hs300_5d_pct']['mean_pct']:+.2f}% | "
            f"T+10 {st['csi1000_minus_hs300_10d_pct']['mean_pct']:+.2f}% | T+20 {st['csi1000_minus_hs300_20d_pct']['mean_pct']:+.2f}%"
        )
        md_lines.append(
            f"- 成长 vs 价值（创业板 − 上证）：T+5 {st['cyb_minus_sh_5d_pct']['mean_pct']:+.2f}% | "
            f"T+20 {st['cyb_minus_sh_20d_pct']['mean_pct']:+.2f}%；（科创50 − 上证）：T+20 {st['star50_minus_sh_20d_pct']['mean_pct']:+.2f}%"
        )

    md_path = OUTPUT_DIR / "backtest_report.md"
    atomic_write_text(md_path, "\n".join(md_lines))
    print(f"[backtest] 完成！已输出 {json_path} 与 {md_path}")
    return summary


if __name__ == "__main__":
    run_backtest()
