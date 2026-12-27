"""
国家队 ETF 行为 2020-2026 真实历史统计回测脚本
运行后会生成:
  - output/backtest_summary.json（供实时推送 notifier.py 自动读取历史统计）
  - output/backtest_events.csv（全部触发日与独立事件清单）
  - output/backtest_report.md（完整中文统计报表）
"""
from __future__ import annotations

import json
from typing import Dict, List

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


def compute_forward_metrics(
    event_dates: List[str],
    idx_close: pd.DataFrame,
    idx_vol: pd.DataFrame,
    core_amt: pd.Series,
) -> dict:
    """计算给定事件日期集合在 T+1/3/5/10/20 的指数表现与结构指标统计。"""
    cal = idx_close.index.tolist()
    pos_map = {d: i for i, d in enumerate(cal)}
    n_cal = len(cal)

    index_cols = {
        "sh000001": "上证指数",
        "sz399006": "创业板指",
        "sh000688": "科创50",
        "sh000985": "中证全指(万得全A代理)",
    }

    horizon_stats = {}
    for h in HORIZONS:
        h_key = f"T+{h}"
        horizon_stats[h_key] = {}
        for col, label in index_cols.items():
            rets = []
            for d in event_dates:
                p = pos_map.get(d)
                if p is None or p + h >= n_cal:
                    continue
                c0 = idx_close.iloc[p][col]
                ch = idx_close.iloc[p + h][col]
                if pd.notna(c0) and pd.notna(ch) and c0 > 0:
                    rets.append((ch / c0 - 1.0) * 100.0)
            if rets:
                arr = np.array(rets, dtype=float)
                horizon_stats[h_key][col] = {
                    "name": label,
                    "n": int(len(arr)),
                    "mean_pct": round(float(np.mean(arr)), 2),
                    "median_pct": round(float(np.median(arr)), 2),
                    "win_rate_pct": round(float(np.mean(arr > 0) * 100.0), 1),
                }
            else:
                horizon_stats[h_key][col] = {"name": label, "n": 0, "mean_pct": None, "median_pct": None, "win_rate_pct": None}

    # 结构指标统计：
    # 1) 核心ETF池成交额变化率（后5日/后10日均额 vs 前5日均额）
    # 2) 上证指数成交量变化率（后5日/后10日均量 vs 前5日均量，作为大盘量能代理）
    # 3) 大小盘风格分化：中证1000 - 沪深300（T+5, T+10, T+20）-> 小微盘/量化超额环境代理
    # 4) 成长 vs 价值：创业板指 - 上证指数、科创50 - 上证指数（T+5, T+10, T+20）
    struct = {
        "core_etf_amt_chg_5d_pct": [],
        "core_etf_amt_chg_10d_pct": [],
        "sh_vol_chg_5d_pct": [],
        "sh_vol_chg_10d_pct": [],
        "csi1000_minus_hs300_5d_pct": [],
        "csi1000_minus_hs300_10d_pct": [],
        "csi1000_minus_hs300_20d_pct": [],
        "cyb_minus_sh_5d_pct": [],
        "cyb_minus_sh_10d_pct": [],
        "cyb_minus_sh_20d_pct": [],
        "star50_minus_sh_5d_pct": [],
        "star50_minus_sh_20d_pct": [],
    }

    for d in event_dates:
        p = pos_map.get(d)
        if p is None or p < 5:
            continue
        pre5_amt = core_amt.iloc[p - 5 : p].mean()
        pre5_vol = idx_vol["sh000001"].iloc[p - 5 : p].mean()

        if p + 5 < n_cal and pre5_amt > 0:
            post5_amt = core_amt.iloc[p + 1 : p + 6].mean()
            struct["core_etf_amt_chg_5d_pct"].append((post5_amt / pre5_amt - 1.0) * 100.0)
        if p + 10 < n_cal and pre5_amt > 0:
            post10_amt = core_amt.iloc[p + 1 : p + 11].mean()
            struct["core_etf_amt_chg_10d_pct"].append((post10_amt / pre5_amt - 1.0) * 100.0)

        if p + 5 < n_cal and pre5_vol > 0:
            post5_vol = idx_vol["sh000001"].iloc[p + 1 : p + 6].mean()
            struct["sh_vol_chg_5d_pct"].append((post5_vol / pre5_vol - 1.0) * 100.0)
        if p + 10 < n_cal and pre5_vol > 0:
            post10_vol = idx_vol["sh000001"].iloc[p + 1 : p + 11].mean()
            struct["sh_vol_chg_10d_pct"].append((post10_vol / pre5_vol - 1.0) * 100.0)

        for h in [5, 10, 20]:
            if p + h >= n_cal:
                continue
            r_1000 = (idx_close.iloc[p + h]["sh000852"] / idx_close.iloc[p]["sh000852"] - 1.0) * 100.0
            r_300 = (idx_close.iloc[p + h]["sh000300"] / idx_close.iloc[p]["sh000300"] - 1.0) * 100.0
            r_cyb = (idx_close.iloc[p + h]["sz399006"] / idx_close.iloc[p]["sz399006"] - 1.0) * 100.0
            r_sh = (idx_close.iloc[p + h]["sh000001"] / idx_close.iloc[p]["sh000001"] - 1.0) * 100.0
            r_star = (idx_close.iloc[p + h]["sh000688"] / idx_close.iloc[p]["sh000688"] - 1.0) * 100.0
            if pd.notna(r_1000) and pd.notna(r_300):
                struct[f"csi1000_minus_hs300_{h}d_pct"].append(r_1000 - r_300)
            if pd.notna(r_cyb) and pd.notna(r_sh):
                struct[f"cyb_minus_sh_{h}d_pct"].append(r_cyb - r_sh)
            if h in (5, 20) and pd.notna(r_star) and pd.notna(r_sh):
                struct[f"star50_minus_sh_{h}d_pct"].append(r_star - r_sh)

    struct_summary = {}
    for k, vals in struct.items():
        if vals:
            arr = np.array(vals, dtype=float)
            struct_summary[k] = {
                "mean_pct": round(float(np.mean(arr)), 2),
                "median_pct": round(float(np.median(arr)), 2),
                "positive_rate_pct": round(float(np.mean(arr > 0) * 100.0), 1),
            }
        else:
            struct_summary[k] = {"mean_pct": None, "median_pct": None, "positive_rate_pct": None}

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
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    daily.to_csv(OUTPUT_DIR / "backtest_events.csv", index=False)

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
    md_path.write_text("\n".join(md_lines), encoding="utf-8")
    print(f"[backtest] 完成！已输出 {json_path} 与 {md_path}")
    return summary


if __name__ == "__main__":
    run_backtest()
