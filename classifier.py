"""
国家队 ETF 行为分类引擎（T+1 盘后份额确认 + T+0 盘中分钟级预警）
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from config import CORE_ETFS, EOD_THRESHOLDS, ETF_MAP, INTRADAY_THRESHOLDS

BEHAVIOR_DEFENSE = "防守托底型"
BEHAVIOR_OFFENSE = "进攻性买入型"
BEHAVIOR_REDUCE = "高位减持调节型"
BEHAVIOR_ROTATION = "常态化调仓/结构轮动型"
BEHAVIOR_NORMAL = "常规平静日"


def build_daily_panel(
    shares_df: pd.DataFrame,
    prices_df: pd.DataFrame,
    hs300_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, List[dict]]:
    """
    合并每日份额与行情，清洗 ETF 份额拆分/合并异常，计算每只 ETF 估算净申购额（亿元）
    以及核心池汇总特征（合计净申购、60日滚动Z-score、跨管理人同步数、沪深300涨跌幅等）。
    返回: (daily_summary_df, etf_detail_df, cleaned_corporate_actions)
    """
    s = shares_df.copy()
    p = prices_df.copy()
    s["code"] = s["code"].astype(str).str.zfill(6)
    p["code"] = p["code"].astype(str).str.zfill(6)

    m = pd.merge(s, p[["date", "code", "close", "amount"]], on=["date", "code"], how="inner")
    m = m.sort_values(["code", "date"]).reset_index(drop=True)

    # 计算相邻交易日份额变化（若相邻间隔 > 10 天视为数据断层，不计入单日申赎）
    m["dt"] = pd.to_datetime(m["date"])
    m["prev_dt"] = m.groupby("code")["dt"].shift(1)
    m["gap_days"] = (m["dt"] - m["prev_dt"]).dt.days
    m["prev_shares"] = m.groupby("code")["shares"].shift(1)
    m["prev_close"] = m.groupby("code")["close"].shift(1)
    m["share_ratio"] = m["shares"] / m["prev_shares"]
    m["price_ratio"] = m["close"] / m["prev_close"]
    m["raw_flow_yuan"] = (m["shares"] - m["prev_shares"]) * m["close"]
    m["flow_yi"] = m["raw_flow_yuan"] / 1e8

    # 数据断层处理
    m.loc[m["gap_days"].isna() | (m["gap_days"] > 10), "flow_yi"] = 0.0

    # 自动识别并剔除 ETF 份额拆分/合并导致的伪申赎（如 510310 2024-09-20、512100 2022-09-05、159845 2022-08-01）
    is_split = (
        ((m["share_ratio"] < 0.65) | (m["share_ratio"] > 1.60))
        & (
            ((m["raw_flow_yuan"].abs() > 1.5 * m["amount"]) & (m["flow_yi"].abs() > 25.0))
            | ((m["share_ratio"] * m["price_ratio"] - 1.0).abs() < 0.15)
        )
    )
    cleaned_actions = []
    for _, row in m[is_split].iterrows():
        cleaned_actions.append({
            "date": row["date"],
            "code": row["code"],
            "name": ETF_MAP.get(row["code"], {}).get("name", row["code"]),
            "share_ratio": round(float(row["share_ratio"]), 4),
            "price_ratio": round(float(row["price_ratio"]), 4),
            "raw_flow_yi": round(float(row["flow_yi"]), 2),
        })
    m.loc[is_split, "flow_yi"] = 0.0

    m["manager"] = m["code"].map(lambda c: ETF_MAP.get(c, {}).get("manager", "未知"))
    m["name"] = m["code"].map(lambda c: ETF_MAP.get(c, {}).get("name", c))
    m["index_group"] = m["code"].map(lambda c: ETF_MAP.get(c, {}).get("index_group", "其他"))

    # 按交易日汇总核心池指标
    sync_th = EOD_THRESHOLDS["single_etf_sync_yi"]

    def agg_day(g: pd.DataFrame) -> pd.Series:
        buy_g = g[g["flow_yi"] >= sync_th]
        sell_g = g[g["flow_yi"] <= -sync_th]
        return pd.Series({
            "total_flow_yi": g["flow_yi"].sum(),
            "core_amount_yi": g["amount"].sum() / 1e8,
            "etf_count": len(g),
            "buy_etf_cnt": len(buy_g),
            "buy_mgr_cnt": buy_g["manager"].nunique(),
            "sell_etf_cnt": len(sell_g),
            "sell_mgr_cnt": sell_g["manager"].nunique(),
            "max_buy_yi": g["flow_yi"].max(),
            "max_sell_yi": g["flow_yi"].min(),
        })

    daily = m.groupby("date", as_index=False).apply(agg_day, include_groups=False).sort_values("date").reset_index(drop=True)

    # 合并沪深300行情（当日涨跌幅、近20日涨跌幅）
    hs = hs300_df[["date", "close"]].copy().sort_values("date").reset_index(drop=True)
    hs["hs300_ret1"] = hs["close"].pct_change() * 100.0
    hs["hs300_ret20"] = hs["close"].pct_change(20) * 100.0
    daily = pd.merge(daily, hs[["date", "hs300_ret1", "hs300_ret20"]], on="date", how="left")

    # 60 日滚动 Z-score（使用前 60 日不含当日的均值与标准差，避免前视偏差）
    win = EOD_THRESHOLDS["zscore_window"]
    roll_mean = daily["total_flow_yi"].shift(1).rolling(win, min_periods=20).mean()
    roll_std = daily["total_flow_yi"].shift(1).rolling(win, min_periods=20).std().replace(0, np.nan)
    daily["flow_zscore"] = (daily["total_flow_yi"] - roll_mean) / roll_std
    daily["flow_zscore"] = daily["flow_zscore"].fillna(0.0)

    # 逐日分类
    daily["behavior"] = daily.apply(classify_eod_row, axis=1)
    return daily, m, cleaned_actions


def classify_eod_row(row: pd.Series) -> str:
    """
    对单个交易日的盘后汇总特征进行互斥行为分类。
    """
    th = EOD_THRESHOLDS
    flow = float(row["total_flow_yi"])
    z = float(row["flow_zscore"])
    buy_mgr = int(row["buy_mgr_cnt"])
    buy_etf = int(row["buy_etf_cnt"])
    sell_mgr = int(row["sell_mgr_cnt"])
    sell_etf = int(row["sell_etf_cnt"])
    hs_ret1 = float(row["hs300_ret1"]) if pd.notna(row["hs300_ret1"]) else 0.0
    hs_ret20 = float(row["hs300_ret20"]) if pd.notna(row["hs300_ret20"]) else 0.0

    # 1. 大额同步净申购判定
    is_major_buy = (
        ((flow >= th["buy_min_flow_yi"] and z >= th["buy_min_zscore"])
         or (flow >= th["buy_super_flow_yi"] and z >= th["buy_super_zscore"]))
        and (buy_mgr >= th["min_sync_managers"] or buy_etf >= th["min_sync_etfs"])
    )
    if is_major_buy:
        if hs_ret1 < 0.0:
            return BEHAVIOR_DEFENSE
        else:
            return BEHAVIOR_OFFENSE

    # 2. 高位同步大额减持判定
    is_major_sell = (
        ((flow <= th["sell_max_flow_yi"] and z <= th["sell_max_zscore"])
         or (flow <= th["sell_super_flow_yi"] and z <= th["sell_super_zscore"]))
        and (sell_mgr >= th["min_sync_managers"] or sell_etf >= th["min_sync_etfs"])
        and (hs_ret1 >= 0.0 or hs_ret20 > 0.0)
    )
    if is_major_sell:
        return BEHAVIOR_REDUCE

    # 3. 常态化调仓 / 结构轮动型判定
    has_divergence = (
        float(row["max_buy_yi"]) >= th["rotation_divergence_yi"]
        and float(row["max_sell_yi"]) <= -th["rotation_divergence_yi"]
    )
    if abs(flow) >= th["rotation_min_abs_yi"] or has_divergence:
        return BEHAVIOR_ROTATION

    return BEHAVIOR_NORMAL


def classify_intraday(
    minute_map: Dict[str, pd.DataFrame],
    spot_map: Dict[str, dict],
    hist_avg_amount_map: Dict[str, float],
) -> dict:
    """
    T+0 盘中分钟级成交量异动判定引擎。
    检测：
      1) 单只 ETF 分钟级“连续极值放量簇”（连续 >=3 分钟单分钟成交额 >= 当日分钟中位数 3 倍）
      2) 相对近 20 日日均同进度成交额的量比（>= 2.0 倍）
      3) 跨基金公司同步异动数 + 沪深300盘中涨跌幅 -> 输出盘中行为预警
    """
    th = INTRADAY_THRESHOLDS
    hs300_spot = spot_map.get("sh000300", {})
    hs300_pct = float(hs300_spot.get("pct_chg", 0.0))

    etf_signals = []
    alert_managers = set()
    alert_etfs = 0
    trade_date = ""
    latest_min = ""
    total_intraday_amt_yi = 0.0

    for item in CORE_ETFS:
        code = item["code"]
        sym = item["sina"]
        df = minute_map.get(code, pd.DataFrame())
        spot = spot_map.get(sym, {})
        if df.empty:
            continue

        trade_date = str(df["trade_date"].iloc[-1])
        latest_min = str(df["time"].iloc[-1])
        elapsed_mins = max(1, len(df))
        progress = min(1.0, elapsed_mins / 240.0)

        cum_amt_yuan = float(df["cum_amount"].iloc[-1])
        total_intraday_amt_yi += cum_amt_yuan / 1e8

        # 计算连续极值放量簇
        pos_amts = df["min_amount"][df["min_amount"] > 0]
        med_min_amt = float(pos_amts.median()) if not pos_amts.empty else 0.0
        max_cluster = 0
        cur_cluster = 0
        cluster_end_time = ""
        if med_min_amt > 0:
            for _, r in df.iterrows():
                if r["min_amount"] >= th["minute_spike_ratio"] * med_min_amt:
                    cur_cluster += 1
                    if cur_cluster > max_cluster:
                        max_cluster = cur_cluster
                        cluster_end_time = str(r["time"])
                else:
                    cur_cluster = 0

        # 相对近 20 日日均成交额同进度量比
        avg20_yuan = hist_avg_amount_map.get(code, 0.0)
        expected_yuan = avg20_yuan * progress if avg20_yuan > 0 else 0.0
        vol_ratio = (cum_amt_yuan / expected_yuan) if expected_yuan > 0 else 1.0

        triggered = (max_cluster >= th["cluster_minutes"]) or (vol_ratio >= th["vol_ratio_alert"])
        if triggered:
            alert_etfs += 1
            alert_managers.add(item["manager"])

        etf_signals.append({
            "code": code,
            "name": item["name"],
            "manager": item["manager"],
            "pct_chg": round(float(spot.get("pct_chg", 0.0)), 2),
            "cum_amount_yi": round(cum_amt_yuan / 1e8, 2),
            "vol_ratio_20d": round(vol_ratio, 2),
            "max_spike_cluster_mins": int(max_cluster),
            "cluster_time": cluster_end_time,
            "triggered": triggered,
        })

    sync_ok = (len(alert_managers) >= th["min_sync_managers"]) or (alert_etfs >= th["min_sync_etfs"])
    if sync_ok:
        if hs300_pct <= th["hs300_defense_pct"]:
            behavior = BEHAVIOR_DEFENSE
            level = "HIGH"
            summary = f"盘中预警：疑似【{BEHAVIOR_DEFENSE}】（{len(alert_managers)}家管理人/{alert_etfs}只核心ETF同步极值放量，沪深300 {hs300_pct:+.2f}%）"
        elif hs300_pct >= th["hs300_offense_pct"]:
            behavior = BEHAVIOR_OFFENSE
            level = "HIGH"
            summary = f"盘中预警：疑似【{BEHAVIOR_OFFENSE}】（{len(alert_managers)}家管理人/{alert_etfs}只核心ETF同步放量拉升，沪深300 {hs300_pct:+.2f}%）"
        else:
            behavior = BEHAVIOR_ROTATION
            level = "MEDIUM"
            summary = f"盘中预警：疑似【{BEHAVIOR_ROTATION}】（{len(alert_managers)}家管理人/{alert_etfs}只核心ETF同步放量，沪深300震荡 {hs300_pct:+.2f}%）"
    else:
        behavior = BEHAVIOR_NORMAL
        level = "LOW"
        summary = f"盘中常规波动（仅 {len(alert_managers)}家管理人/{alert_etfs}只核心ETF异动，未达同步阈值，沪深300 {hs300_pct:+.2f}%）"

    return {
        "mode": "intraday",
        "trade_date": trade_date,
        "latest_minute": latest_min,
        "behavior": behavior,
        "alert_level": level,
        "triggered": sync_ok,
        "summary": summary,
        "hs300_pct_chg": round(hs300_pct, 2),
        "total_intraday_amount_yi": round(total_intraday_amt_yi, 2),
        "sync_managers": sorted(alert_managers),
        "sync_etf_count": alert_etfs,
        "etf_details": sorted(etf_signals, key=lambda x: x["vol_ratio_20d"], reverse=True),
    }
