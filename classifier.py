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


def _group_sum_exact(m: pd.DataFrame, col: str) -> pd.Series:
    """按 date 分组求和（日期升序），组内保持原始行顺序，返回以日期字符串为索引的 Series。"""
    codes, uniq = pd.factorize(m["date"], sort=True)
    order = np.argsort(codes, kind="stable")
    cs = codes[order]
    vals = m[col].to_numpy()
    if len(vals) == 0:
        return pd.Series(dtype=float)
    starts = np.flatnonzero(np.r_[True, cs[1:] != cs[:-1]])
    ends = np.r_[starts[1:], len(cs)]
    # 分组求和：逐组 np.sum（与 pandas Series.sum 对小组逐位一致）
    v = vals[order]  # 只重排一次，避免在逐组循环里重复执行花式索引
    sums = np.array([np.sum(v[a:b]) for a, b in zip(starts, ends)], dtype=float)
    return pd.Series(sums, index=pd.Index([str(u) for u in uniq], name="date"))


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

    # 按交易日汇总核心池指标（向量化 groupby 聚合，替代逐日 Python apply）
    sync_th = EOD_THRESHOLDS["single_etf_sync_yi"]
    m["_is_buy_sync"] = m["flow_yi"] >= sync_th
    m["_is_sell_sync"] = m["flow_yi"] <= -sync_th

    g = m.groupby("date", sort=True)
    # 逐组求和沿用 pandas Series.sum 的原始累加顺序/算法，保证与旧版逐日 apply 的结果逐位一致
    # 逐组用 np.sum：对每日最多 10 个值，其累加结果与 pandas Series.sum 逐位一致（已在全样本上核对），
    # 但省去逐组构造 Series 的开销
    daily = pd.DataFrame({
        "total_flow_yi": _group_sum_exact(m, "flow_yi"),
        "core_amount_yi": _group_sum_exact(m, "amount") / 1e8,
        "etf_count": g["flow_yi"].size(),
        "buy_etf_cnt": g["_is_buy_sync"].sum(),
        "sell_etf_cnt": g["_is_sell_sync"].sum(),
        "max_buy_yi": g["flow_yi"].max(),
        "max_sell_yi": g["flow_yi"].min(),
    })
    daily["buy_mgr_cnt"] = m[m["_is_buy_sync"]].groupby("date")["manager"].nunique()
    daily["sell_mgr_cnt"] = m[m["_is_sell_sync"]].groupby("date")["manager"].nunique()
    daily[["buy_mgr_cnt", "sell_mgr_cnt"]] = daily[["buy_mgr_cnt", "sell_mgr_cnt"]].fillna(0)
    # 与原 groupby.apply 输出保持一致的列顺序与浮点类型
    cols = ["total_flow_yi", "core_amount_yi", "etf_count", "buy_etf_cnt", "buy_mgr_cnt",
            "sell_etf_cnt", "sell_mgr_cnt", "max_buy_yi", "max_sell_yi"]
    daily = daily[cols].astype(float).reset_index()
    daily["date"] = daily["date"].astype(str)
    m = m.drop(columns=["_is_buy_sync", "_is_sell_sync"])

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

    # 逐日分类（向量化）
    daily["behavior"] = classify_eod_frame(daily)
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


def classify_eod_frame(daily: pd.DataFrame) -> np.ndarray:
    """
    classify_eod_row 的向量化版本：对整张日度汇总表一次性分类，规则与逐行版本完全一致。
    """
    th = EOD_THRESHOLDS
    flow = daily["total_flow_yi"].to_numpy(dtype=float)
    z = daily["flow_zscore"].to_numpy(dtype=float)
    buy_mgr = daily["buy_mgr_cnt"].to_numpy(dtype=float)
    buy_etf = daily["buy_etf_cnt"].to_numpy(dtype=float)
    sell_mgr = daily["sell_mgr_cnt"].to_numpy(dtype=float)
    sell_etf = daily["sell_etf_cnt"].to_numpy(dtype=float)
    hs1 = daily["hs300_ret1"].to_numpy(dtype=float)
    hs20 = daily["hs300_ret20"].to_numpy(dtype=float)
    hs_ret1 = np.where(np.isnan(hs1), 0.0, hs1)
    hs_ret20 = np.where(np.isnan(hs20), 0.0, hs20)
    max_buy = daily["max_buy_yi"].to_numpy(dtype=float)
    max_sell = daily["max_sell_yi"].to_numpy(dtype=float)

    is_major_buy = (
        ((flow >= th["buy_min_flow_yi"]) & (z >= th["buy_min_zscore"]))
        | ((flow >= th["buy_super_flow_yi"]) & (z >= th["buy_super_zscore"]))
    ) & ((buy_mgr >= th["min_sync_managers"]) | (buy_etf >= th["min_sync_etfs"]))

    is_major_sell = (
        ((flow <= th["sell_max_flow_yi"]) & (z <= th["sell_max_zscore"]))
        | ((flow <= th["sell_super_flow_yi"]) & (z <= th["sell_super_zscore"]))
    ) & ((sell_mgr >= th["min_sync_managers"]) | (sell_etf >= th["min_sync_etfs"])) & (
        (hs_ret1 >= 0.0) | (hs_ret20 > 0.0)
    )

    has_divergence = (max_buy >= th["rotation_divergence_yi"]) & (max_sell <= -th["rotation_divergence_yi"])
    is_rotation = (np.abs(flow) >= th["rotation_min_abs_yi"]) | has_divergence

    # 优先级与逐行判断一致：大额买入 > 大额减持 > 轮动 > 平静
    return np.select(
        [is_major_buy & (hs_ret1 < 0.0), is_major_buy, is_major_sell, is_rotation],
        [BEHAVIOR_DEFENSE, BEHAVIOR_OFFENSE, BEHAVIOR_REDUCE, BEHAVIOR_ROTATION],
        default=BEHAVIOR_NORMAL,
    )


def _max_run(flags: np.ndarray) -> Tuple[int, int]:
    """返回布尔序列中最长连续 True 段的 (长度, 结束下标)；并列时取最早出现的一段。"""
    best_len, best_end, cur = 0, -1, 0
    for i, f in enumerate(flags.tolist()):
        if f:
            cur += 1
            if cur > best_len:
                best_len, best_end = cur, i
        else:
            cur = 0
    return best_len, best_end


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

        # 计算连续极值放量簇（numpy 布尔序列上的最长连续段）
        min_amt_arr = df["min_amount"].to_numpy(dtype=float)
        pos_amts = min_amt_arr[min_amt_arr > 0]
        med_min_amt = float(np.median(pos_amts)) if pos_amts.size else 0.0
        max_cluster = 0
        cluster_end_time = ""
        if med_min_amt > 0:
            flags = min_amt_arr >= th["minute_spike_ratio"] * med_min_amt
            max_cluster, end_idx = _max_run(flags)
            if end_idx >= 0:
                cluster_end_time = str(df["time"].iloc[end_idx])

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
