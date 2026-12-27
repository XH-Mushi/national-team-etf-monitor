"""
国家队 ETF 行为监控与回测系统 - 数据抓取与本地缓存模块
全部采用免费公开数据源：
1. 上交所官方 ETF 份额接口（http://query.sse.com.cn/commonQuery.do）
2. 深交所官方 ETF 份额接口（akshare.fund_scale_daily_szse）
3. 新浪/腾讯免费 ETF 与指数日线、分钟级行情接口
"""
from __future__ import annotations

import datetime as dt
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional

import akshare as ak
import numpy as np
import pandas as pd
import requests

from config import (
    BACKTEST_END,
    BACKTEST_START,
    CORE_ETFS,
    DATA_DIR,
    ETF_MAP,
    MARKET_INDICES,
    SSE_CODES,
    SZSE_CODES,
)

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    )
}


def fetch_index_history(force_refresh: bool = False) -> Dict[str, pd.DataFrame]:
    """获取 6 大市场基准与风格代理指数日线数据（带本地 CSV 缓存）。"""
    result: Dict[str, pd.DataFrame] = {}
    for sym, meta in MARKET_INDICES.items():
        cache_file = DATA_DIR / f"index_{sym}.csv"
        if cache_file.exists() and not force_refresh:
            df = pd.read_csv(cache_file)
            df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
            result[sym] = df
            continue

        if meta["source"] == "sina":
            df = ak.index_zh_daily_sina(symbol=sym)
        else:
            df = ak.index_zh_daily_tx(symbol=sym)

        df = df.copy()
        df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
        df = df[df["date"] >= "2019-11-01"].sort_values("date").drop_duplicates("date")
        df.to_csv(cache_file, index=False)
        result[sym] = df
        print(f"[index] {sym} ({meta['name']}): {len(df)} rows, {df['date'].iloc[0]} ~ {df['date'].iloc[-1]}")
    return result


def fetch_etf_price_history(force_refresh: bool = False) -> pd.DataFrame:
    """获取 10 只核心 ETF 的日线行情（收盘价、成交量、成交额），带缓存。"""
    cache_file = DATA_DIR / "etf_prices_daily.csv"
    if cache_file.exists() and not force_refresh:
        df = pd.read_csv(cache_file, dtype={"code": str})
        return df

    frames = []
    for item in CORE_ETFS:
        code = item["code"]
        df = ak.fund_etf_hist_sina(symbol=item["sina"])
        df = df.copy()
        df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
        df = df[df["date"] >= "2019-11-01"].sort_values("date").drop_duplicates("date")
        df["code"] = code
        cols = ["date", "code", "open", "high", "low", "close", "volume", "amount"]
        frames.append(df[cols])
        print(f"[etf_price] {code} ({item['name']}): {len(df)} rows, {df['date'].iloc[0]} ~ {df['date'].iloc[-1]}")

    out = pd.concat(frames, ignore_index=True)
    out.to_csv(cache_file, index=False)
    return out


def _fetch_sse_single_day(date_str: str, session: requests.Session, retries: int = 3) -> List[dict]:
    """抓取上交所指定交易日的全部 ETF 份额，过滤出核心池。TOT_VOL 单位为万份，统一转为份。"""
    url = "http://query.sse.com.cn/commonQuery.do"
    params = {
        "sqlId": "COMMON_SSE_ZQPZ_ETFZL_XXPL_ETFGM_SEARCH_L",
        "STAT_DATE": date_str,
        "isPagination": "false",
    }
    sse_set = set(SSE_CODES)
    for attempt in range(retries):
        try:
            r = session.get(url, params=params, timeout=15)
            if r.status_code == 200:
                rows = r.json().get("result", [])
                out = []
                for row in rows:
                    code = str(row.get("SEC_CODE", "")).strip()
                    if code in sse_set:
                        vol_wan = float(row.get("TOT_VOL", 0) or 0)
                        out.append({
                            "date": row.get("STAT_DATE", date_str),
                            "code": code,
                            "shares": vol_wan * 10000.0,
                        })
                return out
        except Exception:
            time.sleep(0.4 * (attempt + 1))
    return []


def fetch_szse_shares_range(start_date: str, end_date: str) -> pd.DataFrame:
    """按 150 天分段抓取深交所核心 ETF 日频份额（官网限制单次不超过 6 个月）。"""
    sz_set = set(SZSE_CODES)
    d0 = dt.date.fromisoformat(start_date)
    d1 = dt.date.fromisoformat(end_date)
    frames = []
    cur = d0
    while cur <= d1:
        nxt = min(cur + dt.timedelta(days=150), d1)
        s_str = cur.strftime("%Y%m%d")
        e_str = nxt.strftime("%Y%m%d")
        for attempt in range(3):
            try:
                df = ak.fund_scale_daily_szse(start_date=s_str, end_date=e_str, symbol="ETF")
                if df is not None and not df.empty:
                    df["基金代码"] = df["基金代码"].astype(str).str.zfill(6)
                    sub = df[df["基金代码"].isin(sz_set)].copy()
                    if not sub.empty:
                        sub = sub.rename(columns={"日期": "date", "基金代码": "code", "基金份额": "shares"})
                        sub["date"] = pd.to_datetime(sub["date"]).dt.strftime("%Y-%m-%d")
                        sub["shares"] = pd.to_numeric(sub["shares"], errors="coerce")
                        frames.append(sub[["date", "code", "shares"]])
                break
            except Exception as e:
                if attempt == 2:
                    print(f"[szse_warn] {s_str}-{e_str} failed: {e}")
                time.sleep(1.0 * (attempt + 1))
        cur = nxt + dt.timedelta(days=1)
    if not frames:
        return pd.DataFrame(columns=["date", "code", "shares"])
    return pd.concat(frames, ignore_index=True).drop_duplicates(["date", "code"])


def fetch_etf_shares_history(
    trading_dates: List[str],
    force_refresh: bool = False,
    max_workers: int = 16,
) -> pd.DataFrame:
    """
    获取 10 只核心 ETF 的历史日频份额（SSE + SZSE），支持断点增量缓存。
    """
    cache_file = DATA_DIR / "etf_shares_daily.csv"
    existing = pd.DataFrame(columns=["date", "code", "shares"])
    if cache_file.exists() and not force_refresh:
        existing = pd.read_csv(cache_file, dtype={"code": str})
        existing["code"] = existing["code"].str.zfill(6)

    existing_sse_dates = set(existing[existing["code"].isin(SSE_CODES)]["date"].unique())
    missing_sse_dates = [d for d in trading_dates if d not in existing_sse_dates]

    new_frames = []
    if missing_sse_dates:
        print(f"[sse_shares] 需要抓取 {len(missing_sse_dates)} 个交易日...")
        session = requests.Session()
        session.headers.update({"Referer": "http://www.sse.com.cn/", "User-Agent": HEADERS["User-Agent"]})
        adapter = requests.adapters.HTTPAdapter(pool_connections=max_workers, pool_maxsize=max_workers)
        session.mount("http://", adapter)

        records = []
        done = 0
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            futs = {ex.submit(_fetch_sse_single_day, d, session): d for d in missing_sse_dates}
            for fut in as_completed(futs):
                rows = fut.result()
                if rows:
                    records.extend(rows)
                done += 1
                if done % 200 == 0 or done == len(missing_sse_dates):
                    print(f"  [sse_shares] 进度 {done}/{len(missing_sse_dates)}, 累计记录 {len(records)}")
        if records:
            new_frames.append(pd.DataFrame(records))

    existing_sz_dates = set(existing[existing["code"].isin(SZSE_CODES)]["date"].unique())
    missing_sz_dates = sorted([d for d in trading_dates if d not in existing_sz_dates])
    if missing_sz_dates:
        print(f"[szse_shares] 需要抓取区间 {missing_sz_dates[0]} ~ {missing_sz_dates[-1]} (缺 {len(missing_sz_dates)} 日)...")
        sz_df = fetch_szse_shares_range(missing_sz_dates[0], missing_sz_dates[-1])
        if not sz_df.empty:
            new_frames.append(sz_df)
            print(f"  [szse_shares] 获取 {len(sz_df)} 条记录")

    if new_frames:
        merged = pd.concat([existing] + new_frames, ignore_index=True)
        merged["code"] = merged["code"].astype(str).str.zfill(6)
        merged["shares"] = pd.to_numeric(merged["shares"], errors="coerce")
        merged = merged.dropna(subset=["date", "code", "shares"])
        merged = merged.drop_duplicates(["date", "code"], keep="last").sort_values(["date", "code"])
        merged.to_csv(cache_file, index=False)
        return merged

    return existing.sort_values(["date", "code"])


def fetch_intraday_minute_qq(sina_symbol: str) -> pd.DataFrame:
    """
    从腾讯免费分时接口拉取最新交易日的 1 分钟级分时成交数据。
    返回列: time(HHMM), price, cum_vol_hand, cum_amount, min_amount
    """
    url = f"https://web.ifzq.gtimg.cn/appstock/app/minute/query?code={sina_symbol}"
    r = requests.get(url, headers=HEADERS, timeout=10)
    r.raise_for_status()
    payload = r.json()
    node = payload.get("data", {}).get(sina_symbol, {})
    trade_date = node.get("data", {}).get("date", "")
    raw_lines = node.get("data", {}).get("data", [])
    rows = []
    prev_amt = 0.0
    for line in raw_lines:
        parts = line.split()
        if len(parts) < 4:
            continue
        t_str, price, cum_vol, cum_amt = parts[0], float(parts[1]), float(parts[2]), float(parts[3])
        min_amt = max(0.0, cum_amt - prev_amt)
        prev_amt = cum_amt
        rows.append({
            "trade_date": trade_date,
            "time": t_str,
            "price": price,
            "cum_vol_hand": cum_vol,
            "cum_amount": cum_amt,
            "min_amount": min_amt,
        })
    return pd.DataFrame(rows)


def fetch_spot_quotes_qq(sina_symbols: List[str]) -> Dict[str, dict]:
    """从腾讯免费行情接口批量获取最新快照（现价、昨收、涨跌幅、成交额）。"""
    url = "https://qt.gtimg.cn/q=" + ",".join(sina_symbols)
    r = requests.get(url, headers=HEADERS, timeout=10)
    r.encoding = "gbk"
    out = {}
    for line in r.text.strip().splitlines():
        if "=" not in line:
            continue
        lhs, rhs = line.split("=", 1)
        sym = lhs.replace("v_", "").strip()
        parts = rhs.strip().strip('";').split("~")
        if len(parts) < 38:
            continue
        try:
            price = float(parts[3] or 0)
            prev_close = float(parts[4] or 0)
            pct = float(parts[32] or 0) if parts[32] else ((price / prev_close - 1) * 100 if prev_close else 0.0)
            amount_wan = float(parts[37] or 0)
            out[sym] = {
                "symbol": sym,
                "name": parts[1],
                "price": price,
                "prev_close": prev_close,
                "pct_chg": pct,
                "amount_yuan": amount_wan * 10000.0,
                "update_time": parts[30] if len(parts) > 30 else "",
            }
        except ValueError:
            continue
    return out
