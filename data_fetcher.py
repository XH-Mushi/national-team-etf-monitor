"""
国家队 ETF 行为监控与回测系统 - 数据抓取与本地缓存模块
全部采用免费公开数据源：
1. 上交所官方 ETF 份额接口（http://query.sse.com.cn/commonQuery.do）
2. 深交所官方 ETF 份额接口（akshare.fund_scale_daily_szse）
3. 新浪/腾讯免费 ETF 与指数日线、分钟级行情接口

性能要点：
- 全局共享 requests.Session（连接池 + 自动重试退避 + 连接/读取超时）；
- 新浪日线：HTTP 报文并行下载（线程池），JS 解码在主线程串行执行
  （py_mini_racer / V8 非线程安全，多线程并发解码会段错误），解码脚本与 akshare 相同，结果逐位一致；
- --refresh 智能刷新：本地缓存已覆盖最新交易日、且写入时间晚于该日收盘时直接短路，不发起历史下载；
  否则 ETF 与新浪指数日线并行重取原始全量（接口不支持按日期区间），中证全指用腾讯源按起始日期
  增量获取并去重合并；
- --full-refresh 强制用原始数据源整体重建缓存；
- 所有缓存文件原子写入。
"""
from __future__ import annotations

import datetime as dt
import json
import re
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd

# requests / urllib3 仅在真正发起网络请求时导入（约 0.05 秒），纯缓存路径不承担该开销
requests = None  # type: ignore[assignment]
HTTPAdapter = None  # type: ignore[assignment]
Retry = None  # type: ignore[assignment]


def _load_requests() -> None:
    global requests, HTTPAdapter, Retry
    if requests is None:
        import requests as _rq
        from requests.adapters import HTTPAdapter as _HA
        from urllib3.util.retry import Retry as _RT
        requests, HTTPAdapter, Retry = _rq, _HA, _RT

from config import (
    BASE_DIR,
    CORE_ETFS,
    DATA_DIR,
    MARKET_INDICES,
    SSE_CODES,
    SZSE_CODES,
)
from io_utils import atomic_write_csv

logger = logging.getLogger("ntm.data")

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    )
}

DEFAULT_TIMEOUT: Tuple[float, float] = (4.0, 10.0)   # (连接超时, 读取超时) 秒
MAX_WORKERS = 6                                      # 免费接口安全并发数
INCREMENTAL_MAX_GAP_DAYS = 60                        # 缓存落后超过该自然日数则回退全量源
HISTORY_START = "2019-11-01"
_KLC_DECODER_JS = BASE_DIR / "sina_klc_decode.js"
PRICE_COLS = ["date", "code", "open", "high", "low", "close", "volume", "amount"]

_session: Optional[requests.Session] = None
_session_lock = threading.Lock()


def get_session() -> requests.Session:
    """返回进程内共享的 requests.Session（连接池复用 TLS 连接，自动重试）。"""
    global _session
    if _session is None:
        _load_requests()
        with _session_lock:
            if _session is None:
                s = requests.Session()
                retry = Retry(
                    total=3,
                    connect=3,
                    read=2,
                    backoff_factor=0.4,
                    status_forcelist=(429, 500, 502, 503, 504),
                    allowed_methods=frozenset(["GET", "POST"]),
                    raise_on_status=False,
                )
                adapter = HTTPAdapter(pool_connections=MAX_WORKERS * 2, pool_maxsize=MAX_WORKERS * 2, max_retries=retry)
                s.mount("https://", adapter)
                s.mount("http://", adapter)
                s.headers.update(HEADERS)
                _session = s
    return _session


def _get(url: str, *, timeout=DEFAULT_TIMEOUT, headers: Optional[dict] = None, params: Optional[dict] = None) -> requests.Response:
    r = get_session().get(url, timeout=timeout, headers=headers, params=params)
    r.raise_for_status()
    return r


def _parallel_map(fn, items: list, max_workers: int = MAX_WORKERS) -> list:
    """并行执行 fn(item)，按输入顺序返回 [result 或 Exception]。"""
    items = list(items)
    out: list = [None] * len(items)
    if not items:
        return out
    with ThreadPoolExecutor(max_workers=max(1, min(max_workers, len(items)))) as ex:
        futs = {ex.submit(fn, it): i for i, it in enumerate(items)}
        for fut in as_completed(futs):
            i = futs[fut]
            try:
                out[i] = fut.result()
            except Exception as e:  # noqa: BLE001
                out[i] = e
    return out


# --------------------------------------------------------------------------------------
# 新浪 KLC 日线解码（与 akshare 使用同一份解码脚本，结果逐位一致）
# --------------------------------------------------------------------------------------
_decoder = None


def _decode_sina_klc(text: str) -> list:
    global _decoder
    payload = text.split("=")[1].split(";")[0].replace('"', "")
    if _decoder is None:
        import py_mini_racer

        ctx = py_mini_racer.MiniRacer()
        ctx.eval(_KLC_DECODER_JS.read_text(encoding="utf-8"))
        _decoder = ctx
    return _decoder.call("d", payload)


def close_sina_decoder() -> None:
    """
    在解释器退出前主动关闭缓存的 V8 解码器。
    py_mini_racer 的 MiniRacer.__del__ 会 join 其事件循环线程；若该对象直到解释器关闭阶段的
    垃圾回收才被释放，join 可能永久阻塞，导致进程在打印完结果后无法退出。
    """
    global _decoder
    dec, _decoder = _decoder, None
    if dec is not None:
        try:
            dec.close()
        except Exception as e:  # noqa: BLE001
            logger.debug("关闭新浪解码器失败: %s", e)


def _sina_kline_frame(text: str) -> pd.DataFrame:
    df = pd.DataFrame(_decode_sina_klc(text))
    if df.empty:
        return df
    df["date"] = pd.to_datetime(df["date"], errors="coerce", utc=True).dt.tz_localize(None)
    for c in ["open", "high", "low", "close", "volume", "amount"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df["date"] = df["date"].dt.date
    return df.sort_values("date")


def _sina_index_url(sym: str) -> str:
    return f"https://finance.sina.com.cn/realstock/company/{sym}/hisdata/klc_kl.js"


def _sina_etf_url(sym: str) -> str:
    return f"https://finance.sina.com.cn/realstock/company/{sym}/hisdata_klc2/klc_kl.js"


def _fetch_sina_index_full(sym: str) -> pd.DataFrame:
    """原始口径：等价于 akshare.index_zh_daily_sina。"""
    try:
        text = _get(_sina_index_url(sym), params={"d": "2020_2_4"}, timeout=(4.0, 15.0)).text
        return _sina_kline_frame(text)
    except Exception as e:
        logger.warning("[index] %s 直连解码失败(%s)，回退 akshare", sym, e)
        import akshare as ak

        return ak.index_zh_daily_sina(symbol=sym)


def _fetch_sina_etf_full(sym: str) -> pd.DataFrame:
    """原始口径：等价于 akshare.fund_etf_hist_sina。"""
    try:
        text = _get(_sina_etf_url(sym), timeout=(4.0, 15.0)).text
        return _sina_kline_frame(text)
    except Exception as e:
        logger.warning("[etf_price] %s 直连解码失败(%s)，回退 akshare", sym, e)
        import akshare as ak

        return ak.fund_etf_hist_sina(symbol=sym)


def _fetch_tx_index_range_direct(sym: str, start_date: str) -> pd.DataFrame:
    """
    直接请求腾讯日 K 接口，复刻 akshare.index_zh_daily_tx(symbol, start_date=...) 在给定起始日期时的解析口径
    （字段顺序、成交量×100、换手率/100、成交额×10000、去重与日期过滤），避免为一次增量请求导入 akshare（约 0.45 秒）。
    """
    dt_start = dt.datetime.strptime(start_date, "%Y%m%d")
    dt_end = dt.datetime.combine(dt.date.today(), dt.datetime.min.time())
    url = "https://proxy.finance.qq.com/ifzqgtimg/appstock/app/newfqkline/get"
    temp_df = pd.DataFrame()
    for year in range(dt_start.year, dt_end.year + 1):
        params = {
            "_var": "kline_dayqfq",
            "param": f"{sym},day,{year}-01-01,{year + 1}-12-31,640,qfq",
            "r": "0.8205512681390605",
        }
        text = _get(url, params=params).text
        payload = json.loads(text[text.find("={") + 1:])["data"][sym]
        try:
            inner = pd.DataFrame(payload["day"])
        except Exception:
            inner = pd.DataFrame(payload["qfqday"])
        temp_df = pd.concat([temp_df, inner], ignore_index=True)
    if temp_df.empty:
        raise RuntimeError("腾讯日 K 返回空")
    if temp_df.shape[1] <= 8:
        raise RuntimeError(f"腾讯日 K 只有 {temp_df.shape[1]} 个字段")
    temp_df = temp_df.iloc[:, [0, 1, 2, 3, 4, 5, 7, 8]]
    temp_df.columns = ["date", "open", "close", "high", "low", "volume", "turnover", "amount"]
    temp_df["date"] = pd.to_datetime(temp_df["date"], errors="coerce").dt.date
    for c in ["open", "close", "high", "low", "volume", "turnover", "amount"]:
        temp_df[c] = pd.to_numeric(temp_df[c], errors="coerce")
    temp_df["volume"] = temp_df["volume"] * (1 if sym.startswith(("sh688", "sh689")) else 100)
    temp_df["turnover"] = temp_df["turnover"] / 100
    temp_df["amount"] = temp_df["amount"] * 10000
    temp_df = temp_df.drop_duplicates(ignore_index=True)
    temp_df = temp_df[temp_df["date"] >= dt_start.date()]
    temp_df = temp_df[temp_df["date"] <= dt_end.date()]
    return temp_df.reset_index(drop=True)


def _fetch_tx_index_full(sym: str, start_date: str = "") -> pd.DataFrame:
    """原始口径：akshare.index_zh_daily_tx（支持 start_date 以只取近期年份）。给定 start_date 时先走等价的直连解析，失败再回退 akshare。"""
    if start_date:
        try:
            return _fetch_tx_index_range_direct(sym, start_date)
        except Exception as e:  # noqa: BLE001
            logger.warning("[index] %s 腾讯直连解析失败(%s)，回退 akshare", sym, e)
        import akshare as ak

        return ak.index_zh_daily_tx(symbol=sym, start_date=start_date)
    import akshare as ak

    return ak.index_zh_daily_tx(symbol=sym)


# --------------------------------------------------------------------------------------
# 交易日 / 缓存新鲜度判断
# --------------------------------------------------------------------------------------
def _parse_quote_time(s: str) -> Optional[dt.datetime]:
    s = str(s or "").strip()
    for fmt in ("%Y%m%d%H%M%S", "%Y/%m/%d %H:%M:%S", "%Y-%m-%d %H:%M:%S"):
        try:
            return dt.datetime.strptime(s, fmt)
        except ValueError:
            continue
    return None


_latest_bar_cache: Optional[Tuple[Optional[str], Optional[dt.datetime]]] = None


def latest_market_bar(use_cache: bool = True) -> Tuple[Optional[str], Optional[dt.datetime]]:
    """
    通过一次批量快照请求获取最近一根日 K 所属交易日及其行情时间戳（进程内缓存，指数与 ETF 刷新共用）。
    返回 (YYYY-MM-DD 或 None, 行情时间或 None)。
    """
    global _latest_bar_cache
    if use_cache and _latest_bar_cache is not None:
        return _latest_bar_cache
    try:
        quotes = fetch_spot_quotes_qq(["sh000001", "sh000300"])
    except Exception as e:
        logger.warning("获取最新交易日失败: %s", e)
        quotes = {}
    best_date, best_ts = None, None
    for q in quotes.values():
        ts = _parse_quote_time(q.get("update_time", ""))
        if ts is None:
            continue
        d = ts.strftime("%Y-%m-%d")
        if best_date is None or d > best_date:
            best_date, best_ts = d, ts
    _latest_bar_cache = (best_date, best_ts)
    return _latest_bar_cache


def latest_possible_completed_session(now: Optional[dt.datetime] = None) -> str:
    """
    不访问网络，按日历给出“最近一个可能已收盘的交易日”的上界（忽略法定节假日，故只会偏晚、不会偏早）：
    - 工作日 15:05 之后：当天；
    - 其他时间：今天之前最近的一个工作日。
    若本地缓存末日 >= 该日期，则缓存必定已覆盖真实的最新交易日。
    """
    now = now or dt.datetime.now()
    d = now.date()
    if d.weekday() < 5 and now.time() >= dt.time(15, 5):
        return d.isoformat()
    d -= dt.timedelta(days=1)
    while d.weekday() >= 5:
        d -= dt.timedelta(days=1)
    return d.isoformat()


def _cache_written_after_close(cache_file: Path, last_date: str) -> bool:
    try:
        mtime = dt.datetime.fromtimestamp(cache_file.stat().st_mtime)
    except OSError:
        return False
    return mtime >= dt.datetime.strptime(last_date, "%Y-%m-%d") + dt.timedelta(hours=15, minutes=5)


def _cache_final_after_close(cache_file: Path, last_date: str, bar_ts: Optional[dt.datetime]) -> bool:
    """缓存最后一日的数据是否为收盘后写入的最终值。"""
    try:
        mtime = dt.datetime.fromtimestamp(cache_file.stat().st_mtime)
    except OSError:
        return False
    close_dt = dt.datetime.strptime(last_date, "%Y-%m-%d") + dt.timedelta(hours=15, minutes=5)
    if mtime < close_dt:
        return False
    if bar_ts is not None and bar_ts.strftime("%Y-%m-%d") == last_date and bar_ts.time() < dt.time(15, 0):
        return False
    return True


_ISO_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def _normalize_dates(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    col = df["date"]
    # 本地缓存写出的日期已是 YYYY-MM-DD 字符串，此时无需再经 to_datetime 解析，结果相同
    if (
        len(col) > 0
        and (col.dtype == object or isinstance(col.dtype, pd.StringDtype))
        and all(isinstance(v, str) and _ISO_DATE_RE.fullmatch(v) for v in col.to_numpy())
    ):
        if col.dtype == object:
            df["date"] = col.astype(str)
        return df
    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    return df


def _gap_days(latest: Optional[str], last: str) -> Optional[int]:
    if latest is None:
        return None
    try:
        return (dt.date.fromisoformat(latest) - dt.date.fromisoformat(last)).days
    except ValueError:
        return None


def merge_incremental(old: pd.DataFrame, new: pd.DataFrame, keys: List[str], replace_overlap: bool = True) -> pd.DataFrame:
    """
    增量合并缓存与新抓取数据，并按 keys 去重：
    - replace_overlap=True ：重叠键以新数据为准（用于同一数据源的增量刷新）；
    - replace_overlap=False：只追加旧缓存中不存在的键，已有行保持原值。
    返回按 keys 排序的结果。
    """
    if new is None or new.empty:
        return old.sort_values(keys).reset_index(drop=True) if old is not None and not old.empty else old
    if old is None or old.empty:
        merged = new.copy()
    elif replace_overlap:
        merged = pd.concat([old, new], ignore_index=True).drop_duplicates(keys, keep="last")
    else:
        old_keys = set(map(tuple, old[keys].astype(str).to_numpy().tolist()))
        mask = [tuple(k) not in old_keys for k in new[keys].astype(str).to_numpy().tolist()]
        merged = pd.concat([old, new[mask]], ignore_index=True).drop_duplicates(keys, keep="last")
    return merged.sort_values(keys).reset_index(drop=True)


# --------------------------------------------------------------------------------------
# 指数日线
# --------------------------------------------------------------------------------------
def _read_index_cache(sym: str) -> Optional[pd.DataFrame]:
    cache_file = DATA_DIR / f"index_{sym}.csv"
    if not cache_file.exists():
        return None
    return _normalize_dates(pd.read_csv(cache_file))


def _clean_index(df: pd.DataFrame) -> pd.DataFrame:
    df = _normalize_dates(df)
    return df[df["date"] >= HISTORY_START].sort_values("date").drop_duplicates("date").reset_index(drop=True)


def fetch_index_history(force_refresh: bool = False, full_refresh: bool = False) -> Dict[str, pd.DataFrame]:
    """
    获取 6 大市场基准与风格代理指数日线数据（带本地 CSV 缓存）。
    - 默认：直接读缓存（缺失时下载）；
    - force_refresh=True：智能刷新（缓存已是最新则短路；否则补齐缺口）；
    - full_refresh=True ：忽略缓存，用原始数据源整体重建。
    """
    result: Dict[str, pd.DataFrame] = {}
    cached: Dict[str, Optional[pd.DataFrame]] = {sym: _read_index_cache(sym) for sym in MARKET_INDICES}
    latest: Optional[str] = None

    todo: List[str] = []
    incr_tx: List[str] = []
    if full_refresh:
        todo = list(MARKET_INDICES)
    elif not force_refresh:
        for s in MARKET_INDICES:
            if cached[s] is None:
                todo.append(s)
            else:
                result[s] = cached[s]
    else:
        # 先按日历上界做无网络判断：所有指数缓存都已覆盖“最近可能已收盘交易日”且为收盘后写入时，直接返回
        bound = latest_possible_completed_session()
        if all(
            cached[s] is not None and not cached[s].empty
            and str(cached[s]["date"].iloc[-1]) >= bound
            and _cache_written_after_close(DATA_DIR / f"index_{s}.csv", str(cached[s]["date"].iloc[-1]))
            for s in MARKET_INDICES
        ):
            logger.info("[index] 缓存末日已覆盖最近可能交易日 %s（日历判断），跳过快照与下载", bound)
            return {s: cached[s] for s in MARKET_INDICES}
        latest, bar_ts = latest_market_bar()
        for s in MARKET_INDICES:
            c = cached[s]
            if c is None or c.empty:
                todo.append(s)
                continue
            last = str(c["date"].iloc[-1])
            if latest is not None and last >= latest and _cache_final_after_close(DATA_DIR / f"index_{s}.csv", last, bar_ts):
                result[s] = c
                continue
            gap = _gap_days(latest, last)
            if MARKET_INDICES[s]["source"] == "tx" and gap is not None and gap <= INCREMENTAL_MAX_GAP_DAYS:
                incr_tx.append(s)
            else:
                todo.append(s)
        if not todo and not incr_tx:
            logger.info("[index] 缓存已覆盖最新交易日 %s，跳过下载", latest)
            return result

    # 中证全指（腾讯源，逐年翻页很慢）：按缓存末日之前 10 天起增量获取，重叠日期以新数据为准
    # 腾讯增量请求与随后的新浪指数报文下载互不依赖，放到后台线程同时进行；处理顺序与结果不变
    tx_starts = {
        s: (dt.date.fromisoformat(str(cached[s]["date"].iloc[-1])) - dt.timedelta(days=10)).strftime("%Y%m%d")
        for s in incr_tx
    }
    tx_ex = ThreadPoolExecutor(max_workers=len(incr_tx)) if incr_tx else None
    tx_futs = {s: tx_ex.submit(_fetch_tx_index_full, s, tx_starts[s]) for s in incr_tx} if tx_ex else {}
    sina_todo = [s for s in todo if MARKET_INDICES[s]["source"] == "sina"]
    sina_raw = dict(zip(sina_todo, _parallel_map(
        lambda s: _get(_sina_index_url(s), params={"d": "2020_2_4"}, timeout=(4.0, 15.0)).text, sina_todo)))
    if incr_tx:
        _predecode_etf_prefetch_if_ready()
    for s in incr_tx:
        old = cached[s]
        try:
            new = _clean_index(tx_futs[s].result())
            new = new[[c for c in old.columns if c in new.columns]]
            if new.empty:
                merged = old
            else:
                merged = merge_incremental(old[old["date"] < str(new["date"].iloc[0])], new, ["date"], replace_overlap=True)
                merged = merged[[c for c in old.columns if c in merged.columns]]
            if not merged.equals(old):
                atomic_write_csv(DATA_DIR / f"index_{s}.csv", merged)
                print(f"[index] {s} ({MARKET_INDICES[s]['name']}): 增量刷新 {len(old)} -> {len(merged)} rows, ~ {merged['date'].iloc[-1]}")
            result[s] = merged
        except Exception as e:
            logger.warning("[index] %s 增量获取失败(%s)，回退全量", s, e)
            todo.append(s)
    if tx_ex is not None:
        tx_ex.shutdown(wait=True)

    # 全量：新浪源并行下载报文、主线程串行解码；腾讯源逐个
    sina_todo = [s for s in todo if MARKET_INDICES[s]["source"] == "sina"]
    raw = sina_raw if not any(s not in sina_raw for s in sina_todo) else dict(zip(sina_todo, _parallel_map(
        lambda s: _get(_sina_index_url(s), params={"d": "2020_2_4"}, timeout=(4.0, 15.0)).text, sina_todo)))
    for s in todo:
        old = cached[s]
        try:
            if s in raw and not isinstance(raw[s], Exception):
                df = _clean_index(_sina_kline_frame(raw[s]))
            elif MARKET_INDICES[s]["source"] == "sina":
                df = _clean_index(_fetch_sina_index_full(s))
            else:
                df = _clean_index(_fetch_tx_index_full(s))
            if df.empty:
                raise RuntimeError("返回空数据")
        except Exception as e:
            if old is None:
                raise RuntimeError(f"指数 {s} 无缓存且下载失败: {e}") from e
            logger.warning("[index] %s 刷新失败(%s)，沿用本地缓存", s, e)
            result[s] = old
            continue
        atomic_write_csv(DATA_DIR / f"index_{s}.csv", df)
        result[s] = df
        print(f"[index] {s} ({MARKET_INDICES[s]['name']}): {len(df)} rows, {df['date'].iloc[0]} ~ {df['date'].iloc[-1]}")
    return result


# --------------------------------------------------------------------------------------
# ETF 日线
# --------------------------------------------------------------------------------------
_etf_prefetch: Optional[Tuple[ThreadPoolExecutor, Dict[str, object]]] = None


def start_etf_price_prefetch() -> None:
    """
    在刷新指数日线的同时，后台预先下载 10 只 ETF 的新浪日线原始报文（只做 HTTP，不解码）。
    仅当 ETF 缓存按日历判断可能落后时才启动；若最终无需下载，结果直接丢弃，不影响任何输出。
    """
    global _etf_prefetch
    if _etf_prefetch is not None:
        return
    cache_file = DATA_DIR / "etf_prices_daily.csv"
    if not cache_file.exists():
        return
    try:
        cached = pd.read_csv(cache_file, dtype={"code": str}, usecols=["date", "code"])
        cached["code"] = cached["code"].str.zfill(6)
        last_by_code = cached.groupby("code")["date"].max()
        bound = latest_possible_completed_session()
        if (
            all(it["code"] in last_by_code.index and str(last_by_code[it["code"]]) >= bound for it in CORE_ETFS)
            and _cache_written_after_close(cache_file, str(cached["date"].max()))
        ):
            return
    except Exception as e:  # noqa: BLE001
        logger.debug("ETF 预取判断失败，跳过预取: %s", e)
        return
    syms = [it["sina"] for it in CORE_ETFS]
    ex = ThreadPoolExecutor(max_workers=min(MAX_WORKERS, len(syms)))
    futs = {sym: ex.submit(_get, _sina_etf_url(sym), timeout=(4.0, 15.0)) for sym in syms}
    _etf_prefetch = (ex, futs)


def _take_etf_prefetch() -> Optional[Dict[str, object]]:
    global _etf_prefetch
    if _etf_prefetch is None:
        return None
    ex, futs = _etf_prefetch
    _etf_prefetch = None
    raw: Dict[str, object] = {}
    for sym, fut in futs.items():
        try:
            raw[sym] = fut.result().text
        except Exception as e:  # noqa: BLE001
            raw[sym] = e
    ex.shutdown(wait=False)
    return raw


def shutdown_etf_price_prefetch() -> None:
    """释放已启动但未被 _download_etf_full_all 取用的预取线程池（其工作线程非守护线程，否则进程无法退出）。"""
    global _etf_prefetch
    if _etf_prefetch is None:
        return
    ex, futs = _etf_prefetch
    _etf_prefetch = None
    for fut in futs.values():
        fut.cancel()
    ex.shutdown(wait=True, cancel_futures=True)


_etf_predecoded: Optional[pd.DataFrame] = None
_etf_predecoded_msgs: List[str] = []


def _predecode_etf_prefetch_if_ready() -> None:
    """
    若后台预取的 ETF 日线报文已全部返回，就在主线程等待腾讯指数请求期间提前解码，
    把原本串行的解码时间隐藏在网络等待里。只在指数确实需要下载时调用；解码顺序与逐只解码相同，结果不变。
    """
    global _etf_predecoded
    if _etf_prefetch is None or _etf_predecoded is not None:
        return
    if not all(f.done() for f in _etf_prefetch[1].values()):
        return
    try:
        _etf_predecoded = _decode_etf_raw(_take_etf_prefetch(), emit=False)
    except Exception as e:  # noqa: BLE001
        logger.debug("提前解码 ETF 日线失败，稍后按原流程下载: %s", e)
        _etf_predecoded = None


def _download_etf_full_all() -> pd.DataFrame:
    global _etf_predecoded
    if _etf_predecoded is not None:
        out, _etf_predecoded = _etf_predecoded, None
        for msg in _etf_predecoded_msgs:
            print(msg)
        _etf_predecoded_msgs.clear()
        return out
    syms = [it["sina"] for it in CORE_ETFS]
    raw = _take_etf_prefetch()
    if raw is None:
        raw = dict(zip(syms, _parallel_map(lambda sym: _get(_sina_etf_url(sym), timeout=(4.0, 15.0)).text, syms)))
    return _decode_etf_raw(raw)


def _decode_etf_raw(raw: Dict[str, object], emit: bool = True) -> pd.DataFrame:
    frames = []
    msgs: List[str] = []
    for item in CORE_ETFS:
        code, sym = item["code"], item["sina"]
        df = None
        if sym in raw and not isinstance(raw[sym], Exception):
            try:
                df = _sina_kline_frame(raw[sym])
            except Exception as e:
                logger.warning("[etf_price] %s 解码失败(%s)", sym, e)
        if df is None:
            df = _fetch_sina_etf_full(sym)
        df = _normalize_dates(df)
        df = df[df["date"] >= HISTORY_START].sort_values("date").drop_duplicates("date")
        df["code"] = code
        frames.append(df[PRICE_COLS])
        msgs.append(f"[etf_price] {code} ({item['name']}): {len(df)} rows, {df['date'].iloc[0]} ~ {df['date'].iloc[-1]}")
    if emit:
        for msg in msgs:
            print(msg)
    else:
        _etf_predecoded_msgs[:] = msgs
    return pd.concat(frames, ignore_index=True)


def _coerce_price_dtypes(df: pd.DataFrame, like: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for c in ["open", "high", "low", "close"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    for c in ["volume", "amount"]:
        if c in like.columns and pd.api.types.is_integer_dtype(like[c]):
            df[c] = pd.to_numeric(df[c], errors="coerce").round().astype("int64")
    df["code"] = df["code"].astype(str).str.zfill(6)
    return df


def _order_prices_like_cache(df: pd.DataFrame) -> pd.DataFrame:
    order = {it["code"]: i for i, it in enumerate(CORE_ETFS)}
    df = df.assign(_o=df["code"].map(lambda c: order.get(c, 99)))
    return df.sort_values(["_o", "date"], kind="mergesort").drop(columns="_o").reset_index(drop=True)


def fetch_etf_price_history(force_refresh: bool = False, full_refresh: bool = False) -> pd.DataFrame:
    """获取 10 只核心 ETF 的日线行情（收盘价、成交量、成交额），带缓存与智能增量刷新。"""
    cache_file = DATA_DIR / "etf_prices_daily.csv"
    cached = None
    if cache_file.exists():
        cached = pd.read_csv(cache_file, dtype={"code": str})
        cached["code"] = cached["code"].str.zfill(6)
        cached = _normalize_dates(cached)

    if cached is None or full_refresh:
        out = _download_etf_full_all()
        atomic_write_csv(cache_file, out)
        return out
    if not force_refresh:
        return cached

    last_by_code = cached.groupby("code")["date"].max()
    all_codes = [it["code"] for it in CORE_ETFS]
    bound = latest_possible_completed_session()
    if (
        all(c in last_by_code.index and str(last_by_code[c]) >= bound for c in all_codes)
        and _cache_written_after_close(cache_file, str(cached["date"].max()))
    ):
        logger.info("[etf_price] 缓存末日已覆盖最近可能交易日 %s（日历判断），跳过快照与下载", bound)
        return cached

    latest, bar_ts = latest_market_bar()
    up_to_date = (
        latest is not None
        and all(c in last_by_code.index and str(last_by_code[c]) >= latest for c in all_codes)
        and _cache_final_after_close(cache_file, str(cached["date"].max()), bar_ts)
    )
    if up_to_date:
        logger.info("[etf_price] 缓存已覆盖最新交易日 %s，跳过下载", latest)
        return cached

    # 新浪 ETF 日线接口不支持按日期区间查询，但单只全量下载约 0.8 秒；并行下载原始报文、
    # 主线程串行解码，结果与原逐只 akshare 下载逐位一致（腾讯近期日 K 的成交量按“手”取整、
    # 成交额按万元保留 2 位小数，与新浪存在舍入差，故不用于写入缓存）。
    out = _download_etf_full_all()
    atomic_write_csv(cache_file, out)
    return out


# --------------------------------------------------------------------------------------
# 交易所 ETF 份额
# --------------------------------------------------------------------------------------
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
            r = session.get(url, params=params, timeout=(4.0, 15.0))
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
    import akshare as ak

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
    max_workers: int = MAX_WORKERS,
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
        _load_requests()
        session = requests.Session()
        session.headers.update({"Referer": "http://www.sse.com.cn/", "User-Agent": HEADERS["User-Agent"]})
        adapter = HTTPAdapter(pool_connections=max_workers, pool_maxsize=max_workers)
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
        atomic_write_csv(cache_file, merged)
        return merged

    return existing.sort_values(["date", "code"])


# --------------------------------------------------------------------------------------
# 盘中分时与快照
# --------------------------------------------------------------------------------------
def _parse_minute_payload(payload: dict, sina_symbol: str) -> pd.DataFrame:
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


def fetch_intraday_minute_qq(sina_symbol: str) -> pd.DataFrame:
    """
    从腾讯免费分时接口拉取最新交易日的 1 分钟级分时成交数据。
    返回列: time(HHMM), price, cum_vol_hand, cum_amount, min_amount
    """
    url = f"https://web.ifzq.gtimg.cn/appstock/app/minute/query?code={sina_symbol}"
    r = _get(url)
    return _parse_minute_payload(r.json(), sina_symbol)


def _fetch_minute_sina(sina_symbol: str) -> pd.DataFrame:
    """
    备用源：新浪 1 分钟 K 线（最近 300 根，覆盖最近交易日）。
    输出与腾讯分时一致的列；min_amount 为该分钟成交额。
    """
    url = "https://quotes.sina.cn/cn/api/jsonp_v2.php/x/CN_MarketDataService.getKLineData"
    text = _get(url, params={"symbol": sina_symbol, "scale": "1", "ma": "no", "datalen": "300"},
                headers={"Referer": "https://finance.sina.com.cn"}).text
    body = text[text.find("(") + 1: text.rfind(")")]
    rows = json.loads(body) if body.strip() else []
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    df["dt"] = pd.to_datetime(df["day"])
    last_day = df["dt"].dt.date.max()
    df = df[df["dt"].dt.date == last_day].sort_values("dt")
    out = pd.DataFrame({
        "trade_date": df["dt"].dt.strftime("%Y%m%d"),
        "time": df["dt"].dt.strftime("%H%M"),
        "price": pd.to_numeric(df["close"], errors="coerce"),
        "cum_vol_hand": pd.to_numeric(df["volume"], errors="coerce").cumsum() / 100.0,
    })
    if "amount" in df.columns:
        amt = pd.to_numeric(df["amount"], errors="coerce").fillna(0.0)
    else:
        amt = pd.to_numeric(df["volume"], errors="coerce").fillna(0.0) * out["price"].fillna(0.0)
    out["min_amount"] = amt.values
    out["cum_amount"] = amt.cumsum().values
    return out.reset_index(drop=True)[["trade_date", "time", "price", "cum_vol_hand", "cum_amount", "min_amount"]]


def fetch_intraday_minutes(sina_symbols: List[str], max_workers: int = MAX_WORKERS) -> Dict[str, pd.DataFrame]:
    """
    并行拉取多只标的的分时数据（共享连接池）。腾讯分时失败或为空时自动回退新浪 1 分钟 K 线。
    返回 {symbol: DataFrame}；两个源都失败的标的不出现在结果中。
    """
    def one(sym: str) -> pd.DataFrame:
        try:
            df = fetch_intraday_minute_qq(sym)
            if df is not None and not df.empty:
                return df
            raise RuntimeError("腾讯分时返回空")
        except Exception as e:
            logger.warning("[intraday] %s 腾讯分时失败(%s)，尝试新浪备用源", sym, e)
            return _fetch_minute_sina(sym)

    syms = list(sina_symbols)
    res = _parallel_map(one, syms, max_workers=max_workers)
    out: Dict[str, pd.DataFrame] = {}
    for sym, val in zip(syms, res):
        if isinstance(val, Exception):
            print(f"[intraday_warn] {sym} 分时拉取失败: {val}")
        elif val is not None and not val.empty:
            out[sym] = val
    return out


def _parse_qq_quotes(text: str) -> Dict[str, dict]:
    out = {}
    for line in text.strip().splitlines():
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


def _fetch_spot_quotes_sina(sina_symbols: List[str]) -> Dict[str, dict]:
    """备用快照源：新浪 hq.sinajs.cn 批量行情。"""
    url = "https://hq.sinajs.cn/list=" + ",".join(sina_symbols)
    r = _get(url, headers={"Referer": "https://finance.sina.com.cn"})
    r.encoding = "gbk"
    out = {}
    for line in r.text.strip().splitlines():
        if "=" not in line:
            continue
        lhs, rhs = line.split("=", 1)
        sym = lhs.replace("var hq_str_", "").strip()
        p = rhs.strip().strip('";').split(",")
        if len(p) < 32:
            continue
        try:
            prev_close = float(p[2] or 0)
            price = float(p[3] or 0)
            pct = (price / prev_close - 1) * 100 if prev_close else 0.0
            out[sym] = {
                "symbol": sym,
                "name": p[0],
                "price": price,
                "prev_close": prev_close,
                "pct_chg": pct,
                "amount_yuan": float(p[9] or 0),
                "update_time": f"{p[30]} {p[31]}",
            }
        except ValueError:
            continue
    return out


def fetch_spot_quotes_qq(sina_symbols: List[str]) -> Dict[str, dict]:
    """从腾讯免费行情接口批量获取最新快照（现价、昨收、涨跌幅、成交额）；失败时回退新浪批量行情。"""
    try:
        url = "https://qt.gtimg.cn/q=" + ",".join(sina_symbols)
        r = _get(url)
        r.encoding = "gbk"
        out = _parse_qq_quotes(r.text)
        if out:
            return out
        raise RuntimeError("腾讯快照返回空")
    except Exception as e:
        logger.warning("腾讯快照失败(%s)，回退新浪批量行情", e)
        return _fetch_spot_quotes_sina(sina_symbols)
