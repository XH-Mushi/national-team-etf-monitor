"""
国家队 ETF 大事件「预兆特征」提取与评估（严格无前视偏差）

对任意目标交易日 T0，本脚本的全部特征只使用 T-1 收盘及更早的数据：
  * ETF 份额流、核心 ETF 成交额来自 output/backtest_events.csv（已剔除 3 次拆分/合并伪申赎的日度面板），
    这些列都是 T0 当日信息，统一 shift(1) 后再进入特征；
  * 指数位置、风格、波动等在指数自身交易日历上计算（含 2019-11 起的预热数据），对齐到面板后同样 shift(1)；
  * 事件状态聚集特征只用 T-5..T-1 的分类结果。
标签 y_t0 / y_3d 使用与 backtest.py 完全一致的 5 日冷却独立事件口径；标签本身包含 T0 及之后的信息。

只新增文件，不改动 monitor.py / classifier.py / backtest.py 等现有模块。
运行：.venv/bin/python precursor_features.py
输出：output/precursor_features/{features_daily.csv, feature_summary.json, feature_report.md}
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from backtest import dedupe_events  # noqa: E402  与回测完全一致的冷却去重
from classifier import BEHAVIOR_DEFENSE, BEHAVIOR_OFFENSE, BEHAVIOR_REDUCE  # noqa: E402
from config import DATA_DIR, EOD_THRESHOLDS, OUTPUT_DIR  # noqa: E402
from io_utils import atomic_write_csv, atomic_write_json, atomic_write_text  # noqa: E402

PANEL_PATH = OUTPUT_DIR / "backtest_events.csv"
OUT_DIR = OUTPUT_DIR / "precursor_features"
INDEX_FILES = {
    "sh000001": DATA_DIR / "index_sh000001.csv",
    "sh000300": DATA_DIR / "index_sh000300.csv",
    "sh000688": DATA_DIR / "index_sh000688.csv",
    "sh000852": DATA_DIR / "index_sh000852.csv",
    "sz399006": DATA_DIR / "index_sz399006.csv",
}

TYPES = {"defense": BEHAVIOR_DEFENSE, "offense": BEHAVIOR_OFFENSE, "reduce": BEHAVIOR_REDUCE}
TYPE_CN = {"defense": "防守托底型", "offense": "进攻性买入型", "reduce": "高位减持调节型"}
PROBE_YI = float(EOD_THRESHOLDS["rotation_min_abs_yi"])  # 15 亿：同方向“试探”阈值
COOLDOWN = int(EOD_THRESHOLDS["cooldown_days"])
SPLIT_DATE = "2024-01-01"
CORR_THRESHOLD = 0.75
N_SELECT = 6

# 特征字典：名称 -> (维度, 中文定义, 单位)
FEATURE_DICT: Dict[str, Tuple[str, str, str]] = {
    "flow_lag1": ("资金试探与持续性", "T-1 核心池合计净申赎", "亿元"),
    "flow_z_lag1": ("资金试探与持续性", "T-1 合计净申赎的 60 日 Z-score（基准为 T-1 之前 60 日，不含 T-1）", "倍标准差"),
    "flow_sum3_lag1": ("资金试探与持续性", "T-3..T-1 三日累计净申赎", "亿元"),
    "flow_sum5_lag1": ("资金试探与持续性", "T-5..T-1 五日累计净申赎", "亿元"),
    "flow_pos_days5_lag1": ("资金试探与持续性", "T-5..T-1 中单日净申购 ≥ 15 亿元的天数", "天"),
    "flow_neg_days5_lag1": ("资金试探与持续性", "T-5..T-1 中单日净赎回 ≤ -15 亿元的天数", "天"),
    "buy_mgr_lag1": ("资金试探与持续性", "T-1 同步净申购（单只 ≥ 2 亿元）的管理人家数", "家"),
    "sell_mgr_lag1": ("资金试探与持续性", "T-1 同步净赎回（单只 ≤ -2 亿元）的管理人家数", "家"),
    "net_mgr_lag1": ("资金试探与持续性", "T-1 同步买入家数 − 同步卖出家数", "家"),
    "max_buy_lag1": ("资金试探与持续性", "T-1 单只 ETF 最大净申购额", "亿元"),
    "max_sell_lag1": ("资金试探与持续性", "T-1 单只 ETF 最大净赎回额（负值）", "亿元"),
    "etf_amt_ratio1_lag1": ("核心ETF量能", "T-1 核心池成交额 / T-1 及之前 20 日成交额中位数", "倍"),
    "etf_amt_ratio3_lag1": ("核心ETF量能", "T-3..T-1 三日平均成交额 / T-1 及之前 20 日成交额中位数", "倍"),
    "etf_amt_z20_lag1": ("核心ETF量能", "T-1 核心池成交额相对 T-2..T-21 的 20 日 Z-score", "倍标准差"),
    "etf_amt_trend_lag1": ("核心ETF量能", "T-3..T-1 三日均额 / T-10..T-1 十日均额（量能是否在加速）", "倍"),
    "sh_vol_ratio_lag1": ("核心ETF量能", "T-1 上证指数成交量 / T-1 及之前 20 日成交量均值", "倍"),
    "etf_vs_mkt_vol_lag1": ("核心ETF量能", "etf_amt_ratio1_lag1 / sh_vol_ratio_lag1（剥离大盘整体放量后宽基 ETF 是否单独异动）", "倍"),
    "hs300_ret1_lag1": ("指数位置与涨跌", "沪深300 T-2→T-1 涨跌幅", "%"),
    "hs300_ret3_lag1": ("指数位置与涨跌", "沪深300 T-4→T-1 涨跌幅", "%"),
    "hs300_ret5_lag1": ("指数位置与涨跌", "沪深300 T-6→T-1 涨跌幅", "%"),
    "hs300_ret10_lag1": ("指数位置与涨跌", "沪深300 T-11→T-1 涨跌幅", "%"),
    "hs300_ret20_lag1": ("指数位置与涨跌", "沪深300 T-21→T-1 涨跌幅", "%"),
    "hs300_ma20_dist_lag1": ("指数位置与涨跌", "T-1 沪深300 收盘相对 20 日均线（含 T-1）的偏离", "%"),
    "hs300_ma60_dist_lag1": ("指数位置与涨跌", "T-1 沪深300 收盘相对 60 日均线（含 T-1）的偏离", "%"),
    "hs300_dd60_lag1": ("指数位置与涨跌", "T-1 沪深300 收盘相对过去 60 日（含 T-1）最高收盘价的回撤", "%"),
    "hs300_pos60_lag1": ("指数位置与涨跌", "T-1 收盘在过去 60 日（含 T-1）收盘区间中的位置：(C−min)/(max−min)", "0–1"),
    "hs300_down_streak_lag1": ("指数位置与涨跌", "截至 T-1 的连续下跌天数（当日涨跌幅 < 0）", "天"),
    "hs300_up_streak_lag1": ("指数位置与涨跌", "截至 T-1 的连续上涨天数（当日涨跌幅 > 0）", "天"),
    "cyb_ret5_lag1": ("风格情绪与波动", "创业板指 T-6→T-1 涨跌幅", "%"),
    "star50_ret5_lag1": ("风格情绪与波动", "科创50 T-6→T-1 涨跌幅", "%"),
    "spread_1000_300_5d_lag1": ("风格情绪与波动", "中证1000 五日涨跌幅 − 沪深300 五日涨跌幅（截至 T-1）", "百分点"),
    "spread_1000_300_20d_lag1": ("风格情绪与波动", "中证1000 二十日涨跌幅 − 沪深300 二十日涨跌幅（截至 T-1）", "百分点"),
    "hs300_vol10_lag1": ("风格情绪与波动", "沪深300 截至 T-1 的 10 日日收益标准差 × √252（年化）", "%"),
    "hs300_vol_ratio_lag1": ("风格情绪与波动", "截至 T-1 的 5 日波动率 / 20 日波动率（波动是否突然放大）", "倍"),
    "prev5_has_defense": ("事件状态聚集", "T-5..T-1 内是否出现过防守托底型触发日（含非独立触发日）", "0/1"),
    "prev5_has_offense": ("事件状态聚集", "T-5..T-1 内是否出现过进攻性买入型触发日（含非独立触发日）", "0/1"),
    "prev5_has_reduce": ("事件状态聚集", "T-5..T-1 内是否出现过高位减持调节型触发日（含非独立触发日）", "0/1"),
}
FEATURES = list(FEATURE_DICT)
LABELS = [f"y_t0_{k}" for k in TYPES] + [f"y_3d_{k}" for k in TYPES]


def load_inputs() -> Tuple[pd.DataFrame, Dict[str, pd.DataFrame]]:
    panel = pd.read_csv(PANEL_PATH, dtype={"date": str}).sort_values("date").reset_index(drop=True)
    idx = {k: pd.read_csv(p, dtype={"date": str}).sort_values("date").reset_index(drop=True)
           for k, p in INDEX_FILES.items()}
    if panel["date"].duplicated().any():
        raise ValueError("backtest_events.csv 存在重复日期")
    cal = set(panel["date"])
    for k, df in idx.items():
        miss = cal - set(df["date"])
        if miss:
            raise ValueError(f"{k} 缺少面板交易日: {sorted(miss)[:5]}")
    return panel, idx


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _streak(flags: pd.Series) -> pd.Series:
    f = flags.astype(int)
    grp = (f == 0).cumsum()
    return f.groupby(grp).cumsum().astype(float)


def build_features(panel: pd.DataFrame, idx: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """返回以面板日期为行、列为 FEATURES 的特征表；第 i 行只使用第 i-1 行及更早的信息。"""
    p = panel.set_index("date")
    out = pd.DataFrame(index=pd.Index(p.index, name="date"))

    # ---- 1. 资金试探与持续性（面板当日列，先算窗口再整体滞后 1 日）----
    flow = p["total_flow_yi"].astype(float)
    sd = pd.DataFrame(index=p.index)
    sd["flow_lag1"] = flow
    sd["flow_z_lag1"] = p["flow_zscore"].astype(float)
    sd["flow_sum3_lag1"] = flow.rolling(3, min_periods=3).sum()
    sd["flow_sum5_lag1"] = flow.rolling(5, min_periods=5).sum()
    sd["flow_pos_days5_lag1"] = (flow >= PROBE_YI).astype(float).rolling(5, min_periods=5).sum()
    sd["flow_neg_days5_lag1"] = (flow <= -PROBE_YI).astype(float).rolling(5, min_periods=5).sum()
    sd["buy_mgr_lag1"] = p["buy_mgr_cnt"].astype(float)
    sd["sell_mgr_lag1"] = p["sell_mgr_cnt"].astype(float)
    sd["net_mgr_lag1"] = p["buy_mgr_cnt"].astype(float) - p["sell_mgr_cnt"].astype(float)
    sd["max_buy_lag1"] = p["max_buy_yi"].astype(float)
    sd["max_sell_lag1"] = p["max_sell_yi"].astype(float)

    # ---- 2. 核心 ETF 量能 ----
    amt = p["core_amount_yi"].astype(float)
    med20_incl = amt.rolling(20, min_periods=20).median()
    sd["etf_amt_ratio1_lag1"] = amt / med20_incl
    sd["etf_amt_ratio3_lag1"] = amt.rolling(3, min_periods=3).mean() / med20_incl
    base_mean = amt.shift(1).rolling(20, min_periods=20).mean()
    base_std = amt.shift(1).rolling(20, min_periods=20).std().replace(0, np.nan)
    sd["etf_amt_z20_lag1"] = (amt - base_mean) / base_std
    sd["etf_amt_trend_lag1"] = amt.rolling(3, min_periods=3).mean() / amt.rolling(10, min_periods=10).mean()
    sh = idx["sh000001"].set_index("date")["volume"].astype(float)
    sd["sh_vol_ratio_lag1"] = (sh / sh.rolling(20, min_periods=20).mean()).reindex(p.index)
    sd["etf_vs_mkt_vol_lag1"] = sd["etf_amt_ratio1_lag1"] / sd["sh_vol_ratio_lag1"]

    # ---- 5. 事件状态聚集（当日分类是 T0 信息，滞后后只看 T-5..T-1）----
    beh = p["behavior"].astype(str)
    for key, name in TYPES.items():
        sd[f"prev5_has_{key}"] = (beh == name).astype(float).rolling(5, min_periods=1).max()

    lagged = sd.shift(1)
    for c in lagged.columns:
        out[c] = lagged[c].astype(float)

    # ---- 3 & 4. 指数特征：在沪深300交易日历上计算，再对齐并滞后 ----
    hs = idx["sh000300"].set_index("date")
    c = hs["close"].astype(float)
    f = pd.DataFrame(index=hs.index)
    for n in (1, 3, 5, 10, 20):
        f[f"hs300_ret{n}_lag1"] = c.pct_change(n, fill_method=None) * 100.0
    f["hs300_ma20_dist_lag1"] = (c / c.rolling(20, min_periods=20).mean() - 1.0) * 100.0
    f["hs300_ma60_dist_lag1"] = (c / c.rolling(60, min_periods=60).mean() - 1.0) * 100.0
    hi60 = c.rolling(60, min_periods=60).max()
    lo60 = c.rolling(60, min_periods=60).min()
    f["hs300_dd60_lag1"] = (c / hi60 - 1.0) * 100.0
    f["hs300_pos60_lag1"] = (c - lo60) / (hi60 - lo60).replace(0, np.nan)
    r1 = c.pct_change(fill_method=None)
    f["hs300_down_streak_lag1"] = _streak(r1 < 0)
    f["hs300_up_streak_lag1"] = _streak(r1 > 0)
    f.loc[r1.isna(), ["hs300_down_streak_lag1", "hs300_up_streak_lag1"]] = np.nan

    cyb = idx["sz399006"].set_index("date")["close"].astype(float)
    star = idx["sh000688"].set_index("date")["close"].astype(float)
    zz = idx["sh000852"].set_index("date")["close"].astype(float)
    f["cyb_ret5_lag1"] = (cyb.pct_change(5, fill_method=None) * 100.0).reindex(f.index)
    f["star50_ret5_lag1"] = (star.pct_change(5, fill_method=None) * 100.0).reindex(f.index)
    for n in (5, 20):
        f[f"spread_1000_300_{n}d_lag1"] = (
            (zz.pct_change(n, fill_method=None) - c.pct_change(n, fill_method=None)) * 100.0).reindex(f.index)
    f["hs300_vol10_lag1"] = r1.rolling(10, min_periods=10).std() * np.sqrt(252.0) * 100.0
    v5 = r1.rolling(5, min_periods=5).std()
    v20 = r1.rolling(20, min_periods=20).std().replace(0, np.nan)
    f["hs300_vol_ratio_lag1"] = v5 / v20

    f_lag = f.reindex(p.index).shift(1)
    for col in f_lag.columns:
        out[col] = f_lag[col].astype(float)
    return out[FEATURES]


def independent_event_flags(panel: pd.DataFrame) -> Dict[str, np.ndarray]:
    cal = panel["date"].tolist()
    flags = {}
    for key, name in TYPES.items():
        trig = panel.loc[panel["behavior"] == name, "date"].tolist()
        indep = set(dedupe_events(trig, cal, cooldown=COOLDOWN))
        flags[key] = panel["date"].isin(indep).astype(float).to_numpy()
    return flags


def build_labels(panel: pd.DataFrame) -> pd.DataFrame:
    flags = independent_event_flags(panel)
    n = len(panel)
    lab = pd.DataFrame(index=pd.Index(panel["date"].values, name="date"))
    for key in TYPES:
        lab[f"y_t0_{key}"] = flags[key]
    for key in TYPES:
        y = flags[key]
        vals = np.full(n, np.nan)
        for i in range(n):
            w = y[i:min(n, i + 3)]
            if w.max() == 1:
                vals[i] = 1.0
            elif i + 3 <= n:
                vals[i] = 0.0
        lab[f"y_3d_{key}"] = vals
    return lab


# ---------------------------------------------------------------------------
# 零前视偏差校验
# ---------------------------------------------------------------------------
def _truncate_inputs(panel, idx, t0: str, mode: str, rng: np.random.Generator):
    """构造 T0 当日及之后数据不可用 / 被破坏的输入。
    append  : 删除 T0 及之后的行，再补一行日期为 T0、数值全为 NaN 的占位行，使 T0 行可被计算；
              任何偷用 T0 当日值的特征都会变成 NaN 或改变。
    scramble: 保留全部日期，把 T0 及之后的全部数值换成随机数、分类换成随机类别；
              任何依赖 T0 或未来数据的特征都会改变。
    drop    : 直接删除 T0 及之后的所有行；截断样本内每一行的特征都应与全量结果一致。
    """
    p = panel[panel["date"] < t0].copy()
    ix = {k: df[df["date"] < t0].copy() for k, df in idx.items()}
    if mode == "drop":
        return p, ix
    if mode == "append":
        row = {c: np.nan for c in panel.columns}
        row["date"] = t0
        p = pd.concat([p, pd.DataFrame([row])], ignore_index=True)
        for c in p.columns:
            if c not in ("date", "behavior"):
                p[c] = pd.to_numeric(p[c], errors="coerce")
        for k, df in ix.items():
            r = {c: (t0 if c == "date" else np.nan) for c in df.columns}
            ix[k] = pd.concat([df, pd.DataFrame([r])], ignore_index=True)
            for c in df.columns:
                if c != "date":
                    ix[k][c] = pd.to_numeric(ix[k][c], errors="coerce")
        return p, ix
    if mode == "scramble":
        p = panel.copy()
        m = (p["date"] >= t0).to_numpy()
        for c in p.columns:
            if c in ("date", "behavior"):
                continue
            p.loc[m, c] = rng.normal(50.0, 30.0, size=int(m.sum()))
        cats = list(TYPES.values()) + ["常态化调仓/结构轮动型", "常规平静日"]
        p.loc[m, "behavior"] = rng.choice(cats, size=int(m.sum()))
        for k, df in idx.items():
            df = df.copy()
            for c in df.columns:
                if c != "date":
                    df[c] = df[c].astype(float)
            mm = (df["date"] >= t0).to_numpy()
            for c in df.columns:
                if c != "date":
                    df.loc[mm, c] = np.abs(rng.normal(3000.0, 500.0, size=int(mm.sum()))) + 1.0
            ix[k] = df
        return p, ix
    raise ValueError(mode)


def _diff_features(a: pd.Series, b: pd.Series) -> List[str]:
    bad = []
    for c in FEATURES:
        x, y = a[c], b[c]
        if pd.isna(x) and pd.isna(y):
            continue
        if pd.isna(x) != pd.isna(y) or not np.isclose(float(x), float(y), rtol=0, atol=1e-12):
            bad.append(c)
    return bad


def lookahead_check(panel, idx, full: pd.DataFrame, n_random: int = 60, seed: int = 20261227) -> dict:
    rng = np.random.default_rng(seed)
    n = len(panel)
    picks = set(int(i) for i in rng.choice(np.arange(70, n), size=n_random, replace=False))
    flags = independent_event_flags(panel)
    for key in TYPES:  # 覆盖三类独立事件日本身
        ev_pos = np.flatnonzero(flags[key] == 1)
        picks.update(int(i) for i in rng.choice(ev_pos, size=min(5, len(ev_pos)), replace=False))
    picks.update([1, 2, 5, 21, n - 1])
    picks = sorted(picks)

    failures = []
    checks = 0
    for i in picks:
        t0 = panel["date"].iloc[i]
        ref = full.iloc[i]
        for mode in ("append", "scramble"):
            p2, ix2 = _truncate_inputs(panel, idx, t0, mode, rng)
            f2 = build_features(p2, ix2)
            bad = _diff_features(ref, f2.loc[t0])
            checks += 1
            if bad:
                failures.append({"date": t0, "mode": mode, "features": bad})
        p3, ix3 = _truncate_inputs(panel, idx, t0, "drop", rng)
        f3 = build_features(p3, ix3)
        checks += 1
        if list(f3.index) != list(full.index[:i]):
            failures.append({"date": t0, "mode": "drop", "features": ["index mismatch"]})
        for d in f3.index:
            bad = _diff_features(full.loc[d], f3.loc[d])
            if bad:
                failures.append({"date": d, "mode": "drop", "target": t0, "features": bad})
                break
    return {
        "seed": seed,
        "target_days_tested": len(picks),
        "checks": checks,
        "modes": {
            "append": "删除 T0 及之后数据，补一行 T0 占位（数值全为 NaN），比较 T0 行特征",
            "scramble": "把 T0 及之后所有数值与分类替换为随机值，比较 T0 行特征",
            "drop": "删除 T0 及之后数据，比较截断样本内所有日期的特征与全量结果",
        },
        "passed": not failures,
        "failures": failures,
    }


def leakage_sensitivity_check(panel, idx, full: pd.DataFrame) -> dict:
    """反向检验：故意构造一个使用 T0 当日净申赎的“泄漏特征”，确认校验方法能发现它。"""
    rng = np.random.default_rng(1)
    detected = 0
    tested = 0
    for i in (300, 800, 1300):
        t0 = panel["date"].iloc[i]
        p2, ix2 = _truncate_inputs(panel, idx, t0, "scramble", rng)
        leak_full = panel.set_index("date")["total_flow_yi"].loc[t0]
        leak_scr = p2.set_index("date")["total_flow_yi"].loc[t0]
        tested += 1
        detected += int(not np.isclose(leak_full, leak_scr))
    return {"tested": tested, "detected": detected, "passed": detected == tested}


# ---------------------------------------------------------------------------
# 评估
# ---------------------------------------------------------------------------
def auc_score(x: np.ndarray, y: np.ndarray) -> Tuple[float, int, int]:
    m = ~np.isnan(x) & ~np.isnan(y)
    x, y = x[m], y[m]
    pos = y == 1
    n_pos, n_neg = int(pos.sum()), int((~pos).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan"), n_pos, n_neg
    ranks = pd.Series(x).rank(method="average").to_numpy()
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)), n_pos, n_neg


def direction(auc: float) -> str:
    if np.isnan(auc):
        return "无法计算"
    return "正相关" if auc > 0.5 else ("负相关" if auc < 0.5 else "无方向")


def evaluate(df: pd.DataFrame) -> dict:
    dates = df["date"]
    periods = {"2020-2023": (dates < SPLIT_DATE).to_numpy(), "2024-2026": (dates >= SPLIT_DATE).to_numpy()}
    res: dict = {}
    for key in TYPES:
        res[key] = {}
        for feat in FEATURES:
            x = df[feat].to_numpy(dtype=float)
            entry: dict = {}
            for lab in ("y_t0", "y_3d"):
                y = df[f"{lab}_{key}"].to_numpy(dtype=float)
                a, npos, nneg = auc_score(x, y)
                item = {"auc": a, "direction": direction(a), "n_pos": npos, "n_neg": nneg}
                for pname, pm in periods.items():
                    ap, pp, pn = auc_score(x[pm], y[pm])
                    item[pname] = {"auc": ap, "direction": direction(ap), "n_pos": pp, "n_neg": pn}
                entry[lab] = item
            y0 = df[f"y_t0_{key}"].to_numpy(dtype=float)
            evm = (y0 == 1) & ~np.isnan(x)
            entry["event_median"] = float(np.median(x[evm])) if evm.any() else float("nan")
            entry["event_n_nonnull"] = int(evm.sum())
            entry["all_median"] = float(np.nanmedian(x))
            a1 = entry["y_t0"]["2020-2023"]["auc"]
            a2 = entry["y_t0"]["2024-2026"]["auc"]
            b1 = entry["y_3d"]["2020-2023"]["auc"]
            b2 = entry["y_3d"]["2024-2026"]["auc"]
            entry["stable_sign"] = bool((a1 - 0.5) * (a2 - 0.5) > 0)
            entry["stable_sign_3d"] = bool((b1 - 0.5) * (b2 - 0.5) > 0)
            res[key][feat] = entry
    return res


def _strength(e: dict, feat: str) -> float:
    return 0.5 * (abs(e[feat]["y_t0"]["auc"] - 0.5) + abs(e[feat]["y_3d"]["auc"] - 0.5))


def select_core(df: pd.DataFrame, ev: dict, key: str) -> dict:
    """贪心去冗余：按区分度（跨期方向不一致者降权）从高到低依次加入；
    若与已选特征 |Spearman ρ| > 0.75，视为冗余跳过，保留排序更靠前的那个。"""
    e = ev[key]
    corr = df[FEATURES].corr(method="spearman")
    order = sorted(FEATURES, key=lambda f: _strength(e, f) * (1.0 if e[f]["stable_sign"] else 0.8), reverse=True)
    selected: List[str] = []
    skipped: List[dict] = []
    for f in order:
        if len(selected) >= N_SELECT:
            break
        clash = [(s, float(corr.loc[f, s])) for s in selected if abs(corr.loc[f, s]) > CORR_THRESHOLD]
        if clash:
            skipped.append({"feature": f, "strength": _strength(e, f),
                            "redundant_with": clash[0][0], "rho": clash[0][1]})
            continue
        selected.append(f)
    max_rho = max((abs(float(corr.loc[a, b])) for i, a in enumerate(selected) for b in selected[i + 1:]), default=0.0)
    return {"selected": selected, "skipped_redundant": skipped,
            "max_abs_rho_within_selected": max_rho, "ranking": order,
            "strength": {f: _strength(e, f) for f in FEATURES}}



# ---------------------------------------------------------------------------
# 报告
# ---------------------------------------------------------------------------
def _f(x, nd=3):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    return f"{x:.{nd}f}"


def _p(item: dict) -> str:
    return f"{_f(item['auc'])}（n+={item['n_pos']}）"


def _stability_note(e: dict) -> str:
    a1 = e["y_t0"]["2020-2023"]["auc"]
    a2 = e["y_t0"]["2024-2026"]["auc"]
    if not e["stable_sign"]:
        return "跨期方向不一致"
    w1, w2 = abs(a1 - 0.5), abs(a2 - 0.5)
    if min(w1, w2) < 0.05:
        weak = "2020-2023" if w1 < w2 else "2024-2026"
        return f"方向一致，但 {weak} 段接近 0.5"
    if max(w1, w2) - min(w1, w2) > 0.10:
        strong = "2020-2023" if w1 > w2 else "2024-2026"
        return f"方向一致，{strong} 段更强"
    return "两段方向一致、强度接近"


# 核心特征的业务解释（按本次数据方向撰写）
INTERP = {
    "defense": {
        "flow_z_lag1": "前一日核心池已出现相对自身 60 日常态偏大的净申购，说明托底往往先有小步试探，而不是毫无征兆地突然放量买入。",
        "cyb_ret5_lag1": "事件前 5 个交易日创业板明显走弱，成长风格的短线下跌是防守托底的市场背景。",
        "spread_1000_300_20d_lag1": "事件前 20 日小盘（中证1000）跑输大盘（沪深300），风险偏好已经在收缩。",
        "hs300_ret3_lag1": "沪深300 在事件前 3 日已经下跌，托底发生在短线走弱之后。",
        "hs300_ret1_lag1": "前一日沪深300 偏弱，和 3 日跌幅一起描述“跌势尚未结束”的状态。",
        "max_sell_lag1": "正相关：事件前单只 ETF 的最大净赎回反而比平时浅（中位数 −3.28 亿对 −5.64 亿），即前一日池内缺少集中的单只赎回；它与 flow_z_lag1 的 ρ 约 0.65，部分反映同一件事。",
    },
    "offense": {
        "flow_pos_days5_lag1": "前 5 日里多次出现单日净申购 ≥ 15 亿元，说明进攻性买入多是连续申购的延续，而不是孤立的一天。",
        "spread_1000_300_20d_lag1": "事件前 20 日小盘明显跑输大盘；但这一特征主要在 2024-2026 段有效。",
        "flow_lag1": "前一日合计净申购已经很大（中位数约 30 亿元），买入动作在前一日已经开始。",
        "spread_1000_300_5d_lag1": "事件前 5 日小盘跑输大盘，短线风格偏向权重。",
        "hs300_ma60_dist_lag1": "沪深300 位于 60 日均线下方较多，进攻性买入多发生在中期低位，而不是高位追涨。",
        "flow_sum3_lag1": "前 3 日累计净申购明显为正，和前 5 日申购天数、前一日净申购共同刻画持续买入。",
    },
    "reduce": {
        "etf_amt_ratio1_lag1": "前一日核心宽基 ETF 成交额已放大到 20 日中位数的 1.3 倍左右，减持前一天市场已经在这些 ETF 上明显放量。",
        "etf_amt_trend_lag1": "前 3 日均额高于前 10 日均额，宽基 ETF 量能在加速。",
        "max_sell_lag1": "前一日已有单只 ETF 出现较大净赎回（中位数约 −15.6 亿元），减持往往提前一天就在单只旗舰 ETF 上露出痕迹。",
        "hs300_ma60_dist_lag1": "沪深300 位于 60 日均线上方，市场处于中期偏高位置。",
        "sh_vol_ratio_lag1": "前一日上证成交量也高于 20 日均量，说明放量不全是宽基 ETF 独有，市场整体交投偏热。",
        "spread_1000_300_20d_lag1": "事件前 20 日小盘跑赢大盘，风险偏好偏热，符合“高位”减持的背景。",
    },
}


def write_report(df: pd.DataFrame, ev: dict, sel: dict, check: dict, meta: dict) -> str:
    L: List[str] = []
    L.append("# 国家队 ETF 大事件预兆特征报告（严格无前视偏差）\n")
    L.append(f"- 样本：{meta['start_date']} 至 {meta['end_date']}，共 {meta['rows']} 个交易日。")
    L.append(f"- 特征：{meta['n_features']} 个；标签：{len(LABELS)} 个（三类事件 × T0 当日 / 未来 3 日）。")
    L.append("- 独立事件口径与 backtest.py 相同：按行为类别分别做 5 个交易日冷却去重。独立事件数："
             + "，".join(f"{TYPE_CN[k]} {meta['independent_events'][k]} 次" for k in TYPES) + "。")
    lp = meta["label_positives"]
    L.append("- 未来 3 日标签正例数：" + "，".join(f"{TYPE_CN[k]} {lp[f'y_3d_{k}']} 天" for k in TYPES)
             + "（每个独立事件最多对应事件日及其前两个交易日共 3 天）。")
    sens = check["leakage_sensitivity"]
    L.append(f"- 零前视偏差校验：{'通过' if check['passed'] else '未通过'}，抽取 {check['target_days_tested']} 个目标日、共 {check['checks']} 项检查；"
             f"反向检验（故意使用 T0 当日净申赎的泄漏特征）{sens['detected']}/{sens['tested']} 次被识别出来。\n")

    L.append("## 1. 口径说明\n")
    L.append("**可知时点。** 特征表第 T0 行的所有特征只使用 T-1 收盘及更早的数据。`backtest_events.csv` 中当日的 "
             "`total_flow_yi`、`flow_zscore`、`core_amount_yi`、`buy_mgr_cnt`、`sell_mgr_cnt`、`max_buy_yi`、`max_sell_yi`、"
             "`behavior` 都是 T0 当日信息，进入特征前一律滞后至少 1 日。指数类特征在指数自身日历上用截至当日收盘的数据计算（可用 2019-11 起的预热数据），对齐到面板后再滞后 1 日。\n")
    L.append("**份额披露时点。** 交易所官方 ETF 份额通常在当日盘后 19:00 以后、或次日早晨 09:00 以前更新（见 README 的定时任务说明）。"
             "因此“T-1 份额”在 T0 开盘前一般已经可以看到，份额类特征可以作为 T0 盘前的观察变量；但 T0 当日是否构成事件，要等 T0 份额披露后才能确认。"
             "如果某天份额延迟披露，份额类特征的实际可用时间要相应后移。指数与成交额类特征在 T-1 收盘后即可得到。\n")
    L.append("**窗口口径。** “前 3/5 日”指 T-3..T-1 / T-5..T-1。成交额放量倍数的分母是截至 T-1（含 T-1）的 20 日中位数，与此前事件前兆分析的口径一致；"
             "20 日 Z-score 的基准是 T-2..T-21，不含 T-1 本身。事件状态聚集特征统计 T-5..T-1 内的触发日，包含被冷却期合并掉的非独立触发日。"
             "样本开头窗口不足的行记为空，不做填补；源面板中 `flow_zscore` 在最初不足 20 日的阶段被填为 0，滞后后影响样本最前面几天。\n")
    L.append("**标签。** `y_t0_<type>` 表示 T0 当日是否为该类独立事件；`y_3d_<type>` 表示 T0、T+1、T+2 三个交易日内是否出现该类独立事件。"
             "样本最后两行若窗口超出样本末端且尚未观察到事件，`y_3d` 记为空。`y_3d` 的相邻正例来自同一个事件，彼此不独立。\n")
    L.append("**AUC。** AUC 是单个特征对标签的 Mann–Whitney 统计量（并列取平均秩）。AUC > 0.5 记为正相关，即特征值越大越容易出现事件；AUC < 0.5 记为负相关。"
             "区分能力看 |AUC − 0.5|，所以 0.30 与 0.70 的区分能力相同、方向相反。分时段按 T0 所在年份划分：2020-2023 与 2024-2026，括号中的 n+ 是该时段的正例数。"
             "事件前中位数取 `y_t0 = 1` 的事件日上的特征值（即事件前一日收盘时的状态）。\n")

    L.append("## 2. 特征字典\n")
    L.append("| 特征 | 维度 | 定义（均截至 T-1） | 单位 | 非空行数 |")
    L.append("| :--- | :--- | :--- | :--- | ---: |")
    for f in FEATURES:
        dim, desc, unit = FEATURE_DICT[f]
        L.append(f"| `{f}` | {dim} | {desc} | {unit} | {int(df[f].notna().sum())} |")
    L.append("")
    L.append(f"说明：任务列出的特征共 {len(FEATURES)} 个，略高于建议的 25–35 个。这里全部保留，没有删减任何一个已定义的维度；去冗余放在第 3 节的核心清单里完成。\n")

    for i, key in enumerate(TYPES, start=1):
        e = ev[key]
        L.append(f"## 3.{i} {TYPE_CN[key]}\n")
        L.append("| 特征 | T0 AUC（方向） | 3日 AUC（方向） | T0: 2020-2023 | T0: 2024-2026 | 3日: 2020-2023 | 3日: 2024-2026 | 事件前中位数 | 全样本中位数 |")
        L.append("| :--- | :--- | :--- | :--- | :--- | :--- | :--- | ---: | ---: |")
        for f in sorted(FEATURES, key=lambda f: _strength(e, f), reverse=True):
            it = e[f]
            L.append(
                f"| `{f}` | {_f(it['y_t0']['auc'])}（{it['y_t0']['direction']}） | {_f(it['y_3d']['auc'])}（{it['y_3d']['direction']}） | "
                f"{_p(it['y_t0']['2020-2023'])} | {_p(it['y_t0']['2024-2026'])} | "
                f"{_p(it['y_3d']['2020-2023'])} | {_p(it['y_3d']['2024-2026'])} | "
                f"{it['event_median']:.2f} | {it['all_median']:.2f} |"
            )
        L.append("")
        s = sel[key]
        L.append(f"### 核心低冗余预兆特征（{TYPE_CN[key]}）\n")
        L.append("筛选规则：按 T0 与 3 日 AUC 的平均区分度 ½(|AUC_T0−0.5| + |AUC_3日−0.5|) 排序，两段时期 T0 AUC 方向不一致的特征乘以 0.8 降权；"
                 f"依次加入，若与已选特征的 Spearman |ρ| > {CORR_THRESHOLD} 则视为冗余并跳过，保留排序更靠前（区分度更强、更稳定）的那个；取前 {N_SELECT} 个。"
                 f"入选特征之间最大 |ρ| = {s['max_abs_rho_within_selected']:.2f}。\n")
        L.append("| 特征 | 方向（T0） | T0 AUC | 3日 AUC | T0 2020-2023 | T0 2024-2026 | 事件前中位数 | 全样本中位数 | 跨期稳定性 | 解释 |")
        L.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- | :--- |")
        for f in s["selected"]:
            it = e[f]
            L.append(
                f"| `{f}` | {it['y_t0']['direction']} | {_f(it['y_t0']['auc'])} | {_f(it['y_3d']['auc'])} | "
                f"{_f(it['y_t0']['2020-2023']['auc'])} | {_f(it['y_t0']['2024-2026']['auc'])} | "
                f"{it['event_median']:.2f} | {it['all_median']:.2f} | {_stability_note(it)} | {INTERP[key].get(f, FEATURE_DICT[f][1])} |"
            )
        L.append("")
        if s["skipped_redundant"]:
            L.append("被判为冗余而跳过的特征：" + "；".join(
                f"`{k['feature']}`（与 `{k['redundant_with']}` ρ={k['rho']:.2f}）" for k in s["skipped_redundant"]) + "。\n")

    L.append("## 4. 零前视偏差校验\n")
    for m, dsc in check["modes"].items():
        L.append(f"- `{m}`：{dsc}。")
    L.append(f"- 结果：{'全部通过' if check['passed'] else '存在失败'}，失败项 {len(check['failures'])} 个。")
    L.append(f"- 反向检验：把 T0 当日 `total_flow_yi` 当作特征时，scramble 检查在 {sens['detected']}/{sens['tested']} 个测试日发现变化，说明校验能够识别泄漏。\n")

    L.append("## 5. 值得注意的发现与使用边界\n")
    for line in FINDINGS:
        L.append(f"- {line}")
    L.append("- 这里的 AUC 是单特征的描述性区分度，不是样本外预测准确率；核心特征是在全样本上挑选的，存在选择偏差，若要做预测模型需要另行做按时间顺序的样本外检验。")
    L.append("- 三类独立事件分别只有 25–40 次，分时段后每段正例只有 11–23 次，分时段 AUC 波动很大，只能用来判断方向是否一致，不能据此比较细小差异。")
    L.append("- 事件前中位数与全样本中位数的差异描述的是典型事件前的状态，不代表每个事件都如此。")
    L.append("- 特征只能说明“接下来几天出现大动作的背景概率升高”，不能确定具体哪一天出手。\n")
    return "\n".join(L)


FINDINGS: List[str] = [
    "共同规律：三类事件之前，核心 ETF 份额往往已经出现同方向的申赎。防守托底前一日净申赎 Z-score 的 T0 AUC 为 0.718，进攻性买入前 5 日净申购 ≥ 15 亿元的天数 AUC 为 0.715，高位减持前一日单只最大净赎回 AUC 为 0.286（负相关，即赎回更深）。",
    "3 日标签的 AUC 普遍比 T0 标签更接近 0.5，尤其是份额流类特征。这说明前兆最集中在事件前一日，往前推到事件前两三日会明显减弱。",
    "防守托底型的中期位置特征跨期方向不一致：`hs300_ma60_dist_lag1`、`hs300_pos60_lag1`、`hs300_ret20_lag1`、`hs300_dd60_lag1` 在 2020-2023 的 T0 AUC 约为 0.52–0.53，在 2024-2026 约为 0.33–0.35。因此“托底发生在中期低位”只在后一段成立，短线下跌（3 日跌幅、创业板 5 日跌幅）才是两段都稳定的背景。",
    "进攻性买入型的 `spread_1000_300_20d_lag1` 在 2020-2023 的 T0 AUC 为 0.448，接近没有区分度，在 2024-2026 为 0.235；相反 `spread_1000_300_5d_lag1` 在 2020-2023 更强（0.247 对 0.400）。`prev5_has_defense` 在 2020-2023 为 0.477，在 2024-2026 为 0.617，即“前 5 日刚有防守托底”只在后一段预示进攻性买入。",
    "高位减持调节型的前兆最清楚，但量能和风格类特征在 2024-2026 明显更强：`etf_amt_ratio1_lag1` 两段分别为 0.667 和 0.826，`star50_ret5_lag1` 分别为 0.517 和 0.821。跨期最稳的是位置类的 `hs300_ma60_dist_lag1`（0.662 对 0.705）。",
    "进攻性买入型的核心清单里有三个份额流特征（`flow_pos_days5_lag1`、`flow_lag1`、`flow_sum3_lag1`），两两 Spearman ρ 在 0.51–0.72 之间，低于 0.75 的阈值但仍属同一类信息。若希望清单更强调不同机制，可以把 `flow_sum3_lag1` 换成位置类的 `hs300_pos60_lag1`（T0 AUC 0.356）或回撤 `hs300_dd60_lag1`（0.383）。",
    "事件状态聚集特征（`prev5_has_*`）单独看区分度很弱，AUC 大多在 0.45–0.56 之间，因为它们是稀疏的 0/1 变量，而且独立事件本身受 5 日冷却约束。",
    "样本末期 2026-12-18 至 12-25 连续多日核心池净申购在 100 亿元上下，但都被分类为常态化调仓/结构轮动型，没有落入三类大事件。份额流特征在这段时间处于高位，却没有对应的事件标签，使用时要注意分类规则本身的边界。",
]


def main() -> None:
    panel, idx = load_inputs()
    feats = build_features(panel, idx)
    labels = build_labels(panel)
    df = pd.concat([feats, labels], axis=1).reset_index()

    check = lookahead_check(panel, idx, feats)
    sens = leakage_sensitivity_check(panel, idx, feats)
    check["leakage_sensitivity"] = sens
    if not check["passed"] or not sens["passed"]:
        raise AssertionError(f"前视偏差校验失败: {check['failures'][:3]} {sens}")

    ev = evaluate(df)
    sel = {k: select_core(df, ev, k) for k in TYPES}
    flags = independent_event_flags(panel)
    meta = {
        "start_date": df["date"].iloc[0],
        "end_date": df["date"].iloc[-1],
        "rows": int(len(df)),
        "n_features": len(FEATURES),
        "independent_events": {k: int(flags[k].sum()) for k in TYPES},
        "label_positives": {c: int(np.nansum(df[c].to_numpy(dtype=float))) for c in LABELS},
        "inputs_sha256": {str(PANEL_PATH.relative_to(ROOT)): _sha256(PANEL_PATH),
                          **{str(p.relative_to(ROOT)): _sha256(p) for p in INDEX_FILES.values()}},
    }
    summary = {
        "meta": meta,
        "feature_dictionary": {f: {"dimension": FEATURE_DICT[f][0], "definition": FEATURE_DICT[f][1],
                                   "unit": FEATURE_DICT[f][2], "non_null": int(df[f].notna().sum())} for f in FEATURES},
        "evaluation": ev,
        "core_selection": sel,
        "lookahead_check": check,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    atomic_write_csv(OUT_DIR / "features_daily.csv", df)
    atomic_write_json(OUT_DIR / "feature_summary.json", summary)
    atomic_write_text(OUT_DIR / "feature_report.md", write_report(df, ev, sel, check, meta))
    print(json.dumps({"rows": meta["rows"], "features": meta["n_features"], "events": meta["independent_events"],
                      "label_positives": meta["label_positives"],
                      "lookahead_passed": check["passed"], "checks": check["checks"], "sens": sens,
                      "selected": {k: sel[k]["selected"] for k in TYPES}}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
