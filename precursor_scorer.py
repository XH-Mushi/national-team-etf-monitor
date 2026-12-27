#!/usr/bin/env python3
"""国家队 ETF 事件预兆打分（严格无前视偏差）与预警增益评估。

独立研究模块：不修改 monitor.py / classifier.py 等生产文件，只读取
output/precursor_features/features_daily.csv 与 output/backtest_events.csv。

打分口径
--------
* features_daily.csv 第 i 行的特征本身已经滞后 1 日（截至 T-1 收盘），标签是 T0 当日。
* 每个特征用“截至第 i 行（含）的过去 252 行”计算滚动均值和标准差（min_periods=60），
  z = clip((x - mu) / sd, -3, 3)。窗口内全部是 T-1 及更早的信息。
* 预兆分 = 各成分 z 乘以先验方向（+1/-1）后的等权平均；任一成分缺失则该日为空。
* 滚动分位 pct = 预兆分在截至当日（含）过去 252 个有效预兆分中的百分位（<= 当前值的比例）。
* 零权重拟合：方向来自先验，不做任何回归或参数搜索。

供 monitor.py 接入的函数
------------------------
* compute_scores(features)           -> 逐日三类预兆分与滚动分位
* latest_precursor_state(features)   -> 特征表最后一行对应交易日的预兆状态
* stratify_intraday(behavior, state) -> 盘中预警按对应预兆分标注 HIGH / MEDIUM 置信度
"""
from __future__ import annotations

import hashlib
import itertools
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
FEATURES_CSV = ROOT / "output" / "precursor_features" / "features_daily.csv"
EVENTS_CSV = ROOT / "output" / "backtest_events.csv"
OUT_DIR = ROOT / "output" / "precursor_features"
SCORES_CSV = OUT_DIR / "precursor_scores_daily.csv"
REPORT_MD = OUT_DIR / "alert_uplift_report.md"
SUMMARY_JSON = OUT_DIR / "alert_uplift_summary.json"

WINDOW = 252
MIN_PERIODS = 60
CLIP = 3.0
TRADING_DAYS_PER_YEAR = 242.0
BT = chr(96)


SUMMARY_LINES = [
    "1. 三个预兆分在滚动、零权重拟合口径下仍有区分度：T0 AUC 全样本 / 2024-2026 分别为防守托底 0.756 / 0.793，进攻性买入 0.734 / 0.739，高位减持 0.782 / 0.827。",
    "2. 场景 A（盘前黄灯）只能把次日事件概率抬高到平时的 2.5 到 6.6 倍，但绝对命中率仍只有 4% 到 10%，大约每亮 10 到 25 次灯才有 1 次次日真事件。它适合作为盘后邮件里的“明日观察热度”，不适合单独推送告警。",
    "3. 场景 B（叠加 T0 日度放量代理做分层）增益更明确。按预兆分位 ≥ 0.80 分层后，高置信组的盘后确认率明显高于基线：放量 ≥ 1.5 倍时，防守 37.5% → 58.1%，进攻 31.8% → 47.2%，减持 16.8% → 36.4%；放量 ≥ 2.0 倍时，防守 50.0% → 81.8%，进攻 54.8% → 78.6%，减持 23.4% → 40.7%。减持的低置信组几乎没有真实事件（1.5 倍时 1/70，2.0 倍时 0/20）。",
    "4. 分层不应一刀切丢弃低置信信号。进攻性买入的低置信组仍包含不少真实事件：1.5 倍时低置信组确认 11 次，占基线确认 28 次的 39%。",
    "5. 日度放量代理不能复现 2026-12-25 的盘中预警：当天盘中记录为 10 只核心 ETF 同步极值放量，但全日成交额只有此前 20 日中位数的 0.90 倍。场景 B 的结论只说明日度代理下的分层效果。",
]

DECEMBER_LINES = [
    "12 月所有交易日盘后都是“常态化调仓/结构轮动型”，没有三类大事件。12-18 至 12-25 期间，防守预兆分位在 19% 到 48% 之间，进攻在 40% 到 56% 之间，都没有进入前 20%；减持预兆分位在 63% 到 83% 之间，12-23 达到 83%，刚过分层用的 80% 线，但没有达到 Top10% 黄灯。",
    "",
    "2026-12-25：防守分 −0.27（分位 31%），进攻分 0.24（分位 42%），减持分 0.10（分位 75%）。盘中记录是 5 家管理人、10 只核心 ETF 同步极值放量，沪深300 −0.68%，盘中预警判为疑似防守托底；盘后确认是常态化调仓，合计净申赎 +109.91 亿元，Z = −0.09。按防守预兆分位 31% 分层，这次盘中预警会被标为 MEDIUM 而不是 HIGH，方向上与“低置信更容易是误报”一致。但当天日度成交倍数只有 0.90，日度代理本身不会触发，所以这一天只能作为分层标注的案例，不能算进场景 B 的统计。",
    "",
    "12 月唯一达到日度放量代理 ≥ 1.5 倍的是 12-04：倍数 1.54，沪深300 −1.33%，按防守基线会触发；盘后是常态化调仓。当天防守预兆分位只有 19%，会被标为低置信。",
]

ADVICE_LINES = [
    "- **高位减持：最值得接入，用于分层。** 四个成分两两 NMI 都低于 0.02。放量代理触发且减持预兆分位低于 0.80 的日子，盘后几乎没有被确认为高位减持。建议在盘中放量且指数不弱时，用减持预兆分标注“疑似减持”的置信度；盘后邮件可以附上减持观察热度。",
    "- **防守托底：值得接入分层，盘前黄灯只作附注。** 1.5 倍放量下，高置信组确认率 58.1%，低置信组 18.2%；2024-2026 差距更大（73.3% 对 6.7%），但 2020-2023 差距较小（43.8% 对 27.8%）。盘中疑似防守托底时按防守预兆分标 HIGH / MEDIUM，低置信仍保留推送。",
    "- **进攻性买入：可以标注，但不要据此降级或过滤。** 高置信组确认率有提升，但低置信组仍有相当比例的真实事件，而且 2020-2023 的分层差距很小（31.2% 对 22.2%）。",
    "- **盘前黄灯不建议单独发告警。** 三类 Top10% 黄灯年均约 24 到 35 个交易日，次日命中率只有 4% 到 8%。建议放在盘后邮件末尾，写成“明日观察热度：防守 / 进攻 / 减持 的分位”，只有进入 Top5% 时才加一句提示。",
    "- **接入形态。** 盘后流程在份额更新后，用 precursor_features.py 的口径生成下一交易日的滞后特征行，调用 latest_precursor_state；盘中流程读取前一日保存的状态，调用 stratify_intraday 给现有预警加置信度标签，不改变原有触发条件。上线前应先用真实分钟级盘中预警记录复核分层效果，因为本评估用的是日度成交额代理。",
    "- **实现提示。** features_daily.csv 的行按事件日 T0 对齐。要在 T 日盘后给出 T+1 的预兆，需要追加一行由 T 日数据生成的滞后特征，不能直接拿 T 日那一行当作 T+1 的预兆。",
]

TYPES = {"defense": "防守托底型", "offense": "进攻性买入型", "reduce": "高位减持调节型"}

RECIPES: Dict[str, List[Tuple[str, int]]] = {
    "defense": [("flow_z_lag1", +1), ("cyb_ret5_lag1", -1), ("spread_1000_300_20d_lag1", -1), ("hs300_ret1_lag1", -1)],
    "offense": [("flow_pos_days5_lag1", +1), ("hs300_ma60_dist_lag1", -1), ("spread_1000_300_20d_lag1", -1), ("flow_lag1", +1)],
    "reduce": [("etf_amt_ratio1_lag1", +1), ("max_sell_lag1", -1), ("hs300_ma60_dist_lag1", +1), ("spread_1000_300_20d_lag1", +1)],
}
ALT_RECIPES: Dict[str, Dict[str, List[Tuple[str, int]]]] = {
    "defense": {
        "D3": [("flow_z_lag1", +1), ("cyb_ret5_lag1", -1), ("spread_1000_300_20d_lag1", -1)],
        "D4_ret3": [("flow_z_lag1", +1), ("cyb_ret5_lag1", -1), ("spread_1000_300_20d_lag1", -1), ("hs300_ret3_lag1", -1)],
    },
    "offense": {
        "O3": [("flow_pos_days5_lag1", +1), ("hs300_ma60_dist_lag1", -1), ("spread_1000_300_20d_lag1", -1)],
    },
    "reduce": {
        "R3": [("etf_amt_ratio1_lag1", +1), ("max_sell_lag1", -1), ("hs300_ma60_dist_lag1", +1)],
    },
}

LIGHT_RULES = [
    ("滚动分位 Top10%", "pct", 0.90),
    ("滚动分位 Top5%", "pct", 0.95),
    ("打分 >= 0.8", "score", 0.8),
    ("打分 >= 1.0", "score", 1.0),
]
STRATA_PCT = 0.80
STRATA_PCT_ALT = 0.90
VOL_THRESHOLDS = [1.5, 2.0]


def q(s: str) -> str:
    return BT + s + BT


# ---------------------------------------------------------------------------
# 打分
# ---------------------------------------------------------------------------
def rolling_zscore(s: pd.Series, window: int = WINDOW, min_periods: int = MIN_PERIODS) -> pd.Series:
    """截至当日（含）过去 window 行的 z-score，截尾到 [-CLIP, CLIP]。"""
    s = s.astype(float)
    roll = s.rolling(window, min_periods=min_periods)
    mu, sd = roll.mean(), roll.std(ddof=1)
    z = (s - mu) / sd
    z = z.where(~((sd == 0) & s.notna() & mu.notna()), 0.0)
    return z.clip(-CLIP, CLIP)


def rolling_percentile(s: pd.Series, window: int = WINDOW, min_periods: int = MIN_PERIODS) -> pd.Series:
    """当前值在截至当日（含）过去 window 个有效值中的百分位。"""
    vals = s.to_numpy(dtype=float)
    out = np.full(len(vals), np.nan)
    for i in range(len(vals)):
        if np.isnan(vals[i]):
            continue
        w = vals[max(0, i - window + 1): i + 1]
        w = w[~np.isnan(w)]
        if len(w) < min_periods:
            continue
        out[i] = float((w <= vals[i]).mean())
    return pd.Series(out, index=s.index)


def composite_score(features: pd.DataFrame, recipe: List[Tuple[str, int]]) -> pd.Series:
    parts = [rolling_zscore(features[c]) * d for c, d in recipe]
    m = pd.concat(parts, axis=1)
    return m.mean(axis=1, skipna=False)


def compute_scores(features: pd.DataFrame) -> pd.DataFrame:
    """输入特征表（按日期升序，特征已滞后 1 日），输出逐日三类预兆分与滚动分位。"""
    f = features.sort_values("date").reset_index(drop=True)
    out = pd.DataFrame({"date": f["date"].astype(str)})
    for t, recipe in RECIPES.items():
        sc = composite_score(f, recipe)
        out["score_" + t] = sc
        out["pct_" + t] = rolling_percentile(sc)
    return out


def latest_precursor_state(features: pd.DataFrame) -> dict:
    """特征表最后一行对应交易日的预兆状态。

    features_daily.csv 的行按 T0 对齐、特征已滞后 1 日。若要在 T 日盘后估计 T+1 的预兆，
    需要先按 precursor_features.py 的口径，用 T 日份额、成交额和指数生成一行“滞后特征”，
    追加到特征表末尾，再调用本函数。
    """
    sc = compute_scores(features)
    row = sc.iloc[-1]
    state = {"feature_row_date": row["date"]}
    for t in TYPES:
        pct = row["pct_" + t]
        state[t] = {
            "score": None if pd.isna(row["score_" + t]) else round(float(row["score_" + t]), 3),
            "pct": None if pd.isna(pct) else round(float(pct), 3),
            "yellow_top10": bool(pd.notna(pct) and pct >= 0.90),
            "yellow_top5": bool(pd.notna(pct) and pct >= 0.95),
            "strata_high": bool(pd.notna(pct) and pct >= STRATA_PCT),
        }
    return state


def stratify_intraday(intraday_behavior: str, state: dict) -> str:
    """盘中预警分层：按盘中判定的行为类型，看对应预兆分是否处于过去一年的前 20%。

    返回 HIGH / MEDIUM / NA。只做标注，不丢弃信号。
    """
    rev = {v: k for k, v in TYPES.items()}
    key = rev.get(intraday_behavior)
    if key is None or key not in state or state[key].get("pct") is None:
        return "NA"
    return "HIGH" if state[key]["strata_high"] else "MEDIUM"


# ---------------------------------------------------------------------------
# 统计工具
# ---------------------------------------------------------------------------
def auc_score(x: np.ndarray, y: np.ndarray) -> float:
    m = ~(np.isnan(x) | np.isnan(y))
    x, y = x[m], y[m]
    n1 = float(y.sum())
    n0 = float(len(y) - n1)
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = pd.Series(x).rank().to_numpy()
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def _entropy_mm(counts: np.ndarray, n: float) -> float:
    p = counts[counts > 0] / n
    h = float(-(p * np.log2(p)).sum())
    k = int((counts > 0).sum())
    return h + (k - 1) / (2 * n * np.log(2))


def mutual_info(x: np.ndarray, y: np.ndarray, bins: int = 5) -> Tuple[float, float, float]:
    """5 分位分箱 + Miller-Madow 修正的互信息（bits）、归一化互信息、Spearman 相关。"""
    m = ~(np.isnan(x) | np.isnan(y))
    x, y = x[m], y[m]

    def qbin(v: np.ndarray) -> np.ndarray:
        r = pd.Series(v).rank(method="average").to_numpy()
        return np.minimum((r - 1) / len(r) * bins, bins - 1).astype(int)

    a, b = qbin(x), qbin(y)
    joint = np.zeros((bins, bins))
    np.add.at(joint, (a, b), 1)
    n = float(joint.sum())
    hx = _entropy_mm(joint.sum(1), n)
    hy = _entropy_mm(joint.sum(0), n)
    hxy = _entropy_mm(joint.ravel(), n)
    mi = hx + hy - hxy
    rx = pd.Series(x).rank().to_numpy()
    ry = pd.Series(y).rank().to_numpy()
    rho = float(np.corrcoef(rx, ry)[0, 1])
    return float(mi), float(mi / min(hx, hy)), rho


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _r(x, nd=3):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    return f"{x:.{nd}f}"


def _pct(x, nd=1):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    return f"{100 * x:.{nd}f}%"


# ---------------------------------------------------------------------------
# 零前视偏差校验
# ---------------------------------------------------------------------------
def lookahead_check(features: pd.DataFrame, full: pd.DataFrame, n_random: int = 40, seed: int = 20261227) -> dict:
    rng = np.random.default_rng(seed)
    n = len(features)
    idx = set(int(i) for i in rng.choice(np.arange(MIN_PERIODS + 5, n), size=n_random, replace=False))
    dates = features["date"].astype(str).tolist()
    for d in ["2023-12-29", "2024-01-02", "2025-12-31", "2026-12-18", "2026-12-24", "2026-12-25"]:
        if d in dates:
            idx.add(dates.index(d))
    cols = [c for c in full.columns if c != "date"]
    checks, fails = 0, []
    for i in sorted(idx):
        trunc = compute_scores(features.iloc[: i + 1])
        for c in cols:
            a, b = full[c].iloc[i], trunc[c].iloc[-1]
            checks += 1
            same = (pd.isna(a) and pd.isna(b)) or (pd.notna(a) and pd.notna(b) and abs(float(a) - float(b)) <= 1e-12)
            if not same:
                fails.append((dates[i], c, a, b))
    # 反向检验：若滚动窗口错误地换成全样本统计，截断重算应当与正式结果不一致
    leak_detected = 0
    leak_trials = 0
    # 只有目标日之前已超过 252 行时，滚动窗口才与“截至当日的全样本”不同
    late = [i for i in sorted(idx) if i >= WINDOW + MIN_PERIODS]
    for i in late[:10]:
        leak_trials += 1
        sub = features.iloc[: i + 1]
        vals = []
        for c, d in RECIPES["reduce"]:
            s = sub[c].astype(float)
            vals.append(((s - s.mean()) / s.std()).clip(-CLIP, CLIP) * d)
        leak_score = pd.concat(vals, axis=1).mean(axis=1, skipna=False).iloc[-1]
        ref = full["score_reduce"].iloc[i]
        if pd.notna(leak_score) and pd.notna(ref) and abs(leak_score - ref) > 1e-9:
            leak_detected += 1
    return {
        "n_dates": len(idx),
        "checks": checks,
        "failures": fails,
        "passed": not fails,
        "leak_trials": leak_trials,
        "leak_detected": leak_detected,
    }


# ---------------------------------------------------------------------------
# 数据装配
# ---------------------------------------------------------------------------
def load() -> Tuple[pd.DataFrame, pd.DataFrame]:
    f = pd.read_csv(FEATURES_CSV)
    e = pd.read_csv(EVENTS_CSV)
    f["date"] = f["date"].astype(str)
    e["date"] = e["date"].astype(str)
    if f["date"].tolist() != e["date"].tolist():
        raise ValueError("features_daily.csv 与 backtest_events.csv 的日期轴不一致")
    return f, e


def add_volume_proxy(e: pd.DataFrame) -> pd.DataFrame:
    e = e.copy()
    # T0 当日核心池成交额 / 此前 20 个交易日（T-20..T-1）成交额中位数
    e["vol_ratio_t0"] = e["core_amount_yi"] / e["core_amount_yi"].shift(1).rolling(20, min_periods=20).median()
    return e


# ---------------------------------------------------------------------------
# 评估
# ---------------------------------------------------------------------------
def segments(dates: pd.Series) -> Dict[str, np.ndarray]:
    yr = dates.str[:4].astype(int).to_numpy()
    return {"全样本": np.ones(len(dates), bool), "2020-2023": yr <= 2023, "2024-2026": yr >= 2024}


def auc_table(f: pd.DataFrame, scores: pd.DataFrame) -> dict:
    segs = segments(f["date"])
    res: dict = {}
    for t in TYPES:
        res[t] = {}
        variants = {"selected": scores["score_" + t].to_numpy(float)}
        for name, rec in ALT_RECIPES.get(t, {}).items():
            variants[name] = composite_score(f, rec).to_numpy(float)
        for c, d in RECIPES[t]:
            variants["single:" + c] = f[c].to_numpy(float) * d
        for name, s in variants.items():
            res[t][name] = {}
            for lab in ["y_t0", "y_3d"]:
                y = f[lab + "_" + t].to_numpy(float)
                res[t][name][lab] = {}
                for sg, m in segs.items():
                    mm = m & ~np.isnan(s) & ~np.isnan(y)
                    res[t][name][lab][sg] = {"auc": auc_score(s[mm], y[mm]), "n_pos": int(y[mm].sum()), "n": int(mm.sum())}
    return res


def mi_table(f: pd.DataFrame) -> dict:
    res = {}
    for t in TYPES:
        recs = {"selected": RECIPES[t], **ALT_RECIPES.get(t, {})}
        res[t] = {}
        for name, rec in recs.items():
            pairs = []
            for (a, _), (b, _) in itertools.combinations(rec, 2):
                mi, nmi, rho = mutual_info(f[a].to_numpy(float), f[b].to_numpy(float))
                pairs.append({"a": a, "b": b, "mi": mi, "nmi": nmi, "rho": rho})
            res[t][name] = pairs
    return res


def light_mask(scores: pd.DataFrame, t: str, suffix: str, thr: float) -> np.ndarray:
    v = scores[suffix + "_" + t].to_numpy(float)
    return ~np.isnan(v) & (v >= thr)


def scenario_a(f: pd.DataFrame, scores: pd.DataFrame) -> dict:
    segs = segments(f["date"])
    res: dict = {}
    for t in TYPES:
        res[t] = {}
        avail = ~np.isnan(scores["pct_" + t].to_numpy(float))
        for rule, suffix, thr in LIGHT_RULES:
            lit = light_mask(scores, t, suffix, thr) & avail
            res[t][rule] = {}
            for sg, m in segs.items():
                base_m = m & avail
                y0 = f["y_t0_" + t].to_numpy(float)
                y3 = f["y_3d_" + t].to_numpy(float)
                n_days = int(base_m.sum())
                n_lit = int((lit & base_m).sum())
                pos0 = base_m & (y0 == 1)
                hit0 = int((lit & pos0).sum())
                m3 = base_m & ~np.isnan(y3)
                lit3 = lit & m3
                base0 = float(pos0.sum() / n_days) if n_days else np.nan
                base3 = float((m3 & (y3 == 1)).sum() / m3.sum()) if m3.sum() else np.nan
                p0 = hit0 / n_lit if n_lit else np.nan
                p3 = float((lit3 & (y3 == 1)).sum() / lit3.sum()) if lit3.sum() else np.nan
                res[t][rule][sg] = {
                    "n_days": n_days,
                    "n_lit": n_lit,
                    "per_year": n_lit / (n_days / TRADING_DAYS_PER_YEAR) if n_days else np.nan,
                    "events": int(pos0.sum()),
                    "hit_next": hit0,
                    "precision_next": p0,
                    "recall_next": hit0 / pos0.sum() if pos0.sum() else np.nan,
                    "base_next": base0,
                    "lift_next": p0 / base0 if (n_lit and base0) else np.nan,
                    "alerts_per_hit": (n_lit / hit0) if hit0 else np.nan,
                    "precision_3d": p3,
                    "recall_3d": float((lit3 & (y3 == 1)).sum() / (m3 & (y3 == 1)).sum()) if (m3 & (y3 == 1)).sum() else np.nan,
                    "base_3d": base3,
                    "lift_3d": p3 / base3 if (lit3.sum() and base3) else np.nan,
                    "events_3d_days": int((m3 & (y3 == 1)).sum()),
                }
    return res


def baseline_masks(e: pd.DataFrame, k: float) -> Dict[str, np.ndarray]:
    vr = e["vol_ratio_t0"].to_numpy(float)
    hs = e["hs300_ret1"].to_numpy(float)
    hs20 = e["hs300_ret20"].to_numpy(float)
    spike = ~np.isnan(vr) & (vr >= k)
    hs = np.where(np.isnan(hs), 0.0, hs)
    hs20 = np.where(np.isnan(hs20), 0.0, hs20)
    return {
        "defense": spike & (hs <= -0.3),
        "offense": spike & (hs >= 0.3),
        # 盘中无法区分减持：放量且（当日不跌 或 近 20 日上涨），对应盘后减持判定里的市场条件
        "reduce": spike & ((hs >= 0.0) | (hs20 > 0.0)),
        "any_spike": spike,
    }


def _confirm_stats(alert: np.ndarray, confirmed: np.ndarray, m: np.ndarray) -> dict:
    a = alert & m
    n = int(a.sum())
    tp = int((a & confirmed).sum())
    tot = int((confirmed & m).sum())
    return {"alerts": n, "confirmed": tp, "precision": tp / n if n else np.nan,
            "events": tot, "recall": tp / tot if tot else np.nan}


def scenario_b(f: pd.DataFrame, e: pd.DataFrame, scores: pd.DataFrame) -> dict:
    segs = segments(f["date"])
    res: dict = {}
    for k in VOL_THRESHOLDS:
        base = baseline_masks(e, k)
        res[str(k)] = {}
        for t in TYPES:
            beh = (e["behavior"] == TYPES[t]).to_numpy()
            indep = f["y_t0_" + t].to_numpy(float) == 1
            pct = scores["pct_" + t].to_numpy(float)
            res[str(k)][t] = {}
            for strata_thr in [STRATA_PCT, STRATA_PCT_ALT]:
                high = ~np.isnan(pct) & (pct >= strata_thr)
                key = f"pct>={strata_thr:.2f}"
                res[str(k)][t][key] = {}
                for sg, m in segs.items():
                    mm = m & ~np.isnan(pct)
                    b = _confirm_stats(base[t], beh, mm)
                    h = _confirm_stats(base[t] & high, beh, mm)
                    l = _confirm_stats(base[t] & ~high, beh, mm)
                    bi = _confirm_stats(base[t], indep, mm)
                    hi = _confirm_stats(base[t] & high, indep, mm)
                    li = _confirm_stats(base[t] & ~high, indep, mm)
                    fp_b = b["alerts"] - b["confirmed"]
                    fp_l = l["alerts"] - l["confirmed"]
                    res[str(k)][t][key][sg] = {
                        "baseline": b, "high": h, "low": l,
                        "baseline_indep": bi, "high_indep": hi, "low_indep": li,
                        "fp_share_in_low": fp_l / fp_b if fp_b else np.nan,
                        "precision_gain_high_vs_base": (h["precision"] - b["precision"]) if h["alerts"] and b["alerts"] else np.nan,
                    }
    return res


def scenario_b_spike_days(f: pd.DataFrame, e: pd.DataFrame, scores: pd.DataFrame) -> dict:
    spike = baseline_masks(e, 1.5)["any_spike"]
    out = {"n_spike": int(spike.sum()), "behavior": e.loc[spike, "behavior"].value_counts().to_dict(), "by_score": {}}
    for t in TYPES:
        pct = scores["pct_" + t].to_numpy(float)
        beh = (e["behavior"] == TYPES[t]).to_numpy()
        m = spike & ~np.isnan(pct)
        hi = m & (pct >= STRATA_PCT)
        lo = m & (pct < STRATA_PCT)
        out["by_score"][t] = {
            "all": {"n": int(m.sum()), "confirmed": int((m & beh).sum())},
            "high": {"n": int(hi.sum()), "confirmed": int((hi & beh).sum())},
            "low": {"n": int(lo.sum()), "confirmed": int((lo & beh).sum())},
        }
    return out


def december_table(f: pd.DataFrame, e: pd.DataFrame, scores: pd.DataFrame) -> pd.DataFrame:
    d = scores.merge(e[["date", "behavior", "total_flow_yi", "hs300_ret1", "hs300_ret20", "vol_ratio_t0", "flow_zscore"]], on="date")
    d = d.merge(f[["date", "y_t0_defense", "y_t0_offense", "y_t0_reduce"]], on="date")
    return d[d["date"] >= "2026-12-01"].reset_index(drop=True)


# ---------------------------------------------------------------------------
# 报告
# ---------------------------------------------------------------------------
def build_report(f, e, scores, aucs, mis, sa, sb, spike_info, dec, check, meta) -> str:
    L: List[str] = []
    A = L.append
    A("# 国家队 ETF 事件预兆打分与预警增益评估")
    A("")
    A(f"- 样本：{f['date'].iloc[0]} 至 {f['date'].iloc[-1]}，共 {len(f)} 个交易日。")
    A(f"- 输入：{q('output/precursor_features/features_daily.csv')}（sha256 {q(meta['features_sha'][:12])}）、{q('output/backtest_events.csv')}（sha256 {q(meta['events_sha'][:12])}）。")
    A("- 标签：与 backtest.py 相同的 5 日冷却独立事件。防守托底 "
      f"{int(f['y_t0_defense'].sum())} 次，进攻性买入 {int(f['y_t0_offense'].sum())} 次，高位减持 {int(f['y_t0_reduce'].sum())} 次。")
    A(f"- 零前视偏差校验：{'通过' if check['passed'] else '未通过'}，截断到 {check['n_dates']} 个目标日、共 {check['checks']} 项比对；"
      f"反向检验（故意改用全样本均值方差）{check['leak_detected']}/{check['leak_trials']} 次被识别为不一致。")
    A("- 本模块为独立研究，不改动 monitor.py、classifier.py 等生产文件。")
    A("")
    A("## 0. 结论摘要")
    A("")
    for line in meta["summary_lines"]:
        A(line)
    A("")
    A("## 1. 口径")
    A("")
    A("- **可知时点。** 特征表第 T0 行的特征截至 T-1 收盘。滚动标准化取截至第 T0 行（含）的过去 252 行，min_periods=60，因此只用 T-1 及更早的信息；不用全样本均值方差，也不用未来分位数。")
    A("- **标准化。** 每个成分 z = clip((x − 滚动均值) / 滚动标准差, −3, 3)，乘以先验方向后等权平均。任一成分缺失则该日预兆分为空。滚动分位是当前预兆分在过去 252 个有效预兆分（含当日）中 ≤ 自身的比例。")
    A("- **零权重拟合。** 方向来自此前的单特征分析，权重全部相等，没有回归系数。")
    A("- **场景 B 的放量是日度代理。** 用 T0 核心池全日成交额 / 此前 20 日成交额中位数 ≥ 1.5（或 ≥ 2.0）代替盘中分钟级放量。真实盘中预警看的是单只 ETF 的连续极值分钟簇或同进度量比，并要求至少 3 家管理人或 4 只 ETF 同步；日度代理既看不到分钟簇，也不看同步家数，不能等同于分钟级预警。")
    A("- **场景 B 的确认口径。** 主口径是 T0 盘后 behavior 等于预警所指类型（包括冷却期内的重复触发，因为它们仍是真实的大额同步申赎）；另给独立事件口径。")
    A("")

    A("## 2. 预兆分配方与区分度")
    A("")
    for t, name in TYPES.items():
        A(f"### {name}")
        A("")
        A("配方：" + "、".join(f"{q(c)} ({'+' if d > 0 else '−'}1)" for c, d in RECIPES[t]))
        A("")
        A("| 版本 | T0 AUC 全样本 | T0 AUC 2020-2023 | T0 AUC 2024-2026 | 3日 AUC 全样本 | 3日 AUC 2024-2026 |")
        A("| :--- | ---: | ---: | ---: | ---: | ---: |")
        for v, r in aucs[t].items():
            label = {"selected": "**最终配方**"}.get(v, v.replace("single:", "单特征 "))
            if v.startswith("single:"):
                label += "（已按方向翻转）"
            A(f"| {label} | {_r(r['y_t0']['全样本']['auc'])} | {_r(r['y_t0']['2020-2023']['auc'])} | {_r(r['y_t0']['2024-2026']['auc'])} "
              f"| {_r(r['y_3d']['全样本']['auc'])} | {_r(r['y_3d']['2024-2026']['auc'])} |")
        A("")
        A("组合内部两两互信息（5 分位分箱，Miller-Madow 修正）：")
        A("")
        A("| 版本 | 特征 A | 特征 B | MI (bits) | NMI | Spearman |")
        A("| :--- | :--- | :--- | ---: | ---: | ---: |")
        for v, pairs in mis[t].items():
            for p in pairs:
                A(f"| {'最终配方' if v == 'selected' else v} | {q(p['a'])} | {q(p['b'])} | {_r(p['mi'])} | {_r(p['nmi'])} | {p['rho']:+.3f} |")
        A("")

    A("## 3. 场景 A：独立“明日黄灯”")
    A("")
    A("亮灯日的预兆分只用截至前一日收盘的数据，所以可以在 T0 开盘前给出。年均亮灯 = 亮灯天数 / (可打分交易日 / 242)。"
      "“每次命中需亮灯” = 1 / 次日命中率。基准为同一可打分区间内的事件日占比。召回的分母是该区间内的独立事件数（3 日口径为 3 日标签为正的天数）。")
    A("")
    for t, name in TYPES.items():
        A(f"### {name}")
        A("")
        A("| 规则 | 区间 | 亮灯天数 | 年均亮灯 | 次日命中/事件 | 次日命中率 | 次日召回 | 次日基准 | 次日提升 | 每次命中需亮灯 | 3日内命中率 | 3日内召回 | 3日内提升 |")
        A("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for rule, _, _ in LIGHT_RULES:
            for sg in ["全样本", "2020-2023", "2024-2026"]:
                r = sa[t][rule][sg]
                A(f"| {rule} | {sg} | {r['n_lit']} | {_r(r['per_year'], 1)} | {r['hit_next']}/{r['events']} | {_pct(r['precision_next'])} | "
                  f"{_pct(r['recall_next'], 0)} | {_pct(r['base_next'])} | {_r(r['lift_next'], 1)}x | {_r(r['alerts_per_hit'], 1)} | "
                  f"{_pct(r['precision_3d'])} | {_pct(r['recall_3d'], 0)} | {_r(r['lift_3d'], 1)}x |")
        A("")

    A("## 4. 场景 B：叠加 T0 放量代理，对盘中预警做分层")
    A("")
    A("基线：日度放量代理 + T0 沪深300 方向。防守 = 放量且沪深300 ≤ −0.3%；进攻 = 放量且沪深300 ≥ +0.3%；"
      "减持 = 放量且（沪深300 ≥ 0 或近 20 日上涨），因为盘中逻辑本身不区分减持。")
    A(f"分层：基线触发时，若对应类型的 T-1 预兆分滚动分位 ≥ {STRATA_PCT:.2f}（过去一年前 20%）记为高置信，否则低置信。信号只分层，不丢弃。")
    A("“覆盖真实事件”的分母是该区间内盘后被判为该类型的全部交易日（含冷却期内重复触发）。")
    A("")
    for k in VOL_THRESHOLDS:
        A(f"### 放量代理 ≥ {k} 倍")
        A("")
        A("| 类型 | 区间 | 组 | 预警天数 | 盘后确认 | 精准率 | 覆盖真实事件 | 召回 | 独立事件口径精准率 |")
        A("| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
        for t, name in TYPES.items():
            for sg in ["全样本", "2020-2023", "2024-2026"]:
                r = sb[str(k)][t][f"pct>={STRATA_PCT:.2f}"][sg]
                for g, lab in [("baseline", "基线全部"), ("high", "高置信"), ("low", "低置信")]:
                    x = r[g]
                    xi = r[g + "_indep"]
                    A(f"| {name} | {sg} | {lab} | {x['alerts']} | {x['confirmed']} | {_pct(x['precision'])} | {x['confirmed']}/{x['events']} | "
                      f"{_pct(x['recall'], 0)} | {_pct(xi['precision'])} |")
        A("")
        A(f"更严格分层（预兆分位 ≥ {STRATA_PCT_ALT:.2f}）对照，全样本：")
        A("")
        A("| 类型 | 基线精准率 | 高置信精准率 | 低置信精准率 | 高置信预警天数 | 高置信召回 |")
        A("| :--- | ---: | ---: | ---: | ---: | ---: |")
        for t, name in TYPES.items():
            r = sb[str(k)][t][f"pct>={STRATA_PCT_ALT:.2f}"]["全样本"]
            A(f"| {name} | {_pct(r['baseline']['precision'])} | {_pct(r['high']['precision'])} | {_pct(r['low']['precision'])} | "
              f"{r['high']['alerts']} | {_pct(r['high']['recall'], 0)} |")
        A("")

    A("### 放量日（≥ 1.5 倍）的盘后构成")
    A("")
    A(f"放量日共 {spike_info['n_spike']} 天，盘后分类：" + "，".join(f"{k} {v} 天" for k, v in spike_info["behavior"].items()) + "。")
    A("")
    A("| 类型 | 全部放量日确认率 | 该类型预兆分位 ≥ 0.80 | 预兆分位 < 0.80 |")
    A("| :--- | ---: | ---: | ---: |")
    for t, name in TYPES.items():
        s = spike_info["by_score"][t]

        def fr(x):
            return f"{x['confirmed']}/{x['n']} ({_pct(x['confirmed'] / x['n'] if x['n'] else np.nan)})"
        A(f"| {name} | {fr(s['all'])} | {fr(s['high'])} | {fr(s['low'])} |")
    A("")

    A("## 5. 场景 C：2026 年 12 月逐日")
    A("")
    A("预兆分与分位位于 T0 行，含义是“截至前一交易日收盘，对 T0 当日的预兆”。成交倍数为 T0 日度放量代理。")
    A("")
    A("| 日期 | 防守分 | 防守分位 | 进攻分 | 进攻分位 | 减持分 | 减持分位 | 盘后 behavior | 合计净申赎(亿) | 沪深300 | 成交倍数 |")
    A("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- | ---: | ---: | ---: |")
    for _, r in dec.iterrows():
        A(f"| {r['date']} | {_r(r['score_defense'], 2)} | {_pct(r['pct_defense'], 0)} | {_r(r['score_offense'], 2)} | {_pct(r['pct_offense'], 0)} | "
          f"{_r(r['score_reduce'], 2)} | {_pct(r['pct_reduce'], 0)} | {r['behavior']} | {r['total_flow_yi']:+.2f} | {r['hs300_ret1']:+.2f}% | {_r(r['vol_ratio_t0'], 2)} |")
    A("")
    for line in meta["december_lines"]:
        A(line)
    A("")
    A("## 6. 接入建议")
    A("")
    for line in meta["advice_lines"]:
        A(line)
    A("")
    return "\n".join(L)


def _json_default(o):
    if isinstance(o, float) and np.isnan(o):
        return None
    if hasattr(o, "item"):
        return o.item()
    return str(o)


def main() -> None:
    f, e = load()
    e = add_volume_proxy(e)
    scores = compute_scores(f)
    check = lookahead_check(f, scores)
    if not check["passed"]:
        raise AssertionError(f"零前视偏差校验失败: {check['failures'][:5]}")

    aucs = auc_table(f, scores)
    mis = mi_table(f)
    sa = scenario_a(f, scores)
    sb = scenario_b(f, e, scores)
    spike_info = scenario_b_spike_days(f, e, scores)
    dec = december_table(f, e, scores)

    out = scores.merge(e[["date", "behavior", "total_flow_yi", "hs300_ret1", "hs300_ret20", "core_amount_yi", "vol_ratio_t0"]], on="date")
    out = out.merge(f[["date"] + [c for c in f.columns if c.startswith("y_")]], on="date")
    for t in TYPES:
        for rule, suffix, thr in LIGHT_RULES:
            tag = {"滚动分位 Top10%": "top10", "滚动分位 Top5%": "top5", "打分 >= 0.8": "ge08", "打分 >= 1.0": "ge10"}[rule]
            # 与场景 A 一致：只在滚动分位可得的日子上标记亮灯
            out["light_" + t + "_" + tag] = (light_mask(scores, t, suffix, thr) & scores["pct_" + t].notna().to_numpy()).astype(int)
        pct = scores["pct_" + t].to_numpy(float)
        out["strata_high_" + t] = (~np.isnan(pct) & (pct >= STRATA_PCT)).astype(int)
    for k in VOL_THRESHOLDS:
        bm = baseline_masks(e, k)
        for t in TYPES:
            out[f"vol{k}_baseline_" + t] = bm[t].astype(int)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out.to_csv(SCORES_CSV, index=False, float_format="%.6f")

    meta = {
        "features_sha": _sha256(FEATURES_CSV),
        "events_sha": _sha256(EVENTS_CSV),
        "summary_lines": SUMMARY_LINES,
        "december_lines": DECEMBER_LINES,
        "advice_lines": ADVICE_LINES,
    }
    summary = {"lookahead": {k: v for k, v in check.items() if k != "failures"}, "auc": aucs, "mi": mis,
               "scenario_a": sa, "scenario_b": sb, "spike_days": spike_info,
               "december": dec.to_dict(orient="records"), "latest_state": latest_precursor_state(f)}
    SUMMARY_JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=_json_default), encoding="utf-8")
    REPORT_MD.write_text(build_report(f, e, scores, aucs, mis, sa, sb, spike_info, dec, check, meta), encoding="utf-8")
    print(json.dumps({"lookahead": summary["lookahead"], "latest": summary["latest_state"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()


# ---------------------------------------------------------------------------
# 线上接入：用截至 T_last 的盘后数据，给下一交易日 T_next 打预兆分
# ---------------------------------------------------------------------------
SCORE_KEYS = {"defense": "defense", "offense": "offense", "sell": "reduce"}
TYPE_LABEL_CN = {"defense": "防守托底", "offense": "进攻性买入", "sell": "高位减持"}
HIGH_CONF_PCT = 80.0
HOT_PCT = 90.0
PANEL_START = "2020-01-02"
_PLACEHOLDER_DATE = "9999-12-31"


def normalize_date(d) -> str:
    """把 'YYYYMMDD' / 'YYYY-MM-DD' / Timestamp 统一成 'YYYY-MM-DD'。无法解析时返回空串。"""
    if d is None:
        return ""
    s = str(d).strip()
    if not s or s.lower() in {"nan", "nat", "none"}:
        return ""
    if len(s) == 8 and s.isdigit():
        return f"{s[:4]}-{s[4:6]}-{s[6:]}"
    try:
        return pd.Timestamp(s[:10]).strftime("%Y-%m-%d")
    except Exception:
        return ""


def _unavailable(reason: str, as_of: str = "") -> dict:
    return {"available": False, "reason": reason, "as_of_eod_date": as_of, "scores": {},
            "outlook_line": f"明日三类观察热度：暂不可用（{reason}）"}


def heat_label(pct: float) -> str:
    """分位（0..100）对应的热度描述。"""
    if pct < 50.0:
        return "偏低"
    if pct < HIGH_CONF_PCT:
        return "一般"
    if pct < HOT_PCT:
        return "较高"
    return "高"


def _resolve_data_dir(data_dir) -> Path:
    p = Path(data_dir) if data_dir is not None else ROOT / "data"
    if not (p / "etf_shares_daily.csv").exists() and (p / "data" / "etf_shares_daily.csv").exists():
        p = p / "data"
    return p


def _read_eod_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"code": str, "date": str})
    df["date"] = df["date"].map(normalize_date)
    return df


def build_live_panel(data_dir=None, as_of_before_date=None) -> Tuple[pd.DataFrame, Dict[str, pd.DataFrame], str]:
    """从盘后 CSV 重建日度面板（与 backtest.py 同口径），只保留 date < as_of_before_date 的行。

    返回 (panel, idx, as_of_before 规范化日期)。文件缺失时抛 FileNotFoundError。
    """
    from classifier import build_daily_panel  # 延迟导入，保持研究脚本导入轻量

    d = _resolve_data_dir(data_dir)
    need = ["etf_shares_daily.csv", "etf_prices_daily.csv", "index_sh000300.csv", "index_sh000001.csv",
            "index_sh000688.csv", "index_sh000852.csv", "index_sz399006.csv"]
    missing = [n for n in need if not (d / n).exists()]
    if missing:
        raise FileNotFoundError("缺少盘后数据文件：" + ", ".join(missing))
    cutoff = normalize_date(as_of_before_date) if as_of_before_date is not None else ""
    if as_of_before_date is not None and not cutoff:
        raise ValueError(f"无法解析 as_of_before_date={as_of_before_date!r}")

    shares = _read_eod_csv(d / "etf_shares_daily.csv")
    prices = _read_eod_csv(d / "etf_prices_daily.csv")
    idx = {k: _read_eod_csv(d / f"index_{k}.csv").sort_values("date").reset_index(drop=True)
           for k in ["sh000001", "sh000300", "sh000688", "sh000852", "sz399006"]}
    if cutoff:
        shares = shares[shares["date"] < cutoff]
        prices = prices[prices["date"] < cutoff]
        idx = {k: v[v["date"] < cutoff].reset_index(drop=True) for k, v in idx.items()}
    hs300 = idx["sh000300"]
    panel, _, _ = build_daily_panel(shares, prices, hs300)
    panel = panel[panel["date"] >= PANEL_START].sort_values("date").reset_index(drop=True)
    return panel, idx, cutoff


def compute_next_day_features(panel: pd.DataFrame, idx: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """在面板末尾追加一行占位日期，返回含“下一交易日”滞后特征行的特征表。

    面板最后一行日期为 T_last。占位行经 shift(1) 后，其 *_lag1 恰为 T_last 当日的原始盘后值，
    与 features_daily.csv 中 T_next 行（T_next 为 T_last 之后的下一个交易日）的特征一致。
    """
    from precursor_features import build_features

    p = panel.copy()
    placeholder = {c: np.nan for c in p.columns}
    placeholder["date"] = _PLACEHOLDER_DATE
    placeholder["behavior"] = ""
    p = pd.concat([p, pd.DataFrame([placeholder])], ignore_index=True)
    return build_features(p, idx).reset_index()


def compute_next_day_precursor(data_dir=None, as_of_before_date=None) -> dict:
    """给“最后一个可用盘后日 T_last 之后的下一个交易日”计算三类预兆分与滚动分位。

    * as_of_before_date=None：使用数据目录中全部盘后数据（盘后模式，T_last = 最新盘后日）。
    * as_of_before_date=T_today：严格只用 date < T_today 的盘后数据（盘中模式，防止当日盘后数据泄漏）。
    * 标准化：追加行的特征用截至该行（含）过去 252 行的均值/标准差（min_periods=60，截尾 [-3, 3]），
      即原始盘后值截至 T_last 的窗口；分位在截至该行（含）过去 252 个有效预兆分中排名。
    * 数据缺失或不足 60 个交易日时返回 {"available": False, "reason": ...}，不抛异常。
    """
    try:
        panel, idx, cutoff = build_live_panel(data_dir, as_of_before_date)
    except FileNotFoundError as e:
        return _unavailable(str(e))
    except Exception as e:  # 数据损坏等
        return _unavailable(f"读取盘后数据失败：{type(e).__name__}: {e}")
    try:
        n = len(panel)
        if n < MIN_PERIODS:
            last = str(panel["date"].iloc[-1]) if n else ""
            return _unavailable(f"可用盘后交易日仅 {n} 个，少于 {MIN_PERIODS} 个", last)
        feats = compute_next_day_features(panel, idx)
        scores = compute_scores(feats)
        row = scores.iloc[-1]
        last = str(panel["date"].iloc[-1])
        out_scores = {}
        for key, t in SCORE_KEYS.items():
            sc, pc = row["score_" + t], row["pct_" + t]
            if pd.isna(sc) or pd.isna(pc):
                return _unavailable("预兆分成分缺失，无法计算", last)
            pct = round(float(pc) * 100.0, 10)
            out_scores[key] = {
                "score": round(float(sc), 12),
                "pct": pct,
                "high_confidence": bool(pct >= HIGH_CONF_PCT),
                "hot": bool(pct >= HOT_PCT),
                "heat": heat_label(pct),
            }
        parts = [f"{TYPE_LABEL_CN[k]} {out_scores[k]['pct']:.0f}%（{out_scores[k]['heat']}）" for k in SCORE_KEYS]
        return {
            "available": True,
            "as_of_eod_date": last,
            "as_of_before_date": cutoff or None,
            "history_rows": int(n),
            "scores": out_scores,
            "outlook_line": f"明日三类观察热度（截至 {last}）：" + " | ".join(parts),
            "note": "预兆分只用截至 " + last + " 收盘的盘后数据，滚动 252 日标准化，零权重拟合；仅作观察热度参考。",
        }
    except Exception as e:
        return _unavailable(f"预兆分计算失败：{type(e).__name__}: {e}")


# ---------------------------------------------------------------------------
# 盘中预警的预兆分层（只标注 / 调整置信度，不改变 triggered 与推送逻辑）
# ---------------------------------------------------------------------------
BEHAVIOR_DEFENSE_CN = "防守托底型"
BEHAVIOR_OFFENSE_CN = "进攻性买入型"
BEHAVIOR_REDUCE_CN = "高位减持调节型"


def _fmt_pct(p) -> str:
    return "—" if p is None else f"{float(p):.0f}%"


def hs300_direction(pct_chg) -> str:
    try:
        v = float(pct_chg)
    except Exception:
        return "未知"
    if v > 0.05:
        return "上涨"
    if v < -0.05:
        return "下跌"
    return "平盘"


def stratify_intraday_signal(signal: dict, precursor: dict) -> dict:
    """把预兆状态附加到盘中信号上，返回新的 dict（不修改入参，不改动任何原有键的值）。

    新增键：precursor, base_alert_level, precursor_alert_level。
    * 防守托底型且 triggered：defense.pct >= 80 → HIGH（预兆确认）；< 80 → HIGH 降为 MEDIUM。
    * 进攻性买入型：只标注 offense.pct，不降级、不过滤。
    * 其他触发的同步放量：保持原级别，仅标注三类分位。
    * 高位减持盲区：triggered 且 sell.pct >= 80 → sell_risk_flag=True，并给出风险提示行。
    """
    out = dict(signal)
    base_level = str(signal.get("alert_level", ""))
    triggered = bool(signal.get("triggered", False))
    behavior = str(signal.get("behavior", ""))
    hs_dir = hs300_direction(signal.get("hs300_pct_chg"))
    hs_txt = f"沪深300 {float(signal.get('hs300_pct_chg') or 0.0):+.2f}%（{hs_dir}）"

    pre = {
        "available": bool(precursor.get("available", False)),
        "as_of_eod_date": precursor.get("as_of_eod_date", ""),
        "scores": precursor.get("scores", {}) or {},
    }
    adj_level = base_level
    sell_flag = False
    sell_line = ""
    notes = []

    if not pre["available"]:
        reason = precursor.get("reason", "未知原因")
        pre["reason"] = reason
        notes.append(f"预兆分不可用（{reason}），维持原始级别 {base_level}")
        action = "unavailable"
    else:
        sc = pre["scores"]
        d_pct, o_pct, s_pct = sc["defense"]["pct"], sc["offense"]["pct"], sc["sell"]["pct"]
        trio = f"防守 {_fmt_pct(d_pct)} | 进攻 {_fmt_pct(o_pct)} | 高位减持 {_fmt_pct(s_pct)}"
        action = "none"
        if not triggered:
            notes.append(f"未触发同步放量，不做分层；预兆分位：{trio}")
        elif behavior == BEHAVIOR_DEFENSE_CN:
            if d_pct >= HIGH_CONF_PCT:
                adj_level = "HIGH"
                action = "confirmed_high"
                notes.append(f"防守预兆分位 {_fmt_pct(d_pct)} ≥ 80%，预兆确认，维持 HIGH")
            else:
                action = "downgraded" if base_level == "HIGH" else "low_precursor"
                adj_level = "MEDIUM" if base_level == "HIGH" else base_level
                notes.append(f"防守预兆分位 {_fmt_pct(d_pct)} < 80%，由 {base_level} 降级为 {adj_level}"
                             if base_level == "HIGH" else
                             f"防守预兆分位 {_fmt_pct(d_pct)} < 80%，预兆不支持，维持 {base_level}")
        elif behavior == BEHAVIOR_OFFENSE_CN:
            action = "annotated_only"
            notes.append(f"进攻预兆分位 {_fmt_pct(o_pct)}（进攻性买入只标注、不降级不过滤），维持 {base_level}")
        else:
            action = "annotated_only"
            notes.append(f"盘中判定为{behavior}，维持 {base_level}；预兆分位：{trio}")
        if triggered and s_pct >= HIGH_CONF_PCT:
            sell_flag = True
            extra = "，沪深300未明显下跌，更符合高位减持的历史背景" if hs_dir in ("上涨", "平盘") else "，但沪深300当日下跌，需结合盘后份额确认"
            sell_line = f"高位减持风险提示：高位减持预兆分位 {_fmt_pct(s_pct)} ≥ 80%，放量需警惕高位减持调节（{hs_txt}{extra}）"

    pre["base_alert_level"] = base_level
    pre["precursor_alert_level"] = adj_level
    pre["confidence_adjustment"] = {
        "applied": bool(adj_level != base_level),
        "action": action,
        "base_alert_level": base_level,
        "precursor_alert_level": adj_level,
    }
    pre["sell_risk_flag"] = sell_flag
    pre["sell_risk_line"] = sell_line
    pre["hs300_direction"] = hs_dir
    pre["note"] = "；".join(notes)
    if pre["available"]:
        pre["summary_line"] = (
            f"预兆分层（截至 {pre['as_of_eod_date']} 盘后）：原始 {base_level} → 预兆调整 {adj_level}；"
            f"防守 {_fmt_pct(pre['scores']['defense']['pct'])} | 进攻 {_fmt_pct(pre['scores']['offense']['pct'])} | "
            f"高位减持 {_fmt_pct(pre['scores']['sell']['pct'])}。{pre['note']}"
        )
    else:
        pre["summary_line"] = "预兆分层：" + pre["note"]
    out["precursor"] = pre
    out["base_alert_level"] = base_level
    out["precursor_alert_level"] = adj_level
    return out
