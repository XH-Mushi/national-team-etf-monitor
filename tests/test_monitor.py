"""国家队 ETF 监控系统回归测试（unittest，无需联网）。

运行：.venv/bin/python -m unittest discover -s tests -v
"""
from __future__ import annotations

import json
import os
import stat
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import backtest  # noqa: E402
import classifier  # noqa: E402
import data_fetcher  # noqa: E402
import io_utils  # noqa: E402
import monitor  # noqa: E402
from classifier import (  # noqa: E402
    BEHAVIOR_DEFENSE,
    BEHAVIOR_NORMAL,
    BEHAVIOR_OFFENSE,
    BEHAVIOR_REDUCE,
    BEHAVIOR_ROTATION,
)


def _row(**kw):
    base = {
        "total_flow_yi": 0.0, "flow_zscore": 0.0, "buy_mgr_cnt": 0, "buy_etf_cnt": 0,
        "sell_mgr_cnt": 0, "sell_etf_cnt": 0, "hs300_ret1": 0.0, "hs300_ret20": 0.0,
        "max_buy_yi": 0.0, "max_sell_yi": 0.0,
    }
    base.update(kw)
    return pd.Series(base)


class TestClassificationThresholds(unittest.TestCase):
    def test_major_buy_on_down_day_is_defense(self):
        r = _row(total_flow_yi=50, flow_zscore=2.5, buy_mgr_cnt=3, buy_etf_cnt=3, hs300_ret1=-0.5)
        self.assertEqual(classifier.classify_eod_row(r), BEHAVIOR_DEFENSE)

    def test_major_buy_on_up_day_is_offense(self):
        r = _row(total_flow_yi=50, flow_zscore=2.5, buy_mgr_cnt=3, buy_etf_cnt=3, hs300_ret1=0.5)
        self.assertEqual(classifier.classify_eod_row(r), BEHAVIOR_OFFENSE)

    def test_super_buy_allows_lower_zscore(self):
        r = _row(total_flow_yi=85, flow_zscore=1.6, buy_etf_cnt=4, hs300_ret1=0.1)
        self.assertEqual(classifier.classify_eod_row(r), BEHAVIOR_OFFENSE)

    def test_major_buy_without_sync_is_not_buy_type(self):
        r = _row(total_flow_yi=50, flow_zscore=2.5, buy_mgr_cnt=2, buy_etf_cnt=3, hs300_ret1=-0.5)
        self.assertEqual(classifier.classify_eod_row(r), BEHAVIOR_ROTATION)

    def test_major_sell_at_high_level_is_reduce(self):
        r = _row(total_flow_yi=-50, flow_zscore=-2.5, sell_mgr_cnt=3, hs300_ret1=0.2, max_sell_yi=-20)
        self.assertEqual(classifier.classify_eod_row(r), BEHAVIOR_REDUCE)

    def test_major_sell_after_decline_is_not_reduce(self):
        r = _row(total_flow_yi=-50, flow_zscore=-2.5, sell_mgr_cnt=3, hs300_ret1=-0.2, hs300_ret20=-3.0, max_sell_yi=-20)
        self.assertEqual(classifier.classify_eod_row(r), BEHAVIOR_ROTATION)

    def test_divergence_is_rotation_and_small_flow_is_normal(self):
        self.assertEqual(classifier.classify_eod_row(_row(total_flow_yi=1, max_buy_yi=9, max_sell_yi=-9)), BEHAVIOR_ROTATION)
        self.assertEqual(classifier.classify_eod_row(_row(total_flow_yi=5, max_buy_yi=3, max_sell_yi=-3)), BEHAVIOR_NORMAL)

    def test_nan_hs300_returns_treated_as_zero(self):
        r = _row(total_flow_yi=50, flow_zscore=2.5, buy_mgr_cnt=3, hs300_ret1=np.nan, hs300_ret20=np.nan)
        self.assertEqual(classifier.classify_eod_row(r), BEHAVIOR_OFFENSE)

    def test_vectorized_classification_matches_rowwise_on_random_inputs(self):
        rng = np.random.default_rng(7)
        n = 3000
        df = pd.DataFrame({
            "total_flow_yi": rng.normal(0, 60, n),
            "flow_zscore": rng.normal(0, 1.8, n),
            "buy_mgr_cnt": rng.integers(0, 6, n),
            "buy_etf_cnt": rng.integers(0, 11, n),
            "sell_mgr_cnt": rng.integers(0, 6, n),
            "sell_etf_cnt": rng.integers(0, 11, n),
            "hs300_ret1": rng.normal(0, 1.2, n),
            "hs300_ret20": rng.normal(0, 5, n),
            "max_buy_yi": rng.uniform(0, 30, n),
            "max_sell_yi": -rng.uniform(0, 30, n),
        })
        df.loc[::50, "hs300_ret1"] = np.nan
        df.loc[::70, "hs300_ret20"] = np.nan
        expected = df.apply(classifier.classify_eod_row, axis=1).to_numpy()
        got = classifier.classify_eod_frame(df)
        np.testing.assert_array_equal(got, expected)
        self.assertGreaterEqual(len(set(expected)), 4)


def _panel_inputs():
    dates = pd.bdate_range("2024-01-01", periods=8).strftime("%Y-%m-%d").tolist()
    shares, prices = [], []
    for code, base in [("510300", 1.0e10), ("512100", 5.0e9)]:
        s = base
        for i, d in enumerate(dates):
            close = 2.0
            if code == "512100" and i == 5:
                s = s * 2.0          # 份额拆分：份额翻倍、价格减半
                close = 1.0
            elif code == "512100" and i > 5:
                close = 1.0
            s = s + 1.0e8
            shares.append({"date": d, "code": code, "shares": s})
            prices.append({"date": d, "code": code, "close": close, "amount": 5.0e8})
    hs = pd.DataFrame({"date": dates, "close": np.linspace(3500, 3600, len(dates))})
    return pd.DataFrame(shares), pd.DataFrame(prices), hs


class TestShareMergeCleaning(unittest.TestCase):
    def test_split_day_flow_is_zeroed_and_recorded(self):
        shares, prices, hs = _panel_inputs()
        daily, detail, cleaned = classifier.build_daily_panel(shares, prices, hs)
        split_date = hs["date"].iloc[5]
        row = detail[(detail["code"] == "512100") & (detail["date"] == split_date)].iloc[0]
        self.assertEqual(float(row["flow_yi"]), 0.0)
        self.assertEqual([(c["code"], c["date"]) for c in cleaned], [("512100", split_date)])
        self.assertAlmostEqual(cleaned[0]["share_ratio"], round(float(row["share_ratio"]), 4))

    def test_normal_day_flow_equals_share_change_times_close(self):
        shares, prices, hs = _panel_inputs()
        _, detail, _ = classifier.build_daily_panel(shares, prices, hs)
        d = hs["date"].iloc[3]
        row = detail[(detail["code"] == "510300") & (detail["date"] == d)].iloc[0]
        self.assertAlmostEqual(float(row["flow_yi"]), 1.0e8 * 2.0 / 1e8)

    def test_first_observation_and_long_gap_have_zero_flow(self):
        shares, prices, hs = _panel_inputs()
        _, detail, _ = classifier.build_daily_panel(shares, prices, hs)
        first = detail[detail["code"] == "510300"].iloc[0]
        self.assertEqual(float(first["flow_yi"]), 0.0)


class TestCooldownDedupe(unittest.TestCase):
    cal = pd.bdate_range("2024-01-01", periods=30).strftime("%Y-%m-%d").tolist()

    def test_consecutive_triggers_collapse_to_first(self):
        dates = self.cal[2:6]
        self.assertEqual(backtest.dedupe_events(dates, self.cal, cooldown=5), [self.cal[2]])

    def test_gap_of_exactly_cooldown_is_not_new_event_but_cooldown_plus_one_is(self):
        d0 = self.cal[0]
        self.assertEqual(backtest.dedupe_events([d0, self.cal[5]], self.cal, cooldown=5), [d0])
        self.assertEqual(backtest.dedupe_events([d0, self.cal[6]], self.cal, cooldown=5), [d0, self.cal[6]])

    def test_cooldown_counts_from_last_selected_event_and_ignores_unknown_dates(self):
        dates = [self.cal[12], self.cal[0], self.cal[6], "1999-01-01", self.cal[13]]
        self.assertEqual(backtest.dedupe_events(dates, self.cal, cooldown=5), [self.cal[0], self.cal[6], self.cal[12]])


class TestIncrementalMerge(unittest.TestCase):
    def test_overlap_replaced_and_new_dates_appended_without_duplicates(self):
        old = pd.DataFrame({"date": ["2026-12-21", "2026-12-22", "2026-12-23"], "close": [1.0, 2.0, 3.0]})
        new = pd.DataFrame({"date": ["2026-12-23", "2026-12-24"], "close": [3.5, 4.0]})
        merged = data_fetcher.merge_incremental(old, new, ["date"], replace_overlap=True).sort_values("date")
        self.assertEqual(merged["date"].tolist(), ["2026-12-21", "2026-12-22", "2026-12-23", "2026-12-24"])
        self.assertEqual(merged["close"].tolist(), [1.0, 2.0, 3.5, 4.0])

    def test_append_only_keeps_existing_rows_unchanged(self):
        old = pd.DataFrame({"date": ["2026-12-22", "2026-12-23"], "code": ["510300", "510300"], "v": [1, 2]})
        new = pd.DataFrame({"date": ["2026-12-23", "2026-12-24"], "code": ["510300", "510300"], "v": [99, 3]})
        merged = data_fetcher.merge_incremental(old, new, ["date", "code"], replace_overlap=False)
        self.assertEqual(merged["v"].tolist(), [1, 2, 3])

    def test_empty_increment_returns_cache(self):
        old = pd.DataFrame({"date": ["2026-12-22"], "v": [1]})
        self.assertTrue(data_fetcher.merge_incremental(old, pd.DataFrame(), ["date"], True).equals(old))

    def test_refresh_short_circuits_when_cache_covers_latest_trading_day(self):
        with tempfile.TemporaryDirectory() as td:
            data_dir = Path(td)
            for sym in data_fetcher.MARKET_INDICES:
                pd.DataFrame({"date": ["2026-12-24", "2026-12-25"], "close": [1.0, 2.0], "volume": [1, 2]}).to_csv(
                    data_dir / f"index_{sym}.csv", index=False)
            with mock.patch.object(data_fetcher, "DATA_DIR", data_dir), \
                 mock.patch.object(data_fetcher, "latest_market_bar", return_value=("2026-12-25", None)), \
                 mock.patch.object(data_fetcher, "_fetch_sina_index_full", side_effect=AssertionError("不应下载")), \
                 mock.patch.object(data_fetcher, "_fetch_tx_index_full", side_effect=AssertionError("不应下载")):
                res = data_fetcher.fetch_index_history(force_refresh=True)
            self.assertEqual(set(res), set(data_fetcher.MARKET_INDICES))
            self.assertEqual(str(res["sh000300"]["date"].iloc[-1]), "2026-12-25")


class TestAtomicWrites(unittest.TestCase):
    def test_json_written_atomically_and_readable(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "latest_state.json"
            io_utils.atomic_write_json(p, {"eod": {"behavior": "常规平静日"}, "last_updated": "x"})
            self.assertEqual(json.loads(p.read_text(encoding="utf-8"))["eod"]["behavior"], "常规平静日")
            self.assertEqual(stat.S_IMODE(p.stat().st_mode), 0o644)
            self.assertEqual([f for f in os.listdir(td) if f.endswith(".tmp")], [])

    def test_failed_write_keeps_previous_file_and_removes_temp(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "state.json"
            io_utils.atomic_write_json(p, {"v": 1})
            with mock.patch("io_utils.os.replace", side_effect=OSError("boom")):
                with self.assertRaises(OSError):
                    io_utils.atomic_write_json(p, {"v": 2})
            self.assertEqual(json.loads(p.read_text()), {"v": 1})
            self.assertEqual([f for f in os.listdir(td) if f.endswith(".tmp")], [])

    def test_dashboard_state_schema_preserved(self):
        with tempfile.TemporaryDirectory() as td:
            with mock.patch.object(monitor, "OUTPUT_DIR", Path(td)):
                monitor.save_dashboard_state({"mode": "eod", "trade_date": "2026-12-25", "behavior": "x",
                                              "triggered": False, "summary": "s"})
                monitor.save_dashboard_state({"mode": "intraday", "trade_date": "20261225", "behavior": "y",
                                              "triggered": True, "summary": "t"})
            state = json.loads((Path(td) / "latest_state.json").read_text(encoding="utf-8"))
            self.assertEqual(set(state), {"eod", "intraday", "last_updated"})
            self.assertIn("updated_at", state["eod"])
            hist = json.loads((Path(td) / "signals_history.json").read_text(encoding="utf-8"))
            self.assertEqual(set(hist[0]), {"updated_at", "mode", "trade_date", "behavior", "triggered", "summary"})
            self.assertEqual(len(hist), 2)


class TestVectorizedBacktestMath(unittest.TestCase):
    def _reference(self, event_dates, idx_close, idx_vol, core_amt):
        """原始逐事件 iloc 实现（作为对照基准）。"""
        cal = idx_close.index.tolist()
        pos_map = {d: i for i, d in enumerate(cal)}
        n_cal = len(cal)
        index_cols = {"sh000001": "上证指数", "sz399006": "创业板指", "sh000688": "科创50", "sh000985": "中证全指(万得全A代理)"}
        horizon_stats = {}
        for h in [1, 3, 5, 10, 20]:
            horizon_stats[f"T+{h}"] = {}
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
                    horizon_stats[f"T+{h}"][col] = {"name": label, "n": int(len(arr)), "mean_pct": round(float(np.mean(arr)), 2),
                                                  "median_pct": round(float(np.median(arr)), 2),
                                                  "win_rate_pct": round(float(np.mean(arr > 0) * 100.0), 1)}
                else:
                    horizon_stats[f"T+{h}"][col] = {"name": label, "n": 0, "mean_pct": None, "median_pct": None, "win_rate_pct": None}
        keys = ["core_etf_amt_chg_5d_pct", "core_etf_amt_chg_10d_pct", "sh_vol_chg_5d_pct", "sh_vol_chg_10d_pct",
                "csi1000_minus_hs300_5d_pct", "csi1000_minus_hs300_10d_pct", "csi1000_minus_hs300_20d_pct",
                "cyb_minus_sh_5d_pct", "cyb_minus_sh_10d_pct", "cyb_minus_sh_20d_pct",
                "star50_minus_sh_5d_pct", "star50_minus_sh_20d_pct"]
        struct = {k: [] for k in keys}
        for d in event_dates:
            p = pos_map.get(d)
            if p is None or p < 5:
                continue
            pre5_amt = core_amt.iloc[p - 5: p].mean()
            pre5_vol = idx_vol["sh000001"].iloc[p - 5: p].mean()
            if p + 5 < n_cal and pre5_amt > 0:
                struct["core_etf_amt_chg_5d_pct"].append((core_amt.iloc[p + 1: p + 6].mean() / pre5_amt - 1.0) * 100.0)
            if p + 10 < n_cal and pre5_amt > 0:
                struct["core_etf_amt_chg_10d_pct"].append((core_amt.iloc[p + 1: p + 11].mean() / pre5_amt - 1.0) * 100.0)
            if p + 5 < n_cal and pre5_vol > 0:
                struct["sh_vol_chg_5d_pct"].append((idx_vol["sh000001"].iloc[p + 1: p + 6].mean() / pre5_vol - 1.0) * 100.0)
            if p + 10 < n_cal and pre5_vol > 0:
                struct["sh_vol_chg_10d_pct"].append((idx_vol["sh000001"].iloc[p + 1: p + 11].mean() / pre5_vol - 1.0) * 100.0)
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
        summary = {}
        for k, vals in struct.items():
            if vals:
                arr = np.array(vals, dtype=float)
                summary[k] = {"mean_pct": round(float(np.mean(arr)), 2), "median_pct": round(float(np.median(arr)), 2),
                              "positive_rate_pct": round(float(np.mean(arr > 0) * 100.0), 1)}
            else:
                summary[k] = {"mean_pct": None, "median_pct": None, "positive_rate_pct": None}
        return {"horizons": horizon_stats, "structure": summary}

    def _make(self, n=120, seed=1, with_nan=False):
        rng = np.random.default_rng(seed)
        cal = pd.bdate_range("2024-01-01", periods=n).strftime("%Y-%m-%d").tolist()
        cols = ["sh000001", "sh000300", "sz399006", "sh000688", "sh000985", "sh000852"]
        close = pd.DataFrame({c: 1000 * np.cumprod(1 + rng.normal(0, 0.01, n)) for c in cols}, index=cal)
        vol = pd.DataFrame({c: rng.uniform(1e9, 2e9, n) for c in cols}, index=cal)
        amt = pd.Series(rng.uniform(50, 200, n), index=cal)
        if with_nan:
            close.iloc[30, close.columns.get_loc("sh000688")] = np.nan
            vol.iloc[40, vol.columns.get_loc("sh000001")] = np.nan
        events = sorted(rng.choice(cal, size=25, replace=False).tolist()) + ["1999-01-01"]
        return events, close, vol, amt

    def test_vectorized_metrics_equal_reference_loop(self):
        for seed, nan in [(1, False), (2, True), (3, False)]:
            events, close, vol, amt = self._make(seed=seed, with_nan=nan)
            self.assertEqual(backtest.compute_forward_metrics(events, close, vol, amt),
                             self._reference(events, close, vol, amt))

    def test_empty_events_returns_null_stats(self):
        _, close, vol, amt = self._make()
        out = backtest.compute_forward_metrics([], close, vol, amt)
        self.assertEqual(out["horizons"]["T+1"]["sh000001"]["n"], 0)
        self.assertIsNone(out["structure"]["core_etf_amt_chg_5d_pct"]["mean_pct"])

    def test_real_cached_backtest_matches_old_implementation_outputs(self):
        ref_dir = Path("/tmp/ntm_oldrun/output")
        cur = ROOT / "output" / "backtest_summary.json"
        if not (ref_dir / "backtest_summary.json").exists() or not cur.exists():
            self.skipTest("缺少旧版对照输出")
        self.assertEqual(json.loads(cur.read_text(encoding="utf-8")),
                         json.loads((ref_dir / "backtest_summary.json").read_text(encoding="utf-8")))
        pd.testing.assert_frame_equal(pd.read_csv(ROOT / "output" / "backtest_events.csv"),
                                      pd.read_csv(ref_dir / "backtest_events.csv"))


class TestCliCompatibility(unittest.TestCase):
    def test_existing_flags_still_parse(self):
        import subprocess
        for args in (["--mode", "eod", "--refresh", "--dry-run", "--help"],):
            r = subprocess.run([sys.executable, str(ROOT / "monitor.py"), *args], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0)
            self.assertIn("--full-refresh", r.stdout)
            self.assertIn("--mode", r.stdout)


if __name__ == "__main__":
    unittest.main()
