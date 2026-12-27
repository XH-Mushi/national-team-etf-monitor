"""预兆分接入 monitor / notifier 的集成测试（unittest，无需联网）。

运行：.venv/bin/python -m unittest discover -s tests -v

依赖本地 data/*.csv 或 output/precursor_features/precursor_scores_daily.csv 的用例，
在干净 checkout（无缓存数据）下会以 skipUnless 跳过；纯单元 / mock / 分层 /
格式化 / 回退测试始终运行。
"""
from __future__ import annotations

import hashlib
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import monitor  # noqa: E402
import notifier  # noqa: E402
import precursor_scorer as ps  # noqa: E402
from classifier import BEHAVIOR_DEFENSE, BEHAVIOR_OFFENSE, BEHAVIOR_ROTATION  # noqa: E402
from precursor_features import build_features  # noqa: E402

DATA = ROOT / "data"
SCORES_CSV = ROOT / "output" / "precursor_features" / "precursor_scores_daily.csv"
KEYMAP = {"defense": "defense", "offense": "offense", "sell": "reduce"}

HAS_LOCAL_DATA = DATA.is_dir() and any(DATA.glob("*.csv"))
HAS_SCORES_CSV = SCORES_CSV.is_file()
SKIP_NO_LOCAL_DATA = "需要本地 data/*.csv（gitignore，干净 checkout 无此缓存）"
SKIP_NO_SCORES_OR_DATA = (
    "需要本地 data/*.csv 与 output/precursor_features/precursor_scores_daily.csv"
)


def _full_precision_scores() -> pd.DataFrame:
    """用完整数据按研究口径重算逐日预兆分（precursor_scores_daily.csv 只保存 6 位小数）。"""
    panel, idx, _ = ps.build_live_panel(DATA)
    return ps.compute_scores(build_features(panel, idx).reset_index())


def _truncate_data(dst: Path, last: str | None = None, before: str | None = None, tail_rows: int | None = None) -> Path:
    dst.mkdir(parents=True, exist_ok=True)
    for f in DATA.glob("*.csv"):
        df = pd.read_csv(f, dtype=str)
        d = df["date"].map(ps.normalize_date)
        if last is not None:
            df = df[d <= last]
        if before is not None:
            df = df[d < before]
        if tail_rows is not None:
            keep = sorted(df["date"].map(ps.normalize_date).unique())[-tail_rows:]
            df = df[df["date"].map(ps.normalize_date).isin(keep)]
        df.to_csv(dst / f.name, index=False)
    return dst


def _md5(p: Path) -> str:
    return hashlib.md5(p.read_bytes()).hexdigest() if p.exists() else ""


@unittest.skipUnless(HAS_LOCAL_DATA and HAS_SCORES_CSV, SKIP_NO_SCORES_OR_DATA)
class TestNextDayPrecursorParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.full = _full_precision_scores()
        cls.csv = pd.read_csv(SCORES_CSV, dtype={"date": str})
        cls.dates = cls.full["date"].tolist()

    def _check(self, res: dict, target: str):
        self.assertTrue(res["available"], res)
        fr = self.full[self.full["date"] == target].iloc[0]
        cr = self.csv[self.csv["date"] == target].iloc[0]
        for k, t in KEYMAP.items():
            self.assertAlmostEqual(res["scores"][k]["score"], float(fr["score_" + t]), delta=1e-9)
            self.assertAlmostEqual(res["scores"][k]["pct"] / 100.0, float(fr["pct_" + t]), delta=1e-9)
            # 落盘 CSV 以 %.6f 写出，故只能核对到 5e-7
            self.assertAlmostEqual(res["scores"][k]["pct"] / 100.0, float(cr["pct_" + t]), delta=1e-6)

    def test_truncated_eod_matches_next_trading_day_row(self):
        for last in ["2021-06-15", "2023-12-29", "2024-09-25", "2025-12-31", "2026-12-18", "2026-12-23", "2026-12-24"]:
            i = self.dates.index(last)
            target = self.dates[i + 1]
            with self.subTest(last=last, target=target), tempfile.TemporaryDirectory() as td:
                res = ps.compute_next_day_precursor(_truncate_data(Path(td), last=last))
                self.assertEqual(res["as_of_eod_date"], last)
                self._check(res, target)

    def test_as_of_before_date_matches_that_days_row_even_if_later_rows_exist(self):
        for target in ["2024-01-02", "2026-10-15", "2026-12-23", "2026-12-25"]:
            for fmt in (target, target.replace("-", "")):
                with self.subTest(target=fmt):
                    res = ps.compute_next_day_precursor(DATA, as_of_before_date=fmt)
                    self._check(res, target)
                    self.assertLess(res["as_of_eod_date"], target)

    def test_strict_before_excludes_same_day_eod(self):
        # 盘中 2026-12-25：即使 CSV 已含 2026-12-25 盘后数据，也只能用到 2026-12-24
        res = ps.compute_next_day_precursor(DATA, as_of_before_date="2026-12-25")
        self.assertEqual(res["as_of_eod_date"], "2026-12-24")
        self.assertAlmostEqual(res["scores"]["defense"]["pct"], 30.5555555556, delta=1e-6)
        # 若错误地包含当日，结果会等于用 2026-12-25 盘后数据给下一交易日打的分
        leaked = ps.compute_next_day_precursor(DATA)
        self.assertEqual(leaked["as_of_eod_date"], "2026-12-25")
        self.assertNotAlmostEqual(leaked["scores"]["defense"]["score"], res["scores"]["defense"]["score"], delta=1e-6)
        # 截断文件与 as_of_before_date 两种方式结果一致
        with tempfile.TemporaryDirectory() as td:
            cut = ps.compute_next_day_precursor(_truncate_data(Path(td), before="2026-12-25"))
        for k in KEYMAP:
            self.assertEqual(cut["scores"][k], res["scores"][k])

    def test_weekend_as_of_before_uses_last_trading_day(self):
        res = ps.compute_next_day_precursor(DATA, as_of_before_date="2026-12-27")
        self.assertEqual(res["as_of_eod_date"], "2026-12-25")

    def test_flags_and_outlook_line(self):
        res = ps.compute_next_day_precursor(DATA)
        for k in KEYMAP:
            s = res["scores"][k]
            self.assertEqual(s["high_confidence"], s["pct"] >= 80.0)
            self.assertEqual(s["hot"], s["pct"] >= 90.0)
        self.assertTrue(res["outlook_line"].startswith("明日三类观察热度（截至 2026-12-25）：防守托底 "))
        self.assertIn(" | 进攻性买入 ", res["outlook_line"])
        self.assertIn(" | 高位减持 ", res["outlook_line"])

    def test_speed_under_half_second(self):
        import time
        ps.compute_next_day_precursor(DATA)
        t = time.perf_counter()
        ps.compute_next_day_precursor(DATA)
        self.assertLess(time.perf_counter() - t, 0.5)


class TestHeatLabels(unittest.TestCase):
    def test_heat_labels(self):
        self.assertEqual(ps.heat_label(49.9), "偏低")
        self.assertEqual(ps.heat_label(50.0), "一般")
        self.assertEqual(ps.heat_label(79.9), "一般")
        self.assertEqual(ps.heat_label(80.0), "较高")
        self.assertEqual(ps.heat_label(89.9), "较高")
        self.assertEqual(ps.heat_label(90.0), "高")


class TestGracefulFallback(unittest.TestCase):
    def test_missing_directory(self):
        res = ps.compute_next_day_precursor("/nonexistent/ntm-data")
        self.assertFalse(res["available"])
        self.assertIn("缺少", res["reason"])

    @unittest.skipUnless(HAS_LOCAL_DATA, SKIP_NO_LOCAL_DATA)
    def test_missing_one_file(self):
        with tempfile.TemporaryDirectory() as td:
            d = _truncate_data(Path(td))
            (d / "etf_shares_daily.csv").unlink()
            res = ps.compute_next_day_precursor(d)
        self.assertFalse(res["available"])
        self.assertIn("etf_shares_daily.csv", res["reason"])

    @unittest.skipUnless(HAS_LOCAL_DATA, SKIP_NO_LOCAL_DATA)
    def test_short_history(self):
        with tempfile.TemporaryDirectory() as td:
            d = _truncate_data(Path(td), tail_rows=40)
            res = ps.compute_next_day_precursor(d)
        self.assertFalse(res["available"])
        self.assertIn("少于 60", res["reason"])

    @unittest.skipUnless(HAS_LOCAL_DATA, SKIP_NO_LOCAL_DATA)
    def test_corrupt_file(self):
        with tempfile.TemporaryDirectory() as td:
            d = _truncate_data(Path(td))
            (d / "etf_prices_daily.csv").write_text("garbage\n", encoding="utf-8")
            res = ps.compute_next_day_precursor(d)
        self.assertFalse(res["available"])

    def test_monitor_attach_never_raises(self):
        sig = {"mode": "eod", "trade_date": "2026-12-25"}
        with mock.patch.object(monitor, "compute_next_day_precursor", side_effect=RuntimeError("boom")):
            monitor.attach_next_day_precursor(sig)
        self.assertFalse(sig["next_day_precursor"]["available"])
        intra = {"mode": "intraday", "trade_date": "20261225", "behavior": BEHAVIOR_DEFENSE,
                 "alert_level": "HIGH", "triggered": True, "hs300_pct_chg": -0.68}
        with mock.patch.object(monitor, "compute_next_day_precursor", side_effect=RuntimeError("boom")):
            out = monitor.attach_intraday_precursor(intra)
        self.assertEqual(out["alert_level"], "HIGH")
        self.assertFalse(out["precursor"]["available"])
        self.assertEqual(out["precursor_alert_level"], "HIGH")


def _intra(behavior, level, triggered=True, hs=-0.68, date="20261225"):
    return {"mode": "intraday", "trade_date": date, "behavior": behavior, "alert_level": level,
            "triggered": triggered, "summary": "s", "hs300_pct_chg": hs, "etf_details": []}


def _pre(defense, offense, sell, as_of="2026-12-24"):
    def one(p):
        return {"score": 0.0, "pct": p, "high_confidence": p >= 80, "hot": p >= 90, "heat": ps.heat_label(p)}
    return {"available": True, "as_of_eod_date": as_of, "scores": {"defense": one(defense), "offense": one(offense), "sell": one(sell)}}


class TestIntradayStratification(unittest.TestCase):
    @unittest.skipUnless(HAS_LOCAL_DATA, SKIP_NO_LOCAL_DATA)
    def test_defense_low_precursor_downgrades_high_to_medium_real_case(self):
        sig = _intra(BEHAVIOR_DEFENSE, "HIGH")
        out = monitor.attach_intraday_precursor(sig)
        pre = out["precursor"]
        self.assertTrue(pre["available"])
        self.assertEqual(pre["as_of_eod_date"], "2026-12-24")
        self.assertLess(pre["scores"]["defense"]["pct"], 80)
        self.assertEqual(out["alert_level"], "HIGH")          # 原有键不变
        self.assertEqual(out["base_alert_level"], "HIGH")
        self.assertEqual(out["precursor_alert_level"], "MEDIUM")
        self.assertTrue(pre["confidence_adjustment"]["applied"])
        self.assertIn("由 HIGH 降级为 MEDIUM", pre["note"])
        self.assertTrue(out["triggered"])
        for k, v in sig.items():
            self.assertEqual(out[k], v)
        _, body = notifier.format_signal_markdown(out)
        self.assertIn("预兆分层", body)
        self.assertIn("由 HIGH 降级为 MEDIUM", body)

    def test_defense_high_precursor_stays_high(self):
        out = ps.stratify_intraday_signal(_intra(BEHAVIOR_DEFENSE, "HIGH", date="20261015"), _pre(86.9, 91.3, 11.5))
        self.assertEqual(out["precursor_alert_level"], "HIGH")
        self.assertFalse(out["precursor"]["confidence_adjustment"]["applied"])
        self.assertIn("维持 HIGH", out["precursor"]["note"])

    @unittest.skipUnless(HAS_LOCAL_DATA, SKIP_NO_LOCAL_DATA)
    def test_defense_high_precursor_stays_high_real_data(self):
        real = monitor.attach_intraday_precursor(_intra(BEHAVIOR_DEFENSE, "HIGH", date="20261015"))
        self.assertGreaterEqual(real["precursor"]["scores"]["defense"]["pct"], 80)
        self.assertEqual(real["precursor_alert_level"], "HIGH")

    def test_defense_boundary_80_is_high(self):
        out = ps.stratify_intraday_signal(_intra(BEHAVIOR_DEFENSE, "HIGH"), _pre(80.0, 10, 10))
        self.assertEqual(out["precursor_alert_level"], "HIGH")

    def test_offense_low_precursor_annotated_not_downgraded(self):
        out = ps.stratify_intraday_signal(_intra(BEHAVIOR_OFFENSE, "HIGH", hs=0.8), _pre(30, 42.0, 20))
        self.assertEqual(out["alert_level"], "HIGH")
        self.assertEqual(out["precursor_alert_level"], "HIGH")
        self.assertFalse(out["precursor"]["confidence_adjustment"]["applied"])
        self.assertIn("进攻预兆分位 42%", out["precursor"]["note"])
        self.assertIn("不降级", out["precursor"]["note"])

    def test_rotation_trigger_keeps_level(self):
        out = ps.stratify_intraday_signal(_intra(BEHAVIOR_ROTATION, "MEDIUM", hs=0.0), _pre(30, 42.0, 20))
        self.assertEqual(out["precursor_alert_level"], "MEDIUM")

    def test_sell_risk_flag_on_triggered_spike(self):
        out = ps.stratify_intraday_signal(_intra(BEHAVIOR_ROTATION, "MEDIUM", hs=0.0), _pre(30, 42.0, 83.0))
        self.assertTrue(out["precursor"]["sell_risk_flag"])
        self.assertIn("高位减持风险提示：高位减持预兆分位 83% ≥ 80%", out["precursor"]["sell_risk_line"])
        self.assertIn("平盘", out["precursor"]["sell_risk_line"])
        _, body = notifier.format_signal_markdown(out)
        self.assertIn("高位减持风险提示", body)

    @unittest.skipUnless(HAS_LOCAL_DATA, SKIP_NO_LOCAL_DATA)
    def test_sell_risk_flag_on_triggered_spike_real_data(self):
        real = monitor.attach_intraday_precursor(_intra(BEHAVIOR_OFFENSE, "HIGH", hs=0.5, date="20261223"))
        self.assertEqual(real["precursor"]["as_of_eod_date"], "2026-12-22")
        self.assertGreaterEqual(real["precursor"]["scores"]["sell"]["pct"], 80)
        self.assertTrue(real["precursor"]["sell_risk_flag"])
        self.assertIn("上涨", real["precursor"]["sell_risk_line"])

    def test_sell_risk_notes_down_day_and_not_triggered(self):
        down = ps.stratify_intraday_signal(_intra(BEHAVIOR_DEFENSE, "HIGH", hs=-1.2), _pre(30, 42.0, 85.0))
        self.assertTrue(down["precursor"]["sell_risk_flag"])
        self.assertIn("下跌", down["precursor"]["sell_risk_line"])
        quiet = ps.stratify_intraday_signal(_intra(BEHAVIOR_ROTATION, "LOW", triggered=False), _pre(30, 42.0, 85.0))
        self.assertFalse(quiet["precursor"]["sell_risk_flag"])

    def test_unavailable_precursor_keeps_levels(self):
        out = ps.stratify_intraday_signal(_intra(BEHAVIOR_DEFENSE, "HIGH"), {"available": False, "reason": "x"})
        self.assertEqual(out["precursor_alert_level"], "HIGH")
        self.assertFalse(out["precursor"]["sell_risk_flag"])
        self.assertIn("不可用", out["precursor"]["note"])

    def test_intraday_missing_trade_date_still_excludes_today(self):
        captured = {}

        def fake(data_dir, as_of_before_date=None):
            captured["d"] = as_of_before_date
            return {"available": False, "reason": "t"}
        with mock.patch.object(monitor, "compute_next_day_precursor", side_effect=fake):
            monitor.attach_intraday_precursor(_intra(BEHAVIOR_DEFENSE, "HIGH", date=""))
        import datetime as dt
        self.assertEqual(captured["d"], dt.date.today().strftime("%Y-%m-%d"))


class TestEodOutlook(unittest.TestCase):
    @unittest.skipUnless(HAS_LOCAL_DATA, SKIP_NO_LOCAL_DATA)
    def test_eod_attach_and_format(self):
        sig = {"mode": "eod", "trade_date": "2026-12-25", "behavior": BEHAVIOR_ROTATION, "triggered": False,
               "summary": "s", "hs300_pct_chg": -0.68, "etf_details": []}
        monitor.attach_next_day_precursor(sig)
        nd = sig["next_day_precursor"]
        self.assertTrue(nd["available"])
        self.assertEqual(nd["as_of_eod_date"], "2026-12-25")
        self.assertEqual(set(nd["scores"]), {"defense", "offense", "sell"})
        self.assertIn("明日三类观察热度（截至 2026-12-25）", nd["outlook_line"])
        _, body = notifier.format_signal_markdown(sig)
        self.assertEqual(body.rstrip().splitlines()[-1], nd["outlook_line"])

    @unittest.skipUnless(HAS_LOCAL_DATA, SKIP_NO_LOCAL_DATA)
    def test_eod_caps_at_trade_date_when_data_newer(self):
        sig = {"mode": "eod", "trade_date": "2026-12-24"}
        monitor.attach_next_day_precursor(sig)
        self.assertEqual(sig["next_day_precursor"]["as_of_eod_date"], "2026-12-24")
        ref = ps.compute_next_day_precursor(DATA, as_of_before_date="2026-12-25")
        self.assertEqual(sig["next_day_precursor"]["scores"], ref["scores"])

    def test_old_signals_without_precursor_format_unchanged(self):
        sig = {"mode": "eod", "trade_date": "2026-12-25", "behavior": BEHAVIOR_ROTATION, "summary": "s"}
        _, body = notifier.format_signal_markdown(sig)
        self.assertNotIn("明日三类观察热度", body)


class TestDryRunDoesNotTouchEmailMarker(unittest.TestCase):
    def test_marker_untouched_by_formatting(self):
        marker = ROOT / "output" / "email_intraday_sent.txt"
        before = _md5(marker)
        sig = monitor.attach_intraday_precursor(_intra(BEHAVIOR_DEFENSE, "HIGH"))
        notifier.send_notifications(sig, dry_run=True)
        self.assertEqual(_md5(marker), before)


if __name__ == "__main__":
    unittest.main()
