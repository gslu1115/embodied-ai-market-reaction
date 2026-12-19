import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from fetch import prices
from market.events import (
    BASE,
    CALENDAR,
    CUTOFF,
    EVENT,
    MOMENTUM,
    POST,
    PRE,
    VOLATILITY,
    compute_panel,
    read_prices,
    verify_numeric,
)


class WindowTests(unittest.TestCase):
    def setUp(self):
        self.benchmark = pd.Series(100.0, index=CALENDAR)
        self.prices = pd.DataFrame({"a": 100.0, "b": 100.0}, index=CALENDAR)
        self.fields = pd.Series({"a": "qfqday", "b": "day"})

    def panel(self):
        return compute_panel(self.prices, self.benchmark, self.fields)

    def test_anchors(self):
        self.assertEqual((PRE[0], PRE[-1]), ("2026-10-12", CUTOFF))
        self.assertEqual((CALENDAR[25], POST[0]), (BASE, EVENT))
        self.assertEqual((POST[2], POST[4], POST[-1]), ("2026-11-19", "2026-11-23", "2026-12-14"))

    def test_sum_of_simple_daily_excess_not_compounded(self):
        self.prices.loc[POST[:3], "a"] = [110, 99, 108.9]
        self.benchmark.loc[POST[:3]] = [101, 102.01, 102.01]
        values = self.panel().windows.loc["a"]
        self.assertAlmostEqual(values["首日CAR"], 9)
        self.assertAlmostEqual(values["3日CAR"], 8)
        self.assertAlmostEqual(values["公告前5日CAR"], 0)

    def test_pre_window_and_late_boundary(self):
        self.prices.loc[CALENDAR[21:], "a"] *= 1.04
        self.prices.loc[POST[4] :, "a"] *= 1.08
        self.prices.loc[POST[5] :, "a"] *= 1.02
        values = self.panel().windows.loc["a"]
        np.testing.assert_allclose(values.to_numpy(), [4, 0, 0, 8, 10, 2], atol=1e-9)

    def test_gap_never_forward_fills_or_shifts_the_calendar(self):
        self.prices.loc[POST[1], "a"] = np.nan
        panel = self.panel()
        self.assertEqual(panel.daily.loc["a"].isna().sum(), 2)
        row = panel.windows.loc["a"]
        self.assertTrue(row[["3日CAR", "5日CAR", "20日CAR"]].isna().all())
        self.assertEqual(row["首日CAR"], 0)
        self.assertEqual(row["第6至20日CAR"], 0)
        self.prices.loc[POST[4], "a"] = np.nan
        self.assertTrue(pd.isna(self.panel().windows.loc["a", "第6至20日CAR"]))

    def test_pre_controls_do_not_see_the_announcement(self):
        self.prices.loc[PRE[-1] :, "a"] *= 1.1
        self.prices.loc[BASE:, "a"] *= 3
        self.prices.loc[PRE[4], "b"] = np.nan
        controls = self.panel().pre
        self.assertAlmostEqual(controls.loc["a", MOMENTUM], 10)
        self.assertAlmostEqual(controls.loc["a", VOLATILITY], np.std([0] * 19 + [10], ddof=1))
        self.assertTrue(controls.loc["b"].isna().all())

    def test_missing_benchmark_day_is_fatal(self):
        self.benchmark = self.benchmark.drop(POST[1])
        with self.assertRaisesRegex(ValueError, "基准"):
            self.panel()

    def test_mismatches_report_counts_not_returns(self):
        actual = pd.DataFrame({"3日CAR": [np.nan, 1.0]})
        with self.assertRaisesRegex(ValueError, "1 处"):
            verify_numeric(actual, actual.fillna(0), 1e-8)


class SourceTests(unittest.TestCase):
    def test_empty_qfq_fallback_keeps_day_flag(self):
        response = Mock()
        response.json.return_value = {
            "data": {"sz000001": {"qfqday": [], "day": [["2026-11-18", 1, 10, 1, 1, 0]]}}
        }
        with tempfile.TemporaryDirectory() as root, patch("fetch.get", return_value=response):
            prices("000001", Path(root))
            values, field = read_prices(Path(root) / "行情/000001.csv")
        self.assertEqual(field, "day")
        self.assertTrue(pd.isna(values["2026-11-18"]))

    def test_duplicate_dates_or_mixed_price_fields_fail(self):
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder) / "test.csv"
            for date, field in [("2026-11-17", "day"), ("2026-11-18", "qfqday")]:
                with file.open("w", newline="", encoding="utf8") as stream:
                    csv.writer(stream).writerows(
                        [
                            ["date", "close", "volume", "field"],
                            ["2026-11-17", 1, 1, "day"],
                            [date, 2, 2, field],
                        ]
                    )
                with self.assertRaises(ValueError):
                    read_prices(file)
