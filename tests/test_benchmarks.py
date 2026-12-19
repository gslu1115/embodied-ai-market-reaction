"""Use synthetic company returns to separate compounding from benchmark choice."""

import unittest

import numpy as np
import pandas as pd

from market.benchmarks import (
    BROAD_MEAN,
    CAR,
    CENTERED,
    HOLD,
    INDEX,
    UNIVERSE,
    VS_BROAD,
    VS_INDEX,
    VS_SAMPLE,
    aligned_returns,
    benchmark_tables,
    buy_and_hold,
    peer_summary,
)
from market.dml import Settings
from market.events import WINDOWS
from market.samples import GROUPS, MAIN, STAGE
from tests.test_assisted import sample_data


class HoldingPeriod(unittest.TestCase):
    def test_compound_first_then_average_without_daily_rebalancing(self):
        returns = pd.DataFrame([[10, -10, 0], [-10, 10, 0]], dtype=float)
        # The daily equal-weight return is always zero, both original holdings lose 1%.
        path = buy_and_hold(returns)
        np.testing.assert_allclose(path.mean().to_numpy(), [0, -1, -1], atol=1e-12)

    def test_market_is_added_back_by_date(self):
        days = WINDOWS[MAIN]
        delta = pd.DataFrame([[1, 2, 3]], index=["sample"], columns=days)
        index = pd.Series([3, -5, 8], index=days)
        data = pd.DataFrame({MAIN: [6.0]}, index=delta.index)
        path, ref, sums, total = aligned_returns(data, delta, index.iloc[::-1])
        self.assertAlmostEqual(path.iloc[0, -1], 100 * (1.04 * 0.97 * 1.11 - 1))
        self.assertAlmostEqual(ref.iloc[-1], 100 * (1.03 * 0.95 * 1.08 - 1))
        self.assertAlmostEqual(sums.iloc[0] - total, 6)
        for wrong in [index.iloc[1:], pd.concat([index, index]), index * float("inf")]:
            with self.assertRaises(ValueError):
                aligned_returns(data, delta, wrong)
        with self.assertRaises(ValueError):
            aligned_returns(data, delta + 1, index)

    def test_missing_or_nonpositive_prices_must_not_compound(self):
        for value in [np.nan, np.inf, -100, -102]:
            with self.assertRaises(ValueError):
                buy_and_hold(pd.DataFrame([[1, 2, value]]))


class SectorAdjustment(unittest.TestCase):
    def test_leave_one_out_peers_and_same_support_in_both_columns(self):
        # Two sectors with two progress groups, independent reference firms and one singleton.
        pool = pd.DataFrame({"行业参考": list("aaabbbc"), STAGE: list("1201302")})
        holding = pd.Series([0.0, 10.0, 20.0, 6.0, 14.0, 16.0, 99.0])
        stages = pool.loc[pool[STAGE] != "0"]
        summary = peer_summary(pool, stages, holding).set_index("最少同行数")
        row = summary.loc[1]
        self.assertEqual(row["样本量"], 4)
        self.assertEqual(row["行业数"], 2)
        self.assertEqual(row["研发组家数"], 2)
        self.assertEqual(row["验证交付组家数"], 2)
        self.assertAlmostEqual(row["研发组相对同行_百分点"], (-15 - 9) / 2)
        self.assertAlmostEqual(row["验证交付组相对同行_百分点"], (0 + 3) / 2)
        self.assertAlmostEqual(row["原始差_百分点"], 9)
        self.assertAlmostEqual(row["相对同行差_百分点"], 13.5)
        self.assertEqual(summary.loc[3, "样本量"], 0)
        self.assertTrue(pd.isna(summary.loc[3, "原始差_百分点"]))

    def test_missing_sector_fails_closed(self):
        pool = pd.DataFrame({"行业参考": ["", "a"], STAGE: ["1", "2"]})
        with self.assertRaisesRegex(ValueError, "行业"):
            peer_summary(pool, pool, pd.Series([2.0, 3.0]))


class CommonBenchmark(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sample, daily = sample_data()
        index = pd.Series([0.1, 0.2, -0.3], index=WINDOWS[MAIN])
        cls.tables = benchmark_tables(sample, daily, index, Settings(seed=4321))
        cls.means = cls.tables["三日基准对照"].set_index("范围")
        cls.expected = sample[MAIN].mean()

    def test_shared_references_leave_raw_gaps_intact(self):
        means = self.means
        self.assertEqual(means.at[UNIVERSE, "公司数"], 120)
        self.assertEqual(means.at[BROAD_MEAN, "公司数"], 96)
        self.assertAlmostEqual(means.at[UNIVERSE, CAR], self.expected)
        self.assertAlmostEqual(means.at[INDEX, CAR], 0)
        self.assertAlmostEqual(means.at[UNIVERSE, CENTERED], 0)
        gap = means.loc[GROUPS[1]] - means.loc[GROUPS[0]]
        for name in [VS_INDEX, VS_SAMPLE, VS_BROAD]:
            self.assertAlmostEqual(gap[HOLD], gap[name])
        self.assertAlmostEqual(gap[CAR], gap[CENTERED])

    def test_models_with_intercepts_are_invariant_to_one_shared_offset(self):
        models = self.tables["模型复核"]
        self.assertEqual(len(models), 16)
        for _, frame in models.groupby(["研究", "模型"]):
            rows = frame.set_index("窗口")
            fields = ["估计值", "下限", "上限", "标准误", "p值"]
            for a, b in [(CAR, CENTERED), (VS_INDEX, VS_SAMPLE)]:
                np.testing.assert_allclose(
                    rows.loc[a, fields].astype(float), rows.loc[b, fields].astype(float), atol=1e-10
                )

    def test_no_company_details_in_report_tables(self):
        for name, frame in self.tables.items():
            self.assertFalse(set(frame.columns) & {"代码", "证据原句", "简称", "判定理由"}, name)
            self.assertNotIn("demo-", frame.to_csv(index=False))


if __name__ == "__main__":
    unittest.main()
