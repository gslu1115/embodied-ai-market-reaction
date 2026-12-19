"""The relevance flag is independent of both stage and text intensity."""

import unittest

import numpy as np
import statsmodels.api as sm

from market.contract import KEYWORD, RELEVANCE, STAGE
from market.demo import simulate
from market.dml import Settings
from market.experiments import Results, run, run_window
from market.relevance import DIFFERENCE, INTERACTION, contrasts, coverage
from market.samples import DIRECT, MAIN, PRIMARY, covariates, eligible, exposure


class ScopeTests(unittest.TestCase):
    def test_unknown_relevance_is_never_other_or_direct(self):
        sample, _ = simulate(42, 8)
        sample[STAGE] = ["0", "U", "1", "2", "3", "3", "1", "2"]
        sample[RELEVANCE] = ["1", "1", "1", "0", "U", "", "0", "1"]
        sample[KEYWORD] = 0
        main = eligible(sample, PRIMARY)
        direct = eligible(sample, DIRECT)
        self.assertEqual(len(main), 6)
        self.assertEqual(direct[STAGE].tolist(), ["1", "2"])
        self.assertEqual([row["样本量"] for row in coverage(main)], [2, 2, 2])
        self.assertNotIn(RELEVANCE, covariates(sample, PRIMARY))
        self.assertNotIn(RELEVANCE, covariates(sample, DIRECT))

    def test_scope_contrast_and_interaction_have_distinct_estimands(self):
        sample, _ = simulate(7, 400)
        r = sample[RELEVANCE].astype(float).to_numpy()
        d = exposure(sample, PRIMARY)
        x = covariates(sample, PRIMARY).to_numpy()
        y = 4 + 0.6 * r + 2 * d - 1.2 * r * d + np.random.default_rng(7).normal(0, 0.05, len(r))
        sample[MAIN] = y
        rows = {(row["比较"], row["模型"]): row for row in contrasts(sample)}
        self.assertAlmostEqual(
            rows[DIFFERENCE, "未调整"]["估计值"], y[r == 1].mean() - y[r == 0].mean()
        )
        by_cell = {(i, j): y[(r == i) & (d == j)].mean() for i in (0, 1) for j in (0, 1)}
        expected = by_cell[1, 1] - by_cell[1, 0] - by_cell[0, 1] + by_cell[0, 0]
        self.assertAlmostEqual(rows[INTERACTION, "未调整"]["估计值"], expected)
        adjusted = rows[INTERACTION, "完整调整"]
        model = sm.OLS(y, sm.add_constant(np.column_stack([x, d, r, r * d])))
        oracle = model.fit(cov_type="HC3")
        self.assertAlmostEqual(adjusted["估计值"], oracle.params[-1])
        self.assertAlmostEqual(adjusted["标准误"], oracle.bse[-1])
        self.assertLess(abs(adjusted["估计值"] + 1.2), 0.03)

    def test_thin_or_unknown_cells_suppress_inference(self):
        sample, _ = simulate(18, 180)
        sample[RELEVANCE] = "0"
        sample.iloc[:9, sample.columns.get_loc(RELEVANCE)] = "1"
        (row,) = contrasts(sample)
        self.assertIn("限制", row)
        self.assertNotIn("估计值", row)
        sample[RELEVANCE] = ""
        self.assertEqual(contrasts(sample)[0]["样本量"], 0)

    def test_missing_control_does_not_disappear_from_design(self):
        sample, _ = simulate(2, 100)
        sample[KEYWORD] = np.nan
        out = Results()
        run_window(out, sample, PRIMARY, MAIN, "主窗口", Settings(trees=3))
        self.assertEqual({r["模型"] for r in out.models}, {"均值差", "OLS · 交易"})
        self.assertIn("缺失 100 家", out.limits[0]["原因"])
        self.assertEqual(contrasts(sample)[0]["控制项缺失"], 100)

    def test_legacy_delivery_keeps_primary_analysis_unchanged(self):
        sample, daily = simulate(4, 52)
        settings = Settings(trees=3)
        before = run(sample.drop(columns=RELEVANCE), daily, settings, grouped=True)
        after = run(sample, daily, settings, grouped=True)
        self.assertFalse(before.scope_contrasts)
        self.assertTrue(after.scope_counts)
        self.assertEqual(before.models, [r for r in after.models if r["研究"] != DIRECT])
        self.assertTrue(any(r["研究"] == DIRECT for r in after.groups))

    def test_preview_ignores_scope_even_if_present_in_fixture(self):
        sample, daily = simulate(3, 52)
        out = run(sample, daily, Settings(trees=3), grouped=False)
        self.assertFalse(out.scope_counts)
        self.assertFalse(out.scope_contrasts)
        self.assertFalse(any(r["研究"] == DIRECT for r in out.models))
