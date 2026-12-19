import unittest

import numpy as np
import pandas as pd
import statsmodels.api as sm

from market import dml
from market.demo import simulate
from market.experiments import event_path, run
from market.heterogeneity import forest_groups
from market.inference import InsufficientData, linear, partial_slope
from market.samples import PRIMARY, SEMANTIC, covariates, eligible, exposure


class InferenceTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(2)
        self.x = rng.normal(size=(240, 5))
        self.d = rng.binomial(1, 0.4, len(self.x))
        self.y = self.d * 1.4 + self.x[:, 2] + rng.normal(size=len(self.x))
        self.industry = np.arange(240) % 20

    def test_contrast_sign_and_hc3(self):
        result = linear(self.y, self.d)
        difference = self.y[self.d == 1].mean() - self.y[self.d == 0].mean()
        self.assertAlmostEqual(result.value, difference)
        model = sm.OLS(self.y, sm.add_constant(self.d)).fit(cov_type="HC3", use_t=True)
        self.assertAlmostEqual(result.se, model.bse[1])
        np.testing.assert_allclose([result.low, result.high], model.conf_int()[1])

    def test_full_ols_redundant_dummies_and_clusters(self):
        x = np.column_stack([self.x, self.x[:, 0], np.ones(len(self.x))])
        actual = linear(self.y, self.d, x, self.industry)
        expected = sm.OLS(self.y, sm.add_constant(np.column_stack([self.d, self.x]))).fit(
            cov_type="cluster", cov_kwds={"groups": self.industry, "use_correction": True}
        )
        self.assertAlmostEqual(expected.params[1], actual.value)
        self.assertAlmostEqual(expected.bse[1], actual.se)
        with self.assertRaises(InsufficientData):
            linear(self.y, self.d, np.column_stack([self.x, self.d]))

    def test_score_matches_no_intercept_sandwich(self):
        v = self.d - 0.4
        u = self.y - 0.56 - self.x[:, 2]
        base = sm.OLS(u, v)
        for groups, expected in [
            (None, base.fit(cov_type="HC0")),
            (self.industry, base.fit(cov_type="cluster", cov_kwds={"groups": self.industry})),
        ]:
            estimate = partial_slope(u, v, groups)
            self.assertAlmostEqual(estimate.value, expected.params[0])
            self.assertAlmostEqual(estimate.se, expected.bse[0])

    def test_identification_checks(self):
        with self.assertRaises(InsufficientData):
            partial_slope(self.y, np.zeros_like(self.y))
        with self.assertRaises(InsufficientData):
            partial_slope(self.y, self.d, self.industry % 3)
        with self.assertRaises(InsufficientData):
            linear(self.y, self.d * 0)


class CrossFitTests(unittest.TestCase):
    def setUp(self):
        self.settings = dml.Settings(trees=8)

    def test_distinct_folds_and_adaptive_minority_rule(self):
        d = np.r_[np.zeros(120), np.ones(15)]
        splits = dml.folds(d, True, self.settings)
        self.assertEqual(len(splits), 3)
        seen = []
        for train, test in splits:
            self.assertFalse(set(train) & set(test))
            seen.extend(test)
            self.assertEqual(len(np.unique(d[test])), 2)
            self.assertEqual(len(np.unique(d[train])), 2)
        self.assertEqual(sorted(seen), list(range(len(d))))
        with self.assertRaises(InsufficientData):
            dml.folds(d[:-1], True, self.settings)

    def test_oof_prediction_cannot_use_its_own_outcome(self):
        x = np.arange(120).reshape(-1, 1)
        y = np.sin(x[:, 0])
        splits = dml.folds(y, False, self.settings)
        changed = y.copy()
        changed[splits[0][1]] += 100
        for learner in dml.LEARNERS:
            base = dml.predict_oof(x, y, splits, learner, False, self.settings)
            perturbed = dml.predict_oof(x, changed, splits, learner, False, self.settings)
            np.testing.assert_array_equal(base[splits[0][1]], perturbed[splits[0][1]])

    def test_known_continuous_slope_after_confounding_control(self):
        rng = np.random.default_rng(52)
        x = rng.normal(size=(2000, 4))
        d = 1.2 * x[:, 0] + rng.normal(size=len(x))
        y = 2.5 * d + 3 * x[:, 0] + rng.normal(size=len(x))
        estimate = dml.fit(x, y, d, False, dml.RIDGE, self.settings).estimate()
        self.assertLess(abs(estimate.value - 2.5), 0.08)
        self.assertGreater(linear(y, d).value, 3)

    def test_no_overlap_and_poor_variation_stop_estimation(self):
        d = np.arange(200) % 2
        x = d.astype(float).reshape(-1, 1)
        for binary in (True, False):
            model = dml.fit(x, np.cos(d), d, binary, dml.FOREST, self.settings)
            self.assertTrue(model.warning)
            with self.assertRaises(InsufficientData):
                model.estimate()

    def test_support_and_effective_sample_size(self):
        d = np.arange(100) % 2
        p = np.repeat(0.5, 100)
        diagnostic = dml.overlap(d[:, None], d, p)
        self.assertEqual(diagnostic["研发有效样本"], 50)
        self.assertEqual(diagnostic["验证有效样本"], 50)
        self.assertAlmostEqual(diagnostic["Brier"], 0.25)
        self.assertEqual(sum(row["研发组"] for row in dml.calibration(d, p)), 50)


class ExperimentTests(unittest.TestCase):
    def test_preview_does_not_fit_binary_models(self):
        sample, daily = simulate(16, 75)
        settings = dml.Settings(seed=1, trees=3)
        result = run(sample, daily, settings, grouped=False)
        self.assertFalse(any(m["研究"] == PRIMARY for m in result.models))
        self.assertFalse(result.heterogeneity)
        self.assertTrue(result.path.empty)
        self.assertFalse(result.support)
        self.assertTrue(all(0 <= m["窗口Holm_p"] <= 1 for m in result.models if "窗口Holm_p" in m))

    def test_group_definition_and_event_profile_use_identical_firms(self):
        sample, daily = simulate(20261117)
        sample.loc["demo-0045", "20日CAR"] = np.nan
        balanced = eligible(sample, PRIMARY, balanced=True)
        path = event_path(balanced, daily)
        self.assertEqual(len(path), 20)
        means = balanced.groupby(balanced["业务阶段"].ne("1"))["3日CAR"].mean()
        self.assertAlmostEqual(path["组间差"].iloc[2], means[True] - means[False])
        daily.loc[balanced.index[0], daily.columns[2]] = np.nan
        with self.assertRaises(ValueError):
            event_path(balanced, daily)

    def test_skips_small_forest_and_preserves_descriptive_results(self):
        sample, daily = simulate(5, 55)
        result = run(sample, daily, dml.Settings(trees=5), grouped=True)
        self.assertTrue(result.limits)
        self.assertFalse(result.heterogeneity)
        self.assertTrue(any(row["模型"] == "均值差" for row in result.models))
        x = covariates(sample, SEMANTIC)
        with self.assertRaises(InsufficientData):
            forest_groups(
                x, sample["3日CAR"].values, exposure(sample, SEMANTIC), False, dml.Settings()
            )

    def test_demo_seed_is_reproducible(self):
        a, b = simulate(5, 60)
        x, y = simulate(5, 60)
        pd.testing.assert_frame_equal(a, x)
        pd.testing.assert_frame_equal(b, y)
