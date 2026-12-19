"""Public, synthetic replication checks for the private v04-ai diagnostics command."""

import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from market import diagnostics as diag
from market import dml, samples
from market.assisted_study import select_stages
from market.contract import KEYWORD, TRADING
from market.diagnostic_charts import diagnostic_charts, overview
from run import main, parse_args
from tests.test_assisted import sample_data

SETTINGS = dml.Settings(seed=321, trees=5)
METRICS = ["收益RMSE", "收益R2", "Brier", "组别AUC"]
KEY = ["版本", "研究", "窗口", "种子", "模型", "设定"]


class PredictionChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.companies, _ = sample_data()
        cls.sample = select_stages(cls.companies, samples.PRIMARY)
        cls.x = samples.covariates(cls.sample, samples.PRIMARY)
        cls.y = cls.sample[samples.MAIN].to_numpy()
        cls.d = samples.exposure(cls.sample, samples.PRIMARY)
        cls.runs = diag.repeat(cls.companies, SETTINGS, 3)
        cls.first = cls.runs.loc[cls.runs["种子"].eq(SETTINGS.seed)]

    def test_balanced_design_and_exact_aggregate_contract(self):
        self.assertEqual(self.runs.shape, (18, 15))
        self.assertFalse(self.runs.duplicated(KEY).any())
        self.assertEqual(self.runs.groupby("种子").size().to_dict(), {321: 6, 322: 6, 323: 6})
        self.assertTrue(self.runs["限制"].eq("").all())
        self.assertTrue(self.runs["样本量"].eq(96).all())
        self.assertTrue(self.runs["研发组数"].eq(36).all())
        self.assertTrue(self.runs["验证交付组数"].eq(60).all())
        self.assertTrue(self.runs["组别AUC"].isna().equals(self.runs["设定"].eq("常数")))
        self.assertTrue(self.runs["版本"].eq("v04-ai").all())
        self.assertTrue(self.runs["研究"].eq("业务阶段").all())
        self.assertTrue(self.runs["窗口"].eq("3日CAR").all())

    def test_baseline_excludes_held_out_firms_and_pools_losses(self):
        splits = dml.folds(self.d, True, SETTINGS)
        y_hat, d_hat = np.empty_like(self.y), np.empty_like(self.d)
        for _, test in splits:
            y_hat[test] = np.delete(self.y, test).mean()
            d_hat[test] = np.delete(self.d, test).mean()
        row = self.first.loc[self.first["设定"].eq("常数")].iloc[0]
        loss = (self.y - y_hat) ** 2
        self.assertAlmostEqual(row.收益RMSE, np.sqrt(loss.mean()))
        self.assertAlmostEqual(row.收益R2, 1 - loss.sum() / ((self.y - self.y.mean()) ** 2).sum())
        self.assertAlmostEqual(row.Brier, ((self.d - d_hat) ** 2).mean())
        self.assertLess(row.收益R2, 0)

    def test_full_models_match_original_dml_and_pooled_auc(self):
        for kind in dml.LEARNERS:
            fit = dml.fit(self.x.to_numpy(), self.y, self.d, True, kind, SETTINGS)
            row = self.first.loc[self.first["设定"].eq("完整") & self.first["模型"].eq(kind)].iloc[
                0
            ]
            for metric in METRICS[:-1]:
                self.assertAlmostEqual(row[metric], fit.diagnostics[metric], places=12)
            self.assertAlmostEqual(row.组别AUC, roc_auc_score(self.d, fit.predicted_d))

    def test_baseline_rejects_leakage_repeated_or_missing_predictions(self):
        train, valid = np.arange(2), np.arange(2, 4)
        for plan in (
            [(train, train), (valid, valid)],
            [(train, valid), (train, valid), (valid, train)],
            [(train, valid)],
        ):
            with self.assertRaises(ValueError):
                diag.training_means(np.arange(4), plan)

    def test_ablations_only_change_the_specified_columns(self):
        designs = diag.designs(self.x)
        expected = {
            "仅交易": self.x[TRADING],
            "去交易": self.x.drop(columns=TRADING),
            "去词频": self.x.drop(columns=[KEYWORD]),
        }
        for label, frame in expected.items():
            np.testing.assert_array_equal(designs[dml.RIDGE, label], frame.to_numpy())

    def test_one_split_per_seed_sorted_complete_cases_before_ablation(self):
        data = self.companies.copy()
        data.loc[self.sample.index[0], KEYWORD] = np.nan
        data.loc[self.sample.index[1], TRADING[0]] = np.nan
        with (
            patch.object(dml, "folds", wraps=dml.folds) as split,
            patch.object(diag, "score", wraps=diag.score) as score,
        ):
            runs = diag.repeat(data.iloc[::-1], SETTINGS, 2)
        self.assertEqual(split.call_count, 2)
        self.assertEqual(score.call_count, 12)
        for start in (0, 6):
            folds = [call.args[3] for call in score.call_args_list[start : start + 6]]
            self.assertTrue(all(item is folds[0] for item in folds))
        self.assertTrue(runs["样本量"].eq(94).all())
        expected = diag.repeat(data.drop(index=self.sample.index[:2]), SETTINGS, 2)
        pd.testing.assert_frame_equal(runs, expected)

    def test_summary_counts_quartiles_and_undefined_baseline_auc(self):
        summary = diag.summarize(self.runs)
        self.assertEqual(summary.shape, (24, 12))
        self.assertFalse(summary.duplicated(["模型", "设定", "指标"]).any())
        for item in summary.itertuples():
            subset = self.runs.loc[
                self.runs["模型"].eq(item.模型) & self.runs["设定"].eq(item.设定)
            ]
            if item.模型 == diag.BASELINE and item.指标 == "组别AUC":
                self.assertEqual(item.有效次数, 0)
                self.assertTrue(np.isnan([item.P25, item.中位数, item.P75]).all())
                self.assertTrue(item.限制)
            else:
                self.assertEqual(item.有效次数, 3)
                np.testing.assert_allclose(
                    [item.P25, item.中位数, item.P75],
                    np.percentile(subset[item.指标], [25, 50, 75]),
                )

    def test_failed_fit_does_not_remove_or_replace_its_seed(self):
        fit = dml.predict_oof

        def fail_once(x, target, splits, kind, classification, settings):
            if kind == dml.FOREST and settings.seed == SETTINGS.seed:
                raise ValueError("合成失败")
            return fit(x, target, splits, kind, classification, settings)

        with patch.object(dml, "predict_oof", side_effect=fail_once):
            runs = diag.repeat(self.companies, SETTINGS, 2)
        self.assertEqual(len(runs), 12)
        failed = runs.loc[runs["限制"].ne("")]
        self.assertEqual(failed["种子"].tolist(), [SETTINGS.seed])
        self.assertTrue(failed[METRICS].isna().all().all())
        summary = diag.summarize(runs)
        self.assertTrue(summary.loc[summary["模型"].eq(dml.FOREST), "有效次数"].eq(1).all())
        html = overview({diag.RUNS: runs, diag.SUMMARY: summary}, SETTINGS.seed)
        self.assertIn("1 行受限", html)
        valid = runs.loc[runs["种子"].eq(SETTINGS.seed + 1) & runs["设定"].isin(["常数", "完整"])]
        errors = valid.set_index("模型")[["收益RMSE", "Brier"]]
        wins = (errors.loc[dml.FOREST] < errors.loc[diag.BASELINE]).sum()
        self.assertEqual(html.count("1/1 次误差更小"), wins)
        self.assertEqual(html.count("0/1 次误差更小"), 2 - wins)

    def test_small_sample_retains_all_rows_and_can_still_render(self):
        runs = diag.repeat(self.companies.iloc[:40], SETTINGS, 2)
        self.assertEqual(len(runs), 12)
        self.assertTrue(runs["折数"].eq(0).all())
        self.assertTrue(runs["限制"].str.contains("不足").all())
        tables = {diag.RUNS: runs, diag.SUMMARY: diag.summarize(runs)}
        self.assertIn("没有可配对结果", overview(tables, SETTINGS.seed))
        _, fig = next(diagnostic_charts(tables))
        self.assertEqual(len(fig.axes), 2)

    def test_invalid_plan_and_non_assisted_labels_are_rejected(self):
        for count in (0, -1, 2**32):
            with self.assertRaisesRegex(ValueError, "种子"):
                diag.repeat(self.companies, SETTINGS, count)
        with self.assertRaisesRegex(ValueError, "冻结"):
            diag.repeat(self.companies.assign(标注状态="待复核"), SETTINGS, 1)

    def test_constant_outcome_does_not_claim_perfect_r_squared(self):
        runs = diag.repeat(self.companies.assign(**{samples.MAIN: 2.0}), SETTINGS, 1)
        self.assertTrue(runs["收益R2"].isna().all())
        self.assertTrue(runs["限制"].str.contains("无变异").all())
        self.assertTrue(runs["Brier"].notna().all())

    def test_two_panels_show_the_same_six_settings_with_baselines(self):
        tables = {diag.RUNS: self.runs, diag.SUMMARY: diag.summarize(self.runs)}
        _, figure = next(diagnostic_charts(tables))
        self.assertEqual(len(figure.axes), 2)
        for ax, metric in zip(figure.axes, ["收益RMSE", "Brier"], strict=True):
            self.assertEqual(len(ax.collections), 6)
            base = self.runs.loc[self.runs["设定"].eq("常数"), metric].median()
            self.assertAlmostEqual(ax.collections[0].get_offsets()[0, 0], base)


class DiagnosticCommand(unittest.TestCase):
    def test_defaults_are_independent_of_causal_forest(self):
        flags = ["--labels", "demo", "--seal", "a" * 64]
        command = parse_args(["diagnostics", *flags])
        self.assertEqual((command.seed, command.repeats), (20261117, 20))
        self.assertEqual(parse_args(["assisted", *flags]).repeats, 50)

    def test_isolated_output_and_frozen_input_checks(self):
        companies, _ = sample_data()
        labels = companies[["标注状态", "广义阶段", "广义严格交付", KEYWORD]]
        checked = SimpleNamespace(
            companies=companies.drop(columns=labels.columns),
            features=labels,
            counts={"候选": len(companies)},
        )
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "diagnostics"
            previous = Path(tmp) / "assisted" / "运行记录.json"
            previous.parent.mkdir()
            previous.write_bytes(b"unchanged")
            args = [
                "diagnostics",
                "--workspace",
                tmp,
                "--labels",
                tmp,
                "--seal",
                "a" * 64,
                "--repeats",
                "1",
                "--seed",
                str(SETTINGS.seed),
                "--tables-only",
            ]
            with (
                patch("market.pipeline.audit", return_value=checked),
                patch("market.pipeline.input_hashes", return_value={"mock": "v2"}),
                patch("market.pipeline.read_assisted", return_value=labels) as read,
                patch("market.pipeline.verify_release") as verify,
                patch("market.pipeline.git_revision", return_value="mock-revision"),
                patch("market.pipeline.Settings", return_value=SETTINGS),
                redirect_stdout(StringIO()),
            ):
                verify.side_effect = ValueError("清单已变动")
                with self.assertRaisesRegex(SystemExit, "清单已变动"):
                    main(args)
                self.assertFalse(folder.exists())
                verify.side_effect = None
                self.assertEqual(main(args), 0)
                self.assertEqual(read.call_count, 2)
                verify.assert_called_with(Path(tmp), "a" * 64)
            self.assertEqual(previous.read_bytes(), b"unchanged")
            self.assertEqual(
                {p.name for p in folder.iterdir()},
                {"辅助预测逐次.csv", "辅助预测汇总.csv", "报告.html", "运行记录.json"},
            )
            data = pd.read_csv(folder / "辅助预测逐次.csv", float_precision="round_trip")
            self.assertEqual(
                list(data),
                [
                    "版本",
                    "研究",
                    "窗口",
                    "种子",
                    "折数",
                    "模型",
                    "设定",
                    "样本量",
                    "研发组数",
                    "验证交付组数",
                    *METRICS,
                    "限制",
                ],
            )
            expected = diag.repeat(companies, SETTINGS, 1)
            np.testing.assert_array_equal(data[METRICS].to_numpy(), expected[METRICS].to_numpy())
            summary = pd.read_csv(folder / "辅助预测汇总.csv")
            self.assertEqual(
                list(summary),
                [
                    "版本",
                    "研究",
                    "窗口",
                    "模型",
                    "设定",
                    "指标",
                    "单位",
                    "有效次数",
                    "中位数",
                    "P25",
                    "P75",
                    "限制",
                ],
            )
            report = (folder / "报告.html").read_text(encoding="utf8")
            self.assertIn("主种子 321", report)
            self.assertNotIn("<img", report)
            self.assertNotIn("demo-", report)
            meta = json.loads((folder / "运行记录.json").read_text(encoding="utf8"))
            self.assertEqual(meta["Git提交"], "mock-revision")
            self.assertFalse(meta["因果森林"])
            self.assertEqual(meta["辅助分析"]["清单SHA256"], "a" * 64)
            self.assertEqual(meta["辅助分析"]["失败与限制"], [])
            self.assertEqual(meta["辅助分析"]["实际折数"], [5])
            self.assertEqual(meta["输出行数"], {diag.RUNS: 6, diag.SUMMARY: 24})


if __name__ == "__main__":
    unittest.main()
