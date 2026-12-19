"""Independent numerical and contract checks for the provisional forest trial."""

import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from handoff import GROUP
from market.contract import KEYWORD, SEMANTIC, STAGE, STRICT
from market.demo import simulate
from market.dml import Settings
from market.forest_trial import (
    AUX_FIELDS,
    BROAD,
    FULL,
    INVESTMENT,
    Population,
    populations,
    repeat,
    summarize,
)
from market.heterogeneity import MODIFIERS, Validation, forest_groups, validate_forest
from market.inference import InsufficientData
from market.samples import MAIN, PRIMARY, covariates, exposure
from market.snapshot import load_json
from run import main


class ForestValidation(unittest.TestCase):
    def setUp(self):
        companies, _ = simulate(130, 195)
        self.x = covariates(companies, PRIMARY)
        self.y = companies[MAIN].to_numpy()
        self.d = exposure(companies, PRIMARY)
        self.settings = Settings(seed=21)

    def test_regular_gate_and_minority_gate_remain_active(self):
        with self.assertRaisesRegex(InsufficientData, "200"):
            forest_groups(self.x, self.y, self.d, True, self.settings)
        with self.assertRaisesRegex(InsufficientData, "40"):
            validate_forest(
                self.x,
                self.y,
                np.r_[np.zeros(156), np.ones(39)],
                True,
                self.settings,
                auxiliary_stage=True,
            )
        with self.assertRaisesRegex(InsufficientData, "200"):
            validate_forest(self.x, self.y, self.d, False, self.settings, auxiliary_stage=True)

    @patch("market.heterogeneity.FOREST_TREES", 32)
    def test_holdout_outcomes_cannot_change_own_predictions_or_groups(self):
        splitter = StratifiedKFold(2, shuffle=True, random_state=self.settings.seed)
        _, test = next(splitter.split(self.x, self.d))
        y = self.y.copy()
        y[test] += 100 * self.d[test]

        def fit(outcome):
            return validate_forest(
                self.x, outcome, self.d, True, self.settings, auxiliary_stage=True
            )

        base, changed = fit(self.y), fit(y)
        for field in ("predicted", "constant", "above", "v"):
            np.testing.assert_allclose(getattr(base, field)[test], getattr(changed, field)[test])
        np.testing.assert_allclose((changed.u - base.u)[test], 100 * self.d[test], atol=1e-10)
        self.assertFalse(np.allclose(base.constant, changed.constant))

    @patch("market.heterogeneity.FOREST_TREES", 64)
    def test_recovers_large_heterogeneity_in_synthetic_holdouts(self):
        rng = np.random.default_rng(6317)
        x = pd.DataFrame(rng.normal(size=(800, 2)), columns=MODIFIERS)
        d = rng.binomial(1, 0.5, len(x))
        truth = np.where(x.iloc[:, 0] > 0, 5.0, -5.0)
        y = (d - 0.5) * truth + rng.normal(0, 0.5, len(x))
        result = validate_forest(x, y, d, True, self.settings)
        self.assertGreater(result.losses()["相对改善_pct"], 55)
        self.assertGreater(np.corrcoef(result.predicted, truth)[0, 1], 0.85)

    def test_relative_loss_uses_the_same_residuals_for_both_predictors(self):
        a = np.array([1.0, 2.0, -1.0, -2.0])
        val = Validation(
            np.full(4, 1.5), np.ones(4), np.zeros((4, 3)), 2 * a, a, np.array([0, 1, 1, 2])
        )
        self.assertEqual(val.complexity()["深度为一"], 2)
        self.assertAlmostEqual(val.losses()["相对改善_pct"], 75.0)
        val.predicted = np.zeros(4)
        self.assertAlmostEqual(val.losses()["相对改善_pct"], -300.0)
        val.constant[:] = 2
        with self.assertRaises(InsufficientData):
            val.losses()

    def test_failed_splits_are_counted_without_replacement(self):
        sample = Population(FULL, True, self.x, self.y, np.r_[np.ones(8), np.zeros(187)])
        with redirect_stdout(StringIO()):
            scores, strata = repeat([sample], self.settings, 3)
        self.assertEqual(scores["种子"].tolist(), [21, 22, 23])
        tables = summarize([sample], scores, strata)
        row = tables["样本外比较"].iloc[0]
        self.assertEqual((row["有效次数"], row["尝试次数"]), (0, 3))
        self.assertTrue(tables["首轮高低层差值"].empty)
        self.assertTrue(scores["限制"].str.contains("15").all())

    def test_summary_pairs_strata_and_preserves_first_seed(self):
        sample = Population(FULL, True, self.x, self.y, self.d)
        scores = pd.DataFrame(
            {
                "分析": FULL,
                "种子": [13, 14, 15],
                "限制": ["", "", ""],
                "基准损失": [10, 1, 1],
                "森林损失": [11, 0.5, 0.5],
                "相对改善_pct": [-10, 50, 50],
                "DML估计": [1, 2, 3],
            }
        )
        rows = []
        for seed, (lo, hi) in enumerate([(1, 2), (20, 20), (2, 5)], 13):
            for side, value in [("低", lo), ("高", hi)]:
                rows.append(
                    {
                        "分析": FULL,
                        "维度": "资产规模",
                        "种子": seed,
                        "分层": side,
                        "估计值": value,
                        "标准误": 0.5,
                        "样本量": 50,
                    }
                )
        tables = summarize([sample], scores, pd.DataFrame(rows[::-1]))
        summary = tables["样本外比较"].iloc[0]
        self.assertEqual(summary["平均损失改善_pct"], 0)
        self.assertEqual(summary["改善中位数_pct"], 50)
        self.assertEqual(summary["首轮改善_pct"], -10)
        self.assertEqual(tables["分层稳定性"].iloc[0]["差值中位数"], 1)
        row = tables["首轮高低层差值"].iloc[0]
        self.assertEqual(row["种子"], 13)
        self.assertAlmostEqual(row["上限"], 1 + 1.96 * np.sqrt(0.5))


class AuxiliaryContract(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "aux.csv"
        data, _ = simulate(11, 120)
        data.index = pd.Index([f"{i:06d}.SZ" for i in range(len(data))], name="代码")
        data["数据集"] = "开发"
        data.loc[data.index[:5], STAGE] = ["0", "U", "1", "2", "3"]
        data.iloc[6, data.columns.get_loc("主表可用")] = False
        self.aux = pd.DataFrame("", index=data.index, columns=AUX_FIELDS[1:])
        cols = [KEYWORD, SEMANTIC, "报告字符数", "数据集"]
        self.aux[cols] = data[cols]
        self.aux["主表可用"] = data["主表可用"].astype(int).astype(str)
        self.aux["标注状态"] = "待复核"
        self.aux[BROAD] = data[STAGE]
        self.aux["广义分组"] = data[STAGE].map(GROUP)
        self.aux["人形阶段"] = "0"
        self.aux[INVESTMENT] = "0"
        self.aux.loc[data.index[2], INVESTMENT] = "1"
        self.checked = SimpleNamespace(
            features=data[cols].copy(),
            companies=data.drop(columns=[*cols, STAGE, STRICT, "标注状态", "人形机器人相关性"]),
        )

    def load(self):
        self.aux.iloc[::-1].to_csv(self.path, encoding="utf-8-sig")
        return populations(self.checked, self.path)

    def test_code_join_is_order_invariant_and_stage_does_not_define_bge(self):
        original = self.aux.copy()
        main, restricted, text, extra = self.load()
        np.testing.assert_array_equal(main.d, extra.d)
        self.assertEqual((main.outer_folds, extra.outer_folds), (2, 5))
        self.assertEqual([len(s.y) for s in [main, restricted, text]], [117, 116, 119])
        np.testing.assert_array_equal(main.d[:3], [0, 1, 1])
        self.assertNotIn(BROAD, main.x)
        self.assertNotIn(INVESTMENT, main.x)
        self.assertNotIn(KEYWORD, text.x)
        pd.testing.assert_frame_equal(original, self.aux)

    def test_rejects_frozen_or_inconsistent_auxiliary_data(self):
        for name, value in [
            ("标注状态", "已冻结"),
            ("广义分组", "研发组"),
            ("主表可用", "0"),
            ("数据集", "测试"),
            (INVESTMENT, ""),
            (KEYWORD, 123),
        ]:
            with self.subTest(name=name):
                code = self.aux.index[0]
                before = self.aux.loc[code, name]
                self.aux.loc[code, name] = value
                with self.assertRaises(ValueError):
                    self.load()
                self.aux.loc[code, name] = before

    @patch("market.heterogeneity.FOREST_TREES", 16)
    def test_cli_keeps_auxiliary_estimates_separate_from_formal_data(self):
        self.aux.to_csv(self.path, encoding="utf-8-sig")
        original = self.path.read_bytes()
        root = self.path.parent
        self.checked.counts = {"候选": len(self.aux)}
        args = [
            "forest",
            "--workspace",
            str(root),
            "--auxiliary",
            str(self.path),
            "--tables-only",
            "--repeats",
            "2",
        ]
        with (
            patch("market.pipeline.audit", return_value=self.checked),
            patch("market.pipeline.input_hashes", return_value={}),
            redirect_stdout(StringIO()),
        ):
            self.assertEqual(main(args), 0)
        self.assertEqual(original, self.path.read_bytes())
        self.assertFalse((root / "formal").exists())
        out = root / "forest"
        metadata = load_json(out / "运行记录.json")
        self.assertEqual(metadata["输出行数"]["各次分折"], 8)
        html = (out / "报告.html").read_text(encoding="utf8")
        self.assertIn("未冻结", html)
        self.assertNotIn("000001.SZ", html)
        self.assertNotIn("<img", html)
        depths = pd.read_csv(out / "树深度.csv", encoding="utf-8-sig")
        self.assertTrue(depths["外层折数"].eq(5).any())
        self.assertTrue((depths["树数"] == 16 * 2 * depths["外层折数"]).all())
        self.assertTrue(
            (depths["树数"] == depths[["根节点未分裂", "深度为一", "深度至少二"]].sum(axis=1)).all()
        )
        self.assertTrue(depths["运行模式"].str.contains("未冻结").all())
