"""Cross-check the published tables without private inputs."""

import unittest

import numpy as np
import pandas as pd

from replay import DATA, ROOT, check_market, check_text


def read(section, filename):
    return pd.read_csv(DATA / section / (filename + ".csv"))


class PublishedTablesTest(unittest.TestCase):
    def test_company_denominators(self):
        check_text(DATA / "文本留出", "模型对比.csv", 138)
        check_text(ROOT / "results/文本改进", "方法对照.csv", 400)
        scores = read("文本留出", "分类指标")
        self.assertTrue(scores.groupby("方法")["支持数"].sum().eq(138).all())

    def test_stage_sample_and_path(self):
        check_market(
            {name: read("市场反应", name) for name in ["分组描述", "模型对照"]}
        )
        groups = read("市场反应", "分组样本").set_index("研究").loc["业务阶段"]
        path = read("市场反应", "事件路径")
        self.assertEqual(len(path), 20)
        self.assertEqual(groups["主窗口"], 198)
        self.assertEqual(groups["共同样本"], 197)
        self.assertTrue(path["研发组样本量"].eq(groups["共同研发组"]).all())
        self.assertTrue(path["验证交付组样本量"].eq(groups["共同处理组"]).all())

    def test_predictions_against_original(self):
        runs = read("预测诊断", "辅助预测逐次")
        self.assertEqual(len(runs), 120)
        self.assertTrue(runs["限制"].isna().all())
        self.assertFalse(runs.duplicated(["模型", "设定", "种子"]).any())
        self.assertTrue(runs.groupby("种子").size().eq(6).all())
        self.assertTrue(
            (
                runs[["样本量", "研发组数", "验证交付组数", "折数"]].values
                == [198, 90, 108, 5]
            ).all()
        )
        old = read("市场反应", "样本外诊断")
        old = old.loc[
            (old["研究"] == "业务阶段")
            & (old["口径"] == "主窗口")
            & (old["窗口"] == "3日CAR")
        ].copy()
        old["模型"] = old["模型"].str.removeprefix("DML · ")
        primary = runs.loc[(runs["设定"] == "完整") & (runs["种子"] == 20261117)]
        pair = primary.merge(
            old, on=["种子", "模型"], validate="1:1", suffixes=("", "_原")
        )
        self.assertEqual(len(pair), 2)
        for col in ["收益RMSE", "收益R2", "Brier"]:
            np.testing.assert_allclose(pair[col], pair[col + "_原"], atol=1e-6, rtol=0)
