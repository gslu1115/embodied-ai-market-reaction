"""Check that in-memory classifications are scored just like their CSV representation."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from classify import METHODS
from evaluate import comparison, export_comparison
from market.assisted_labels import STATUS
from market.contract import BROAD
from market.reproduction import assisted_reference, compare_text


def prediction(i, value, split="测试"):
    return {"代码": f"demo-{i}", "数据集": split, **dict.fromkeys(METHODS, value)}


class PredictionFormats(unittest.TestCase):
    def test_exact_matches_include_numeric_zero(self):
        for version in (int, np.int64, str):
            test = [(i, prediction(i, version(i))) for i in range(4)]
            metrics, details, matrices = comparison(test)
            for method in METHODS:
                np.testing.assert_array_equal(matrices[method], np.eye(4, 5))
            self.assertTrue(all(m["宏F1"] == 1 and m["准确率"] == 1 for m in metrics))
            self.assertTrue(all(m["无预测"] == 0 and m["预测U"] == 0 for m in metrics))
            self.assertTrue(all(d["召回率"] == 1 for d in details))

    def test_abstention_counts_against_recall(self):
        test = [(i, prediction(i, value)) for i, value in enumerate([0, 1, "U", ""])]
        metrics, _, matrices = comparison(test)
        self.assertEqual(metrics[0]["准确率"], 0.5)
        self.assertEqual(metrics[0]["预测U"], 1)
        self.assertEqual(metrics[0]["无预测"], 1)
        np.testing.assert_array_equal(matrices[METHODS[0]][:, 4], [0, 0, 1, 1])

    def test_public_and_assisted_exports_have_identical_numbers_and_distinct_labels(self):
        with tempfile.TemporaryDirectory() as temp, patch("evaluate.charts"):
            root = Path(temp)
            for folder, source, convert in [("public", None, str), ("ai", STATUS, int)]:
                records = [(i, prediction(i, convert(3 - i))) for i in range(4)]
                export_comparison(records, root / folder, "合成对照", source=source)
            for name in ("模型对比.csv", "分类指标.csv", "混淆矩阵.csv"):
                public = pd.read_csv(root / "public" / name)
                assisted = pd.read_csv(root / "ai" / name)
                self.assertTrue(assisted.pop("对照口径").eq(STATUS).all())
                pd.testing.assert_frame_equal(public, assisted)
                self.assertNotIn("代码", public)


class AssistedReference(unittest.TestCase):
    def setUp(self):
        self.predictions = [
            prediction(i, 3, part)
            for i, part in enumerate(["测试", "测试", "测试", "开发", "试标"])
        ]
        self.labels = pd.DataFrame(self.predictions).set_index("代码")[["数据集"]].copy()
        self.labels[BROAD] = ["0", "U", "2", "1", "1"]
        self.labels["标注状态"] = STATUS

    def test_holdout_uses_known_stage_zero_and_excludes_unknown_and_training_firms(self):
        selected, counts = assisted_reference(self.predictions[::-1], self.labels)
        self.assertEqual([value for value, _ in selected], [0, 2])
        self.assertEqual(counts["辅助对照公司"], 2)
        self.assertEqual(counts["参考阶段U"], 1)
        self.assertEqual(counts["测试公司"], 3)
        self.assertFalse(counts["双人独立人工冻结"])
        self.assertTrue(self.labels["标注状态"].eq(STATUS).all())

    def test_missing_duplicate_or_changed_labels_do_not_pass(self):
        for field, value in [("标注状态", "已冻结"), ("数据集", "开发"), (BROAD, "")]:
            changed = self.labels.copy()
            changed.loc["demo-0", field] = value
            with self.assertRaises(ValueError):
                assisted_reference(self.predictions, changed)
        for rows in (self.predictions[:-1], self.predictions + self.predictions[:1]):
            with self.assertRaises(ValueError):
                assisted_reference(rows, self.labels)
        with self.assertRaisesRegex(ValueError, "没有可供对照"):
            assisted_reference(self.predictions, self.labels.assign(广义阶段="U"))

    def test_assisted_and_human_arguments_cannot_be_mixed(self):
        path = Path("unused")
        for human, ai, seal in [(path, path, "abc"), (None, path, None), (None, None, "abc")]:
            with self.assertRaises(ValueError):
                compare_text(path, path, human, assisted_labels=ai, seal=seal)


if __name__ == "__main__":
    unittest.main()
