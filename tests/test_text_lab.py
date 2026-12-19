"""Leakage guards, all with synthetic reports and companies."""

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, recall_score

from retrieve import lexical_vectorizer
from text_lab.data import Report, check_duplicates, select
from text_lab.evidence import action_counts, evidence
from text_lab.models import Choice, choose, fit_fold, metrics, splits, tfidf_baseline


def report(*texts, pages=None):
    n = len(texts)
    return Report(texts, tuple(pages or [1] * n), np.full((n, 5), 0.4), np.full(n, 0.5))


class TestBoundary(unittest.TestCase):
    def setUp(self):
        self.rows = pd.DataFrame(
            {
                "代码": list("abcdefg"),
                "数据集": ["开发"] * 5 + ["试标", "测试"],
                "A广义来源": [
                    "AI辅助",
                    "初次抽查",
                    "补充复核",
                    "AI辅助",
                    "AI辅助",
                    "AI辅助",
                    "AI辅助",
                ],
                "广义阶段": ["1", "3", "2", "U", "2", "1", "3"],
                "人形阶段": ["3"] * 7,
                "判定理由": ["未来将交付"] * 7,
                "3日CAR": [999] * 7,
            }
        )
        self.original = dict(zip(self.rows["代码"], self.rows["数据集"]))

    def test_only_development_and_no_annotated_inputs(self):
        first = select(self.rows, self.original, {"e"})
        self.assertEqual(first[0], {"a": 1})
        self.rows.loc[6, "广义阶段"] = "0"
        self.rows["3日CAR"] = -1e10
        self.rows["判定理由"] = "已出货"
        self.rows["人形阶段"] = "0"
        self.assertEqual(first, select(self.rows, self.original, {"e"}))

    def test_override_and_duplicate_codes_rejected(self):
        with self.assertRaises(ValueError):
            select(pd.concat([self.rows, self.rows]), self.original, set())
        self.rows.loc[6, "数据集"] = "开发"
        with self.assertRaises(ValueError):
            select(self.rows, self.original, set())

    def test_duplicate_paragraph_sets(self):
        common = [f"第{i}段" + "公司开发产品" * 8 for i in range(10)]
        base = report(*common)
        with self.assertRaises(ValueError):
            check_duplicates([base, base])
        with self.assertRaises(ValueError):
            check_duplicates([base, report(*reversed(common), "另有补充" * 12)])
        check_duplicates([base, report("只有这一句不同")])

    def test_validation_only_characters_not_fitted(self):
        train = [report("机器人的部件已经完成客户测试")] * 4
        out = [report("珐琅珐琅珐琅珐琅珐琅")] * 5
        vec = lexical_vectorizer()
        with patch("text_lab.models.lexical_vectorizer", return_value=vec):
            tfidf_baseline(train, out)
        self.assertIn("机器", vec.vocabulary_)
        self.assertNotIn("珐琅", vec.vocabulary_)


class TestEvidence(unittest.TestCase):
    def test_negation_samples_and_capability(self):
        for phrase in [
            "公司尚未量产",
            "已具备量产能力",
            "已交付样品",
            "预计明年批量交付",
        ]:
            self.assertEqual(action_counts(phrase)["realized"], 0)
        self.assertEqual(action_counts("公司关节模组已批量交付")["realized"], 1)

    def test_page_boundary(self):
        own = "公司在人形机器人业务上建立研发平台"
        order = "该产品本期已取得订单"
        one = evidence(report(own, order))
        two = evidence(report(own, order, pages=[1, 2]))
        self.assertGreater(one["near_realized"], 0)
        self.assertEqual(two["near_realized"], 0)
        self.assertEqual(one["core_realized"], 0)
        self.assertEqual(list(one), list(evidence(report("绿色生产"))))


class TestNested(unittest.TestCase):
    def test_metrics_and_shortage(self):
        y = np.array([0, 0, 1, 1, 2, 2, 3, 3])
        p = np.array([0, 1, 1, 0, 0, 1, 3, 2])
        m = metrics(y, p)
        self.assertAlmostEqual(m["宏F1"], f1_score(y, p, average="macro"))
        self.assertAlmostEqual(m["阶段3召回率"], recall_score(y, p, average=None)[3])
        with self.assertRaises(ValueError):
            splits(y, 3, 42)

    def test_inner_fit_cannot_see_outer_validation(self):
        y = np.repeat(np.arange(4), 10)
        x = np.arange(len(y))[:, None].astype(float)
        folds = splits(y, 5, 51)
        np.testing.assert_array_equal(
            np.sort(np.concatenate([v for _, v in folds])), np.arange(len(y))
        )
        tr, te = folds[0]
        seen = []

        def spy(train, labels, out, seed):
            fit_ids = set(train.flatten().astype(int))
            valid_ids = set(out.flatten().astype(int))
            self.assertTrue(fit_ids.issubset(set(tr)))
            self.assertTrue(fit_ids.isdisjoint(valid_ids))
            np.testing.assert_array_equal(labels, y[train.ravel().astype(int)])
            seen.append(valid_ids)
            return np.full((len(out), 3, 4), 0.25)

        with patch("text_lab.models.probabilities", side_effect=spy):
            _, log = fit_fold(x[tr], y[tr], x[te], 12)
        self.assertEqual(len(seen), 5)
        self.assertEqual(set.union(*seen[:-1]), set(tr))
        self.assertEqual(seen[-1], set(te))
        self.assertIn("回退", log["内层达标"])

    def test_weights_only_chosen_by_inner_labels(self):
        y = np.tile(np.arange(4), 6)
        oof = np.zeros((len(y), 3, 4))
        oof[:, 0, :] = np.eye(4)[y]
        choice, ok = choose(y, oof)
        self.assertTrue(ok)
        self.assertEqual(choice, Choice(0, 1.0, 1.0))


if __name__ == "__main__":
    unittest.main()
