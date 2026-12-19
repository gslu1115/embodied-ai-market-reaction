import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from blind_forms import COLUMNS
from corpus import ROOT, save
from handoff import GROUP
from market.blind import product_pages, worksheet
from market.contract import (
    KEYWORD,
    SEMANTIC,
    STAGE,
    STRICT,
    check_frozen,
    keyed,
    read_features,
)
from market.demo import simulate
from market.samples import DELIVERY, PRIMARY, covariates, eligible, exposure


class HandoffTests(unittest.TestCase):
    def setUp(self):
        self.folder = ROOT / "03_数据与程序/文本交付/v01"
        self.codes = keyed(self.folder / "公司清单.csv").index
        self.labels = pd.DataFrame(
            {
                "业务阶段": ["1", "2", "3", "0", "U", ""],
                "标注状态": ["已冻结"] * 5 + ["待复核"],
                "严格交付": ["0", "0", "1", "", "", ""],
                "判定理由": ["已核查"] * 6,
                "涉及产品": ["关节"] * 6,
                "证据原句": ["原句"] * 6,
                "证据页序": ["14"] * 6,
                "原文链接": ["https://example.org/report.pdf"] * 6,
                "B原始编码": ["1", "2", "3", "0", "U", ""],
                "D原始编码": ["1", "2", "3", "0", "U", "0"],
            }
        )
        self.features = self.labels[[STAGE, "标注状态", STRICT]].copy()
        self.features["分组"] = self.features[STAGE].map(GROUP)

    def test_public_blind_snapshot(self):
        x = read_features(self.folder, self.codes, frozen=False)
        self.assertEqual(len(x), 601)
        self.assertTrue(x[STAGE].eq("").all())
        self.assertAlmostEqual(x.loc["300607.SZ", KEYWORD], 15.286884)
        self.assertAlmostEqual(x.loc["000021.SZ", SEMANTIC], 0.680817)
        self.assertEqual(x.loc["000021.SZ", KEYWORD], 0)

    def test_any_blind_stage_or_extra_outcome_is_rejected(self):
        name = "文本特征_联调.csv"
        for field in ("模型预测阶段", "业务阶段", "分组", "严格交付", "3日CAR"):
            df = pd.read_csv(self.folder / name, dtype=str, keep_default_na=False)
            df.loc[0, field] = "1"
            with tempfile.TemporaryDirectory() as temp, self.assertRaises(ValueError):
                df.to_csv(Path(temp) / name, index=False, encoding="utf-8-sig")
                read_features(Path(temp), self.codes, frozen=False)

    def test_code_sets_and_duplicates(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "表.csv"
            for text in [
                "000001.SZ\n000001.SZ",
                "000001.SZ",
                "1",
                "000001.sz",
                "000001.SZ\n000002.SZ",
            ]:
                path.write_text("代码\n" + text, encoding="utf8")
                with self.assertRaises(ValueError):
                    keyed(path, self.codes)

    def test_mixed_frozen_and_pending_rows_are_legal(self):
        check_frozen(self.features, self.labels)

    def test_failed_freeze_checks(self):
        for key, index, value in [
            ("B原始编码", 0, ""),
            ("D原始编码", 1, ""),
            ("证据页序", 0, "0"),
            ("判定理由", 0, " "),
            ("证据原句", 0, ""),
            ("标注状态", 1, "待复核"),
            (STRICT, 0, "1"),
            (STAGE, 0, "3"),
        ]:
            bad = self.labels.copy()
            bad.loc[index, key] = value
            with self.subTest(key), self.assertRaises(ValueError):
                check_frozen(self.features, bad)

    def test_bad_group_mappings_even_when_repeated_in_both_files(self):
        self.features.loc[3, "分组"] = "研发组"
        with self.assertRaises(ValueError):
            check_frozen(self.features, self.labels)
        self.features.loc[3, "分组"] = "无明确业务"
        self.features.loc[1, STRICT] = self.labels.loc[1, STRICT] = "1"
        with self.assertRaises(ValueError):
            check_frozen(self.features, self.labels)

    def test_no_frozen_records_no_group_analysis(self):
        with self.assertRaisesRegex(ValueError, "尚无已冻结"):
            check_frozen(self.features.tail(1), self.labels.tail(1))

    def test_personal_form_preserves_edits(self):
        with tempfile.TemporaryDirectory() as folder:
            previous = Path(folder) / "D_公司标注.csv"
            row = dict.fromkeys(COLUMNS, "")
            row.update(代码="300607.SZ", 阶段编码="U", 疑点或分歧="待讨论")
            save(previous, [row])
            roster = {k: {"简称": "示例", "半年报": "link"} for k in ["688795.SH", "300607.SZ"]}
            new = worksheet(roster, previous)
            self.assertEqual(new[0]["疑点或分歧"], "待讨论")
            self.assertEqual(new[1]["阶段编码"], "")

    def test_broad_product_index_adds_pages_without_classification(self):
        chapter = (
            "【PDF页3】四足机\n器人【PDF页5】机动车视觉感知。机器人。"
            "【PDF页9】为割草机器人提供导航定位。【PDF页10】机器人运动控制"
        )
        self.assertEqual(product_pages(chapter), {3, 9, 10})


class PopulationTests(unittest.TestCase):
    def setUp(self):
        self.data, _ = simulate(316, 8)
        self.data[STAGE] = ["0", "1", "2", "3", "3", "U", "", "1"]
        self.data[STRICT] = ["", "0", "0", "0", "1", "", "", "0"]
        self.data["模型预测阶段"] = "3"
        self.data.loc["demo-0007", "标注状态"] = "待复核"

    def test_stage_and_strict_populations(self):
        main = eligible(self.data, PRIMARY)
        self.assertEqual(main[STAGE].tolist(), ["1", "2", "3", "3"])
        np.testing.assert_array_equal(exposure(main, PRIMARY), [0, 1, 1, 1])
        self.assertEqual(eligible(self.data, DELIVERY).index.tolist(), ["demo-0001", "demo-0004"])

    def test_balanced_subset_and_feature_scaling(self):
        self.data.loc["demo-0000", KEYWORD] = np.nan
        self.data.loc["demo-0001", SEMANTIC] = np.nan
        self.data.loc["demo-0002", "20日CAR"] = np.nan
        a, b = (eligible(self.data, study) for study in (KEYWORD, SEMANTIC))
        self.assertTrue(a.index.equals(b.index))
        self.assertEqual(len(a), 6)
        self.assertEqual(len(eligible(self.data, SEMANTIC, balanced=True)), 5)
        self.assertAlmostEqual(exposure(b, SEMANTIC).std(ddof=1), 1)

    def test_outcome_and_missingness_flags_are_never_controls(self):
        x = covariates(self.data, PRIMARY)
        self.data["3日CAR"] = -100
        self.data["行业参考"] = "未核对的行业"
        self.data["主表可用"] = False
        self.data["模型预测阶段"] = "0"
        pd.testing.assert_frame_equal(x, covariates(self.data, PRIMARY))
        self.assertNotIn(KEYWORD, covariates(self.data, SEMANTIC))
