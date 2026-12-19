import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

from corpus import rows, save
from handoff import FIELDS, LABELS
from market.audit import verify_finance
from market.contract import (
    FINANCE,
    KEYWORD,
    RELEVANCE,
    RELEVANCE_FILE,
    SEMANTIC,
    STAGE,
    aligned_features,
    read_features,
)
from market.demo import simulate
from market.dml import Settings
from market.experiments import run
from market.report import report
from market.robustness import interaction_slopes, leave_one_out
from market.samples import PRIMARY, covariates, exposure
from market.snapshot import load_json, save_json
from run import main


class FrozenInputs(unittest.TestCase):
    """The evidence fixture is fully synthetic and cannot unlock a real study."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.data = Path(self.temp.name) / "snapshot"
        self.codes = pd.Index(["000001.SZ", "600005.SH"], name="代码")
        features, labels, reports = [], [], []
        (self.data / "半年报章节").mkdir(parents=True)
        for code in self.codes:
            url = f"https://example.org/{code}.pdf"
            common = {
                "代码": code,
                "简称": "模拟",
                "标注状态": "已冻结",
                STAGE: "1",
                "严格交付": "0",
            }
            features.append(
                {
                    **dict.fromkeys(FIELDS, ""),
                    **common,
                    "分组": "研发组",
                    "模型预测阶段": "3",
                    "数据集": "开发",
                    "报告字符数": 1000,
                    "人形机器人次数": 1,
                    "具身智能次数": 0,
                    "进展同句数": 1,
                    "有效段数": 3,
                    KEYWORD: 10,
                    SEMANTIC: 0.6,
                }
            )
            labels.append(
                {
                    **dict.fromkeys(LABELS, ""),
                    **common,
                    "B原始编码": "2",
                    "D原始编码": "1",
                    "原文链接": url + "#page=8",
                    "判定理由": "双人裁定",
                    "涉及产品": "关节",
                    "证据原句": "关节在研",
                    "证据页序": "8",
                }
            )
            reports.append({"代码": code, "半年报": url})
            (self.data / "半年报章节" / f"{code[:6]}.txt").write_text(
                "【PDF页8】关节\n在研【PDF页9】其他内容", encoding="utf8"
            )
        save(self.data / "文本特征.csv", features)
        save(self.data / "复算输出/02_待标注公司.csv", reports)
        self.labels = labels

    def load(self):
        save(self.data / "阶段标签.csv", self.labels)
        return read_features(self.data, self.codes, frozen=True, snapshot=self.data)

    def test_valid_evidence_reordered_by_code(self):
        self.labels.reverse()
        frozen = self.load()
        self.assertTrue(frozen.index.equals(self.codes))
        self.assertTrue(frozen[STAGE].eq("1").all())
        self.assertNotIn("模型预测阶段", frozen)
        self.assertNotIn("B原始编码", frozen)

    def test_mismatched_page_and_wrong_quote_fail(self):
        for key, value in [
            ("证据原句", "已量产"),
            ("证据页序", "9"),
            ("原文链接", "https://example.org/other.pdf#page=8"),
        ]:
            old = self.labels[0][key]
            self.labels[0][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.load()
            self.labels[0][key] = old

    def test_wrong_bom_is_not_silently_accepted(self):
        path = self.data / "文本特征.csv"
        path.write_bytes(path.read_bytes()[3:])
        with self.assertRaisesRegex(ValueError, "BOM"):
            self.load()

    def test_optional_file_matches_by_code_and_must_cover_every_company(self):
        flag = [{"代码": code, RELEVANCE: str(i)} for i, code in enumerate(self.codes)]
        save(self.data / RELEVANCE_FILE, flag[::-1])
        self.assertEqual(self.load()[RELEVANCE].tolist(), ["0", "1"])
        save(self.data / RELEVANCE_FILE, flag[:1])
        with self.assertRaisesRegex(ValueError, "缺少"):
            self.load()

    def test_optional_column_does_not_relax_schema_or_override_disagreement(self):
        path = self.data / "文本特征.csv"
        features = rows(path)
        for row in features:
            row[RELEVANCE] = "1"
        save(path, features)
        self.assertEqual(self.load()[RELEVANCE].tolist(), ["1", "1"])
        for row in self.labels:
            row[RELEVANCE] = "0"
        with self.assertRaisesRegex(ValueError, "不一致"):
            self.load()
        for row in features:
            row["三日收益"] = "0"
        save(path, features)
        with self.assertRaisesRegex(ValueError, "表头"):
            self.load()

    def test_relevance_rejects_predictions_and_preview_values(self):
        for row in self.labels:
            row[RELEVANCE] = "预测直接相关"
        with self.assertRaisesRegex(ValueError, "相关性只能"):
            self.load()
        features = rows(self.data / "文本特征.csv")
        for row in features:
            row[RELEVANCE] = "1"
        save(self.data / "文本特征_联调.csv", features)
        with self.assertRaisesRegex(ValueError, "表头"):
            read_features(self.data, self.codes, frozen=False)

    def test_no_late_financials(self):
        save_json(
            self.data / "balance.json",
            {
                "000001": {
                    "SECURITY_CODE": "000001",
                    "REPORT_DATE": "2026-09-30",
                    "NOTICE_DATE": "2026-10-16",
                }
            },
        )
        save_json(
            self.data / "profit.json",
            {
                "000001": {
                    "SECURITY_CODE": "000001",
                    "REPORTDATE": "2026-09-30",
                    "NOTICE_DATE": "2026-10-16",
                    "UPDATE_DATE": "2026-11-10",
                }
            },
        )
        row = {"财务最近日期": "2026-11-10", "行业参考": "", **dict.fromkeys(FINANCE, np.nan)}
        table = pd.DataFrame([row], index=["000001.SZ"])
        self.assertTrue(verify_finance(self.data, table).empty)
        table.loc["000001.SZ", "加权ROE_pct"] = 0
        with self.assertRaisesRegex(ValueError, "截止日后"):
            verify_finance(self.data, table)

    def test_frozen_handoff_cannot_change_a_split_or_semantic_score(self):
        preview = self.load()
        for key, value in [("数据集", "试标"), (SEMANTIC, 0.61), (KEYWORD, 9)]:
            altered = preview.copy()
            altered.loc[self.codes[0], key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                aligned_features(self.data, altered, self.data)

    def test_formal_cli_with_only_synthetic_companies_and_too_few_groups(self):
        # Substitute the market audit only. The actual CLI, evidence reader, join, sample
        # rules and reporting code must handle a frozen delivery with no comparison group.
        preview = self.load()
        preview[[STAGE, "严格交付"]] = ""
        preview["标注状态"] = "未审阅"
        prices, daily = simulate(8, 2)
        prices.index = daily.index = self.codes
        fixture = SimpleNamespace(
            features=preview,
            companies=prices.drop(columns=[*preview.columns, RELEVANCE], errors="ignore"),
            panel=SimpleNamespace(daily=daily),
            counts={"候选": 2},
        )
        for name in [
            "文本特征_联调.csv",
            "BGE入选段落.csv",
            "复算输出/01_公司覆盖.csv",
            "复算输出/05_事前变量.csv",
            "复算输出/06_市场反应.csv",
        ]:
            (self.data / name).touch()
        save(self.data / "公司清单.csv", [{"代码": code} for code in self.codes])
        save(self.data / RELEVANCE_FILE, [{"代码": code, RELEVANCE: "1"} for code in self.codes])
        path = str(self.data)
        args = [
            "formal",
            "--workspace",
            self.temp.name,
            "--labels",
            path,
            "--delivery",
            path,
            "--tables-only",
            "--skip-forest",
        ]
        with patch("market.pipeline.audit", return_value=fixture), patch("builtins.print"):
            self.assertEqual(main(args), 0)
        out = self.data.parent / "formal"
        record = load_json(out / "运行记录.json")
        self.assertEqual(record["冻结阶段"], {"1": 2})
        self.assertIn("冻结/" + RELEVANCE_FILE, record["输入SHA256"])
        self.assertIn("估计限制.csv", record["本次产物SHA256"])
        self.assertNotIn("模型对照.csv", record["本次产物SHA256"])
        self.assertNotIn("关节在研", (out / "报告.html").read_text(encoding="utf8"))


class ReportingTests(unittest.TestCase):
    def test_leave_out_includes_cross_listings(self):
        sample, _ = simulate(124, 160)
        checks = leave_one_out(sample, PRIMARY)
        removed = next(r for r in checks if r["剔除项"] == "主题甲")
        self.assertEqual(removed["剔除数"], sample["来源主题"].str.contains("主题甲").sum())
        self.assertGreater(removed["剔除数"], sample["来源主题"].eq("主题甲").sum())

    def test_interaction_slope_direction_and_scale(self):
        sample, _ = simulate(12345, 400)
        d = exposure(sample, PRIMARY)
        design = covariates(sample, PRIMARY)
        size = design["总资产自然对数"].to_numpy()
        y = 1.2 * d * (size - size.mean()) / size.std(ddof=1) + 0.01 * np.sin(size)
        fit = interaction_slopes(design, y, d, PRIMARY)
        self.assertAlmostEqual(fit[0]["估计值"], 1.2, places=2)

    def test_reports_contain_no_company_rows_or_raw_predictions(self):
        sample, daily = simulate(13, 80)
        out = run(sample, daily, Settings(trees=3), grouped=True, explore=False)
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            path, outputs = report(folder, "demo", [], out.tables(), 13)
            self.assertEqual(set(outputs), set(folder.iterdir()))
            html = path.read_text(encoding="utf8")
            self.assertIn("模拟数据", html)
            self.assertNotIn("demo-00", html)
            self.assertNotIn("模型预测阶段", html)
            for file in folder.glob("*.csv"):
                text = file.read_text(encoding="utf-8-sig")
                self.assertIn("模拟数据", text)
                self.assertNotIn("demo-00", text)
