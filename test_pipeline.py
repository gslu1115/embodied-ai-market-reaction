"""Small offline regression checks. No model download or network required."""

import json
import tempfile
import unittest
from pathlib import Path

from blind_forms import COLUMNS, refresh
from build_pool import parse
from corpus import ROOT, rows, split_companies
from handoff import agreement, keyed, label_row
from review import BACKGROUND, CONTEXT, PRIORITY, get_roe, review_sentence


class TestPool(unittest.TestCase):
    def test_subtables(self):
        text = """7.3 期末持仓
7.3.1 期末指数
1
002008
大族激光
100
123.40
0.10
7.3.2 期末积极投资
1 688795 摩尔线程 3,692 2,499,262.48 0.18
2 001248 华润新能源 66,666 673,993.26 0.05
7.4 报告期
1 000001 示例公司 10 100 1.00"""
        self.assertEqual(
            [(r[0], r[2]) for r in parse(text)], [("7.3.1", "002008"), ("7.3.2", "688795")]
        )

    def test_snapshot(self):
        pool = rows(ROOT / "pool.csv")
        self.assertEqual(len(pool), 601)
        holdings = rows(ROOT / "holdings.csv")
        self.assertEqual(len(holdings), 837)
        self.assertEqual({h["代码"] for h in holdings}, {r["代码"] for r in pool})
        self.assertEqual(
            [
                h["权重百分比"]
                for h in holdings
                if h["代码"] == "688795" and h["持仓小节"] == "7.3.2"
            ],
            ["0.18"],
        )
        split = split_companies(pool)
        self.assertEqual(list(split.values()).count("试标"), 12)
        self.assertTrue(
            all(split[c] != "测试" for c in ["688290", "002979", "301413", "688795", "300607"])
        )
        self.assertEqual(split, split_companies(pool[::-1]))


class TestSource(unittest.TestCase):
    def test_roe_needs_original_source(self):
        evidence = json.loads((ROOT / "roe_sources.json").read_text(encoding="utf8"))
        for code, source in evidence.items():
            data = dict(
                WEIGHTAVG_ROE=None,
                SECURITY_CODE=code,
                REPORTDATE="2026-09-30",
                NOTICE_DATE=source["published"],
                UPDATE_DATE=source["published"],
            )
            self.assertIsNone(get_roe(code, data, {}, "2026-11-09")[0])
            self.assertEqual(get_roe(code, data, evidence, "2026-11-09")[0], 0)
            self.assertIsNone(get_roe(code, data, evidence, "2026-09-29")[0])
            data["WEIGHTAVG_ROE"] = 1.5
            self.assertEqual(get_roe(code, data, evidence, "2026-11-09")[0], 1.5)

    def test_false_positives(self):
        for line in (
            "人形机器人量产元年，全年出货量预计可达十万台",
            "据工信部统计及预测，全球人形机器人出货将增长",
            "根据产业发展报告，中国人形机器人出货量上升",
        ):
            self.assertEqual(review_sentence(line), BACKGROUND)
        self.assertEqual(review_sentence("量产笔记本电脑，未来将持续向具身智能拓展"), CONTEXT)
        self.assertEqual(review_sentence("公司已在具身智能领域获得批量订单"), PRIORITY)


class TestReview(unittest.TestCase):
    def test_preserve_by_ticker(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "edits.csv"
            path.write_text("代码,阶段编码,说明\n300607.SZ,2,已查\n", encoding="utf8")
            result = refresh(path, [{"代码": "688795.SH"}, {"代码": "300607.SZ"}], COLUMNS)
            self.assertEqual(result[1]["说明"], "已查")
            self.assertEqual(result[0]["阶段编码"], "")

    def test_never_freeze_machine_answers(self):
        base = {"代码": "300607.SZ", "简称": "拓斯达", "报告链接": "example"}
        first = {"阶段编码": "2", "涉及产品": "样件", "证据页序": "14", "证据原句": "客户测试"}
        self.assertEqual(label_row(base, first, {}, {})["业务阶段"], "")
        self.assertEqual(label_row(base, first, first, {"最终编码": "2"})["标注状态"], "待复核")
        decision = {"最终编码": "2", "双方已确认": "是", "判定理由": "双人核对"}
        self.assertEqual(label_row(base, first, first, decision)["严格交付"], "0")
        with self.assertRaises(ValueError):
            label_row(base, first, {}, decision)

    def test_duplicate_and_missing(self):
        with self.assertRaises(ValueError):
            keyed([{"代码": "000001.SZ"}] * 2)
        with self.assertRaises(ValueError):
            keyed([], {"000001.SZ"})
        self.assertEqual(agreement([])["已双标"], 0)


if __name__ == "__main__":
    unittest.main()
