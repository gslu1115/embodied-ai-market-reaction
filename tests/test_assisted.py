"""Offline v04-ai tests. No firm codes or judgments from the private release."""

import json
import tempfile
import unittest
from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

from handoff import FIELDS, GROUP, LABELS
from market.assisted_labels import (
    BROAD_STRICT,
    HUMANOID_STRICT,
    MASTER,
    MASTER_FIELDS,
    PROJECT_FIELDS,
    STATUS,
    VERSION,
    read_assisted,
    validate_stages,
    verify_release,
)
from market.assisted_overview import overview
from market.assisted_study import crosswalk, estimate, follow_up, select_stages
from market.contract import (
    BROAD,
    HUMANOID,
    INVESTMENT,
    KEYWORD,
    RELEVANCE,
    RELEVANCE_FILE,
    SEMANTIC,
    STAGE,
    STRICT,
    read_features,
)
from market.demo import simulate
from market.dml import Settings
from market.samples import (
    DELIVERY,
    DIRECT,
    MAIN,
    NO_INVESTMENT,
    PRIMARY,
    PROJECT,
    PROJECT_DELIVERY,
    covariates,
    eligible,
    exposure,
)
from run import main


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def sample_data():
    data, daily = simulate(132, 120)
    data = data.drop(columns=[STAGE, STRICT])
    data[BROAD] = list("111223330U") * 12
    data[HUMANOID] = list("0111232U00") * 12
    data[BROAD_STRICT] = ["0", "0", "0", "0", "0", "1", "1", "0", "", ""] * 12
    data[HUMANOID_STRICT] = ["", "0", "0", "0", "0", "1", "0", "", "", ""] * 12
    data[INVESTMENT] = list("1000000000") * 12
    data[RELEVANCE] = ["0", "1", "1", "1", "1", "1", "1", "U", "", ""] * 12
    data["标注状态"] = STATUS
    return data, daily


class ReleaseContract(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.folder = self.root / "labels"
        self.folder.mkdir()
        (self.root / "半年报章节").mkdir()
        (self.root / "复算输出").mkdir()
        code = "000001.SZ"
        url = "https://example.org/test.pdf"
        self.codes = pd.Index([code], name="代码")
        (self.root / "半年报章节/000001.txt").write_text(
            "【PDF页2】清扫机器人销售【PDF页5】人形项目研发", encoding="utf8"
        )
        self.write(self.root / "复算输出/02_待标注公司.csv", {"代码": code, "半年报": url})
        blind = dict.fromkeys(FIELDS, "")
        blind.update(
            {
                "代码": code,
                "简称": "合成样本",
                "报告字符数": "1000",
                "数据集": "开发",
                "人形机器人次数": "1",
                "具身智能次数": "0",
                "进展同句数": "1",
                "有效段数": "5",
                KEYWORD: "10",
                SEMANTIC: "0.419",
                "标注状态": "未审阅",
            }
        )
        self.write(self.root / "文本特征_联调.csv", blind)
        self.preview = read_features(self.root, self.codes, frozen=False)
        identity = {"代码": code, "简称": "合成样本", "标注状态": STATUS}
        stage = {**identity, STAGE: "3", STRICT: "1"}
        master = {
            **identity,
            "序号": "1",
            "版本": VERSION,
            "双方人工确认": "否",
            "数据集": "开发",
            BROAD: "3",
            BROAD_STRICT: "1",
            HUMANOID: "1",
            HUMANOID_STRICT: "0",
            "广义分组": GROUP["3"],
            "人形分组": GROUP["1"],
            RELEVANCE: "1",
            INVESTMENT: "0",
        }
        self.write(self.folder / MASTER, master, MASTER_FIELDS)
        self.write(self.folder / "文本特征.csv", {**blind, **stage, "分组": GROUP["3"]}, FIELDS)
        self.write(
            self.folder / "阶段标签.csv",
            {
                **stage,
                "B原始编码": "3",
                "D原始编码": "2",
                "涉及产品": "清扫机器人",
                "证据页序": "2",
                "证据原句": "清扫机器人销售",
                "原文链接": url + "#page=2",
                "判定理由": "已销售",
            },
            LABELS,
        )
        self.write(
            self.folder / "人形阶段.csv",
            {
                **identity,
                "A人形原始": "1",
                "D人形原始": "1",
                HUMANOID: "1",
                HUMANOID_STRICT: "0",
                RELEVANCE: "1",
                "涉及产品（含广义）": "人形项目",
                "证据页序": "5",
                "证据原句": "人形项目研发",
                "原文链接": url + "#page=5",
                "判定理由": "研发阶段",
            },
            PROJECT_FIELDS,
        )
        self.write(self.folder / RELEVANCE_FILE, {"代码": code, RELEVANCE: "1"})
        self.seal()

    @staticmethod
    def write(path, item, columns=None):
        pd.DataFrame([item], columns=columns).fillna("").to_csv(
            path, index=False, encoding="utf-8-sig"
        )

    def seal(self):
        record = {
            "版本": VERSION,
            "状态": STATUS,
            "双人独立人工冻结": False,
            "文件": {p.name: digest(p) for p in self.folder.glob("*.csv")},
            "行数": {Path(MASTER).stem: 1},
        }
        path = self.folder / "SHA256.json"
        path.write_text(json.dumps(record, ensure_ascii=False), encoding="utf8")
        self.fingerprint = digest(path)

    def read(self):
        return read_assisted(self.folder, self.fingerprint, self.root, self.root, self.preview)

    def test_valid_two_scopes_never_promote_human_state(self):
        sample = self.read()
        self.assertEqual(sample[BROAD].iat[0], "3")
        self.assertEqual(sample[HUMANOID].iat[0], "1")
        self.assertEqual(sample["标注状态"].iat[0], STATUS)
        self.assertFalse(set(["模型预测阶段", "简称", "原文链接", "判定理由"]) & set(sample))
        with self.assertRaisesRegex(ValueError, "未知标注状态"):
            read_features(self.folder, self.codes, frozen=True, snapshot=self.root)

    def test_changed_manifest_or_content_fails_closed(self):
        with self.assertRaisesRegex(ValueError, "指纹"):
            verify_release(self.folder, "0" * 64)
        file = self.folder / MASTER
        file.write_bytes(file.read_bytes() + b"\n")
        with self.assertRaisesRegex(ValueError, "变动"):
            self.read()
        self.write(self.folder / "unknown.csv", {"x": 1})
        with self.assertRaisesRegex(ValueError, "清单"):
            self.read()

    def test_even_rehashed_inconsistent_inputs_fail(self):
        for name, field, value in [
            ("人形阶段.csv", "证据页序", "3"),
            ("阶段标签.csv", "证据原句", "已送样"),
            ("文本特征.csv", "模型预测阶段", "1"),
            ("文本特征.csv", SEMANTIC, "0.6"),
            ("文本特征.csv", "标注状态", "已冻结"),
            (RELEVANCE_FILE, RELEVANCE, "U"),
            (MASTER, BROAD_STRICT, "0"),
            (MASTER, "双方人工确认", "是"),
            (MASTER, RELEVANCE, ""),
            (MASTER, HUMANOID_STRICT, "1"),
        ]:
            with self.subTest(name=name, field=field):
                f = self.folder / name
                raw = f.read_bytes()
                frame = pd.read_csv(f, dtype=str, keep_default_na=False)
                frame[field] = value
                frame.to_csv(f, index=False, encoding="utf-8-sig")
                self.seal()
                with self.assertRaises(ValueError):
                    self.read()
                f.write_bytes(raw)

    def test_incompatible_project_progress_is_rejected(self):
        master = pd.read_csv(self.folder / MASTER, dtype=str, keep_default_na=False)
        master[BROAD] = "1"
        master[BROAD_STRICT] = "0"
        master["广义分组"] = GROUP["1"]
        master[HUMANOID] = "2"
        master["人形分组"] = GROUP["2"]
        with self.assertRaisesRegex(ValueError, "广义业务"):
            validate_stages(master)


class Comparisons(unittest.TestCase):
    def setUp(self):
        self.data, self.daily = sample_data()
        self.settings = Settings(seed=123, trees=3)

    def test_reclassifies_own_project_without_changing_broad_stage(self):
        initial = self.data.copy()
        direct = select_stages(self.data, DIRECT)
        project = select_stages(self.data, PROJECT)
        pd.testing.assert_index_equal(direct.index, project.index)
        self.assertEqual(len(direct), 72)
        self.assertEqual(sum(exposure(direct, DIRECT)), 48)
        self.assertEqual(sum(exposure(project, PROJECT)), 36)
        cross = crosswalk(direct)
        self.assertEqual(len(cross), 9)
        self.assertEqual(cross["公司数"].sum(), 72)
        self.assertEqual(
            cross.loc[(cross[BROAD] == "2") & (cross[HUMANOID] == "1"), "公司数"].item(), 12
        )
        pd.testing.assert_frame_equal(self.data, initial)

    def test_unknown_is_not_other_and_strict_needs_delivery(self):
        counts = {PRIMARY: 96, DELIVERY: 60, PROJECT: 72, PROJECT_DELIVERY: 48, NO_INVESTMENT: 84}
        for name, n in counts.items():
            frame = select_stages(self.data, name)
            self.assertEqual(len(frame), n)
            self.assertTrue(frame[STAGE].isin(["1", "2", "3"]).all())
            self.assertTrue(eligible(frame, PRIMARY).empty)
        self.assertEqual(select_stages(self.data, PRIMARY)[RELEVANCE].eq("U").sum(), 12)
        self.assertEqual(select_stages(self.data, PROJECT_DELIVERY)[STRICT].eq("1").sum(), 12)
        self.data.iloc[0, self.data.columns.get_loc("标注状态")] = "已冻结"
        with self.assertRaises(ValueError):
            select_stages(self.data, PRIMARY)

    def test_full_results_and_shared_panel_use_correct_company_sets(self):
        self.data.loc[self.data.index[0], "20日CAR"] = np.nan
        tables = estimate(self.data, self.daily, self.settings)
        counts = tables["分组样本"].set_index("研究")
        self.assertEqual(counts.loc[PRIMARY, ["主窗口", "共同样本"]].tolist(), [96, 95])
        self.assertEqual(counts.loc[PROJECT, ["主窗口", "共同样本"]].tolist(), [72, 72])
        model = tables["模型对照"]
        for name, table in ((PRIMARY, "事件路径"), (PROJECT, "人形事件路径")):
            main = select_stages(self.data, name)
            common = main.dropna(subset=["20日CAR"])
            means = common.groupby(common[STAGE].ne("1"))[MAIN].mean()
            self.assertAlmostEqual(means[True] - means[False], tables[table]["组间差"].iloc[2])
        self.assertFalse(
            (model["研究"].eq(PROJECT_DELIVERY) & model["模型"].str.startswith("DML")).any()
        )
        self.assertEqual(model.loc[model["研究"].eq(SEMANTIC), "样本量"].max(), len(self.data))
        self.assertTrue(model["窗口Holm_p"].dropna().between(0, 1).all())

    def test_joint_coefficients_match_one_linear_fit_with_fixed_units(self):
        main = select_stages(self.data, PRIMARY)
        text = eligible(self.data, SEMANTIC)
        extra = follow_up(main, text, self.settings)
        rows = [
            r for r in extra.models if r["口径"] == "同样本联合调整" and r["模型"] == "OLS · 完整"
        ]
        self.assertEqual(len(rows), 2)
        z = (main[SEMANTIC] - text[SEMANTIC].mean()) / text[SEMANTIC].std(ddof=1)
        design = np.column_stack(
            [np.ones(len(main)), z, exposure(main, PRIMARY), covariates(main, PRIMARY)]
        )
        truth = np.linalg.lstsq(design, main[MAIN].to_numpy(), rcond=None)[0]
        np.testing.assert_allclose([r["估计值"] for r in rows], truth[1:3], atol=1e-9)
        self.assertAlmostEqual(rows[0]["原量纲标准差"], text[SEMANTIC].std())

    def test_wrong_daily_population_stops_analysis(self):
        with self.assertRaisesRegex(ValueError, "一一对应"):
            estimate(self.data, self.daily.iloc[:-1], self.settings)

    def test_overview_handles_only_an_overall_forest_limit(self):
        tables = {
            "模型对照": pd.DataFrame(
                [
                    {
                        "研究": PRIMARY,
                        "口径": "主窗口",
                        "模型": "均值差",
                        "样本量": 100,
                        "估计值": 0.1,
                        "下限": -1.0,
                        "上限": 1.2,
                        "p值": 0.85,
                    }
                ]
            ),
            "追加对照": pd.DataFrame(),
            "估计限制": pd.DataFrame([{"研究": PRIMARY, "原因": "少于 200 家"}]),
        }
        html = overview(tables)
        self.assertIn("100 家", html)
        self.assertIn("本次未运行因果森林", html)
        self.assertNotIn("三种调整结果都包含零", html)

    def test_cli_preserves_legacy_directories_and_private_fields(self):
        features = self.data[
            [
                BROAD,
                BROAD_STRICT,
                HUMANOID,
                HUMANOID_STRICT,
                RELEVANCE,
                INVESTMENT,
                KEYWORD,
                SEMANTIC,
                "报告字符数",
                "标注状态",
            ]
        ]
        audit = SimpleNamespace(
            companies=self.data.drop(columns=features.columns),
            features=features,
            counts={"候选": len(self.data)},
            panel=SimpleNamespace(daily=self.daily),
        )
        with tempfile.TemporaryDirectory() as tmp:
            args = [
                "assisted",
                "--labels",
                tmp,
                "--workspace",
                tmp,
                "--seal",
                "a" * 64,
                "--skip-forest",
                "--tables-only",
            ]
            with (
                patch("market.pipeline.audit", return_value=audit),
                patch("market.pipeline.input_hashes", return_value={}),
                patch("market.pipeline.read_assisted", return_value=features),
                patch("market.pipeline.verify_release"),
                patch("market.pipeline.Settings", return_value=self.settings),
                redirect_stdout(StringIO()),
            ):
                self.assertEqual(main(args), 0)
            root = Path(tmp)
            self.assertEqual([p.name for p in root.iterdir()], ["assisted"])
            output = root / "assisted"
            report = (output / "报告.html").read_text(encoding="utf8")
            self.assertIn("AI 辅助", report)
            self.assertNotIn("demo-0001", report)
            self.assertNotIn("<img", report)
            meta = json.loads((output / "运行记录.json").read_text(encoding="utf8"))
            self.assertFalse(meta["因果森林"])
            self.assertFalse(meta["辅助分析"]["双人独立人工冻结"])
            for file in output.glob("*.csv"):
                frame = pd.read_csv(file)
                self.assertTrue(frame["运行模式"].str.contains("v04-ai").all())
                self.assertFalse({"代码", "简称", "证据原句", "B原始编码"} & set(frame))


if __name__ == "__main__":
    unittest.main()
