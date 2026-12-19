"""Read an AI-assisted release without modifying labels or the human-review contract."""

import json
from hashlib import sha256
from pathlib import Path

import pandas as pd

from handoff import FIELDS, GROUP, LABELS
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
    keyed,
    verify_evidence,
)

VERSION = "v04-ai"
STATUS = "AI辅助已冻结"
MASTER = "双口径冻结标签.csv"
REQUIRED = {MASTER, "文本特征.csv", "阶段标签.csv", "人形阶段.csv", RELEVANCE_FILE}
BROAD_STRICT = "广义严格交付"
HUMANOID_STRICT = "人形严格交付"
STAGES = ("0", "1", "2", "3", "U")
ACTIVE = ("1", "2", "3")
MASTER_FIELDS = [
    "序号",
    "代码",
    "简称",
    "数据集",
    BROAD,
    BROAD_STRICT,
    HUMANOID,
    HUMANOID_STRICT,
    RELEVANCE,
    "广义分组",
    "人形分组",
    INVESTMENT,
    "A广义来源",
    "裁定类型",
    "标注状态",
    "版本",
    "双方人工确认",
]
PROJECT_FIELDS = [
    "代码",
    "简称",
    "A人形原始",
    "D人形原始",
    HUMANOID,
    HUMANOID_STRICT,
    RELEVANCE,
    "标注状态",
    "涉及产品（含广义）",
    "证据页序",
    "证据原句",
    "原文链接",
    "判定理由",
]


def verify_release(folder: Path, seal: str) -> dict:
    """Compare to a separately recorded digest. Only follow files in this directory."""
    raw = (folder / "SHA256.json").read_bytes()
    if sha256(raw).hexdigest() != seal.lower():
        raise ValueError("冻结清单与指定指纹不一致")
    manifest = json.loads(raw)
    if (
        manifest.get("版本") != VERSION
        or manifest.get("状态") != STATUS
        or manifest.get("双人独立人工冻结") is not False
    ):
        raise ValueError("本入口仅接收 v04-ai 辅助版本")
    files = manifest.get("文件")
    present = {file.name: file for file in folder.glob("*.csv") if file.is_file()}
    if not isinstance(files, dict) or set(files) != set(present) or not REQUIRED <= set(present):
        raise ValueError("冻结目录与清单不匹配或缺少必需表")
    for name, file in present.items():
        if file.is_symlink() or sha256(file.read_bytes()).hexdigest() != files[name]:
            raise ValueError(f"冻结文件内容已变动，请核对 {name}")
    return manifest


def validate_stages(master: pd.DataFrame) -> None:
    """Stage 0, unknown, and a missing relevance flag have different meanings."""
    if (
        not master["版本"].eq(VERSION).all()
        or not master["标注状态"].eq(STATUS).all()
        or not master["双方人工确认"].eq("否").all()
        or not master[INVESTMENT].isin(["0", "1"]).all()
    ):
        raise ValueError("辅助标签版本、人工状态或投资标记无效")
    for prefix in ("广义", "人形"):
        stage, strict = master[prefix + "阶段"], master[prefix + "严格交付"]
        if not stage.isin(STAGES).all() or not stage.map(GROUP).equals(master[prefix + "分组"]):
            raise ValueError(f"{prefix}阶段或分组不一致")
        if (
            strict[~stage.isin(ACTIVE)].ne("").any()
            or strict[stage.isin(["1", "2"])].ne("0").any()
            or not strict[stage.eq("3")].isin(["0", "1"]).all()
        ):
            raise ValueError(f"{prefix}严格交付与阶段不匹配")

    broad, project = master[BROAD], master[HUMANOID]
    rank = {"0": 0, "1": 1, "2": 2, "3": 3}
    if (
        (project.isin(ACTIVE) & ~broad.isin(ACTIVE)).any()
        or (project.map(rank) > broad.map(rank)).any()
        or (project.eq("U") & broad.eq("0")).any()
        or (master[HUMANOID_STRICT].eq("1") & master[BROAD_STRICT].ne("1")).any()
    ):
        raise ValueError("人形项目不应超出广义业务范围")
    expected = project.replace({"2": "1", "3": "1"}).where(broad.isin(ACTIVE), "")
    if not expected.equals(master[RELEVANCE]):
        raise ValueError("人形相关性、待定或留空口径不符")


def read_assisted(
    folder: Path, seal: str, delivery: Path, snapshot: Path, preview: pd.DataFrame
) -> pd.DataFrame:
    """Use audited continuous features. Only append the six approved classification fields."""
    manifest = verify_release(folder, seal)
    codes = preview.index
    master = keyed(folder / MASTER, codes, MASTER_FIELDS)
    validate_stages(master)
    original = keyed(delivery / "文本特征_联调.csv", codes, FIELDS)
    text = keyed(folder / "文本特征.csv", codes, FIELDS)
    general = keyed(folder / "阶段标签.csv", codes, LABELS)
    project = keyed(folder / "人形阶段.csv", codes, PROJECT_FIELDS)
    flag = keyed(folder / RELEVANCE_FILE, codes, ["代码", RELEVANCE])
    unchanged = [
        "简称",
        "数据集",
        "关键词频率",
        "BGE语义强度",
        "报告字符数",
        "人形机器人次数",
        "具身智能次数",
        "进展同句数",
        "有效段数",
    ]
    if (
        not text[unchanged].equals(original[unchanged])
        or not master["数据集"].equals(preview["数据集"])
        or text["模型预测阶段"].ne("").any()
    ):
        raise ValueError("冻结表与已核验的联调特征不同或混入模型预测")
    for frame in (text, general, project):
        if not frame["标注状态"].eq(STATUS).all() or not frame["简称"].equals(master["简称"]):
            raise ValueError("交付表的状态或简称不一致")
    for frame in (general, text):
        if not frame[STAGE].equals(master[BROAD]) or not frame[STRICT].equals(master[BROAD_STRICT]):
            raise ValueError("广义证据或特征与双口径标签不一致")
    if not text["分组"].equals(master["广义分组"]):
        raise ValueError("广义分组不一致")
    for name in (HUMANOID, HUMANOID_STRICT, RELEVANCE):
        if not project[name].equals(master[name]):
            raise ValueError("人形证据与双口径标签不一致")
    if not flag[RELEVANCE].equals(master[RELEVANCE]):
        raise ValueError("人形相关性补表不一致")
    for frame, stage, product, raw in (
        (general, STAGE, "涉及产品", ["B原始编码", "D原始编码"]),
        (project, HUMANOID, "涉及产品（含广义）", ["A人形原始", "D人形原始"]),
    ):
        required = (product, "证据页序", "证据原句", "原文链接")
        active = frame[stage].isin(ACTIVE)
        if (
            not frame[raw].isin(STAGES).all().all()
            or frame["判定理由"].str.strip().eq("").any()
            or any(frame.loc[active, col].str.strip().eq("").any() for col in required)
        ):
            raise ValueError("原判、裁定理由或业务证据不完整")
        verify_evidence(frame.rename(columns={stage: STAGE}), snapshot)
    if manifest.get("行数", {}).get(MASTER[:-4]) != len(master):
        raise ValueError("标签总数与冻结记录不符")
    selected = [BROAD, BROAD_STRICT, HUMANOID, HUMANOID_STRICT, RELEVANCE, INVESTMENT, "标注状态"]
    continuous = preview[[KEYWORD, SEMANTIC, "报告字符数", "数据集"]]
    return continuous.join(master[selected], validate="one_to_one")
