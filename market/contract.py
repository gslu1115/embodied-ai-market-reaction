"""One company per row. The A → B boundary is checked before any modeling."""

import re
from pathlib import Path

import numpy as np
import pandas as pd

from handoff import FIELDS, GROUP, LABELS
from market.events import MOMENTUM, VOLATILITY, WINDOWS, verify_numeric

KEYWORD = "关键词频率"
SEMANTIC = "BGE语义强度"
STAGE = "业务阶段"
STRICT = "严格交付"
RELEVANCE = "人形机器人相关性"
RELEVANCE_FILE = RELEVANCE + ".csv"
BROAD = "广义阶段"
HUMANOID = "人形阶段"
INVESTMENT = "以战略投资布局"
BLIND_FIELDS = [STAGE, "分组", "模型预测阶段", STRICT]
FINANCE = ["总资产自然对数", "资产负债率_pct", "加权ROE_pct", "营收同比_pct"]
TRADING = [MOMENTUM, VOLATILITY]
CONTROLS = TRADING + FINANCE


def keyed(
    path: Path, expected: pd.Index | None = None, fields=None, *, optional=()
) -> pd.DataFrame:
    """Reject mismatches before reordering. Preserve leading zeroes and empty strings."""
    if fields is not None:
        with path.open("rb") as stream:
            if stream.read(3) != b"\xef\xbb\xbf":
                raise ValueError(f"{path.name} 应使用 UTF-8 BOM")
    df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    if fields is not None and [col for col in df if col not in optional] != list(fields):
        raise ValueError(f"{path.name} 表头与交接约定不符")
    if "代码" not in df or df["代码"].duplicated().any():
        raise ValueError(f"{path.name} 缺少代码字段或存在重复代码")
    df = df.set_index("代码", verify_integrity=True)
    if df.index.empty or not df.index.str.fullmatch(r"[0-9]{6}\.(?:SH|SZ)").all():
        raise ValueError(f"{path.name} 代码错误或清单为空")
    if expected is None:
        return df.sort_index()
    if not df.index.sort_values().equals(expected.sort_values()):
        raise ValueError(
            f"{path.name} 缺少 {len(expected.difference(df.index))} 家，"
            f"多出 {len(df.index.difference(expected))} 家，不能合并"
        )
    return df.loc[expected]


def numeric(df: pd.DataFrame, names) -> None:
    for name in names:
        values = df[name].replace("", np.nan)
        df[name] = pd.to_numeric(values, errors="raise")
        if (values.notna() & ~np.isfinite(df[name])).any():
            raise ValueError(f"{name} 有无效数值")


def read_tables(folder: Path, roster: pd.DataFrame) -> pd.DataFrame:
    coverage = keyed(folder / "01_公司覆盖.csv", roster.index)
    controls = keyed(folder / "05_事前变量.csv", roster.index)
    outcomes = keyed(folder / "06_市场反应.csv", roster.index)
    if not coverage["来源主题"].equals(roster["来源主题"]):
        raise ValueError("样本来源主题与交接清单不一致")
    for frame in (controls, outcomes):
        if not frame["主表可用"].equals(coverage["主表可用"]):
            raise ValueError("可用标志不一致")
    if not outcomes["行情字段"].equals(coverage["行情字段"]):
        raise ValueError("行情字段不一致")
    df = pd.concat(
        [
            coverage[["来源主题", "主表可用", "排除原因", "行情字段", "20日完整", "财务最近日期"]],
            controls[CONTROLS + ["行业参考", "ROE来源", "ROE核验链接"]],
            outcomes[list(WINDOWS)],
        ],
        axis=1,
        verify_integrity=True,
    )
    numeric(df, CONTROLS + list(WINDOWS))
    if not df["主表可用"].isin(["0", "1"]).all():
        raise ValueError("非法可用标志")
    df["主表可用"] = df["主表可用"].eq("1")
    return df


def check_frozen(features: pd.DataFrame, labels: pd.DataFrame) -> None:
    """Trace group membership to dual review. Predictions never enter the analysis."""
    for column in [STAGE, "标注状态", STRICT]:
        if not features[column].equals(labels[column]):
            raise ValueError("证据表与主表不一致：" + column)
    locked = features["标注状态"].eq("已冻结")
    if not locked.any():
        raise ValueError("尚无已冻结的双人记录，禁止开展真实分组分析")
    if features.loc[~locked, [STAGE, "分组", STRICT]].ne("").any().any():
        raise ValueError("未冻结行包含人工分组信息")
    if not features[STAGE].map(GROUP).equals(features["分组"]):
        raise ValueError("分组与业务阶段不一致")
    valid = set(GROUP) - {""}
    if not labels.loc[locked, [STAGE, "B原始编码", "D原始编码"]].isin(valid).all().all():
        raise ValueError("缺少有效双人原始编码或裁定阶段")
    if labels.loc[locked, "判定理由"].str.strip().eq("").any():
        raise ValueError("缺少裁定理由")
    disclosed = locked & features[STAGE].isin(["1", "2", "3"])
    proof = labels.loc[disclosed]
    if (
        proof[["涉及产品", "证据原句", "原文链接"]]
        .apply(lambda s: s.str.strip())
        .eq("")
        .any()
        .any()
        or not proof["证据页序"].str.fullmatch(r"[1-9][0-9]*").all()
    ):
        raise ValueError("已披露业务的公司缺少证据")
    flag = features[STRICT]
    if (
        flag[~disclosed].ne("").any()
        or flag[features[STAGE].isin(["1", "2"])].ne("0").any()
        or not flag[features[STAGE].eq("3")].isin(["0", "1"]).all()
    ):
        raise ValueError("严格交付标志与阶段不一致")


def verify_evidence(labels: pd.DataFrame, snapshot: Path) -> None:
    """Confirm that each quoted sentence can be traced to the stated report page."""
    reports = keyed(snapshot / "复算输出/02_待标注公司.csv", labels.index)
    for code, row in labels[labels[STAGE].isin(["1", "2", "3"])].iterrows():
        url, _, fragment = row["原文链接"].partition("#")
        page = row["证据页序"]
        if url != reports.loc[code, "半年报"] or (fragment and fragment != f"page={page}"):
            raise ValueError("证据链接或页序与半年报不符")
        path = snapshot / "半年报章节" / f"{code[:6]}.txt"
        chunks = re.split(r"【PDF页(\d+)】", path.read_text(encoding="utf8"))
        body = dict(zip(chunks[1::2], chunks[2::2])).get(page, "")
        if re.sub(r"\s+", "", row["证据原句"]) not in re.sub(r"\s+", "", body):
            raise ValueError("原句无法在对应的报告页核实")


def read_relevance(folder: Path, features: pd.DataFrame, labels: pd.DataFrame) -> pd.Series | None:
    """Accept a manually adjudicated company flag without changing the blind v01 schema."""
    sources = [frame[RELEVANCE] for frame in (features, labels) if RELEVANCE in frame]
    path = folder / RELEVANCE_FILE
    if path.is_file():
        sources.append(keyed(path, features.index, ["代码", RELEVANCE])[RELEVANCE])
    if not sources:
        return None
    flag = sources[0]
    if any(not flag.equals(other) for other in sources[1:]):
        raise ValueError("多份人形机器人相关性不一致")
    if not flag.isin(["0", "1", "U", ""]).all():
        raise ValueError("人形机器人相关性只能为 1、0、U 或空白")
    if (flag.isin(["0", "1"]) & features["标注状态"].ne("已冻结")).any():
        raise ValueError("未冻结公司不能提供确定的人形机器人相关性")
    return flag


def read_features(
    folder: Path, codes: pd.Index, *, frozen: bool, snapshot: Path | None = None
) -> pd.DataFrame:
    filename = "文本特征.csv" if frozen else "文本特征_联调.csv"
    optional = (RELEVANCE,) if frozen else ()
    df = keyed(folder / filename, codes, FIELDS, optional=optional)
    if not df["标注状态"].isin(["未审阅", "待复核", "已冻结"]).all():
        raise ValueError("未知标注状态")
    if frozen:
        labels = keyed(folder / "阶段标签.csv", codes, LABELS, optional=optional)
        check_frozen(df, labels)
        relevance = read_relevance(folder, df, labels)
        if relevance is not None:
            df[RELEVANCE] = relevance
        if snapshot is None:
            raise ValueError("正式分析需提供原文章节核验证据")
        verify_evidence(labels, snapshot)
    elif df[BLIND_FIELDS].ne("").any().any():
        raise ValueError("联调文件含盲标禁用列的值")
    if not df["数据集"].isin(["试标", "开发", "测试", "未划分"]).all():
        raise ValueError("未知数据集标志")
    integers = ["报告字符数", "人形机器人次数", "具身智能次数", "进展同句数", "有效段数"]
    numeric(df, [KEYWORD, SEMANTIC, *integers])
    if any((df[k].dropna() % 1 != 0).any() or (df[k].dropna() < 0).any() for k in integers):
        raise ValueError("文本计数须为非负整数")
    if df[SEMANTIC].dropna().abs().gt(1).any() or df[KEYWORD].dropna().lt(0).any():
        raise ValueError("文本强度不在允许范围内")
    counts = df[["人形机器人次数", "具身智能次数"]]
    if (
        df["报告字符数"].dropna().le(0).any()
        or counts.lt(0).any().any()
        or (df[[KEYWORD, SEMANTIC]].isna().any(axis=1) & df["备注"].str.strip().eq("")).any()
    ):
        raise ValueError("文本计数或缺失说明不符合交付要求")
    freq = 10000 * counts.sum(axis=1, min_count=2) / df["报告字符数"]
    if not np.allclose(freq, df[KEYWORD], atol=5.01e-7, rtol=0, equal_nan=True):
        raise ValueError("关键词频率复算不符")
    output = [KEYWORD, SEMANTIC, "报告字符数", STAGE, STRICT, "标注状态", "数据集"]
    if RELEVANCE in df:
        output.append(RELEVANCE)
    return df[output]


def aligned_features(folder: Path, preview: pd.DataFrame, snapshot: Path) -> pd.DataFrame:
    """Use the same frozen handoff checks for market models and text replication."""
    roster = folder / "公司清单.csv"
    if roster.is_file():
        keyed(roster, preview.index)
    features = read_features(folder, preview.index, frozen=True, snapshot=snapshot)
    if not features["数据集"].equals(preview["数据集"]):
        raise ValueError("正式版与联调版的数据集划分不同，请核对交付版本")
    verify_numeric(preview[[KEYWORD, "报告字符数"]], features, 0)
    verify_numeric(preview[[SEMANTIC]], features, 1.01e-6)
    return features
