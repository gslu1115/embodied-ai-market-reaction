"""Generate the short, aggregate-only reading guide from the tables in the same run."""

from html import escape

import pandas as pd

from market.charts import signed
from market.forest_trial import FULL
from market.samples import PRIMARY, PROJECT, PROJECT_DELIVERY, SEMANTIC

RIDGE = "DML · 正则化"


def estimate_line(row: pd.Series) -> str:
    p = f"{row['p值']:.3f}" if row["p值"] >= 0.001 else "&lt; 0.001"
    return (
        f"<strong>{signed(row['估计值'])}</strong> 个百分点，"
        f"95% 区间 [{signed(row['下限'])}, {signed(row['上限'])}]，p 值 {p}"
    )


def key_result(main: pd.DataFrame, study: str, method: str, title: str) -> str:
    match = main.loc[main["研究"].eq(study) & main["模型"].eq(method)]
    if match.empty:
        return ""
    row = match.iloc[0]
    return (
        f"<p><b>{title} · {int(row['样本量'])} 家</b><br>"
        f"{escape(method)}　{estimate_line(row)}。</p>"
    )


def forest_note(tables: dict) -> str:
    if "样本外比较" not in tables:
        return "<p>本次未运行因果森林。</p>"
    table = tables["样本外比较"]
    valid = table[table["分析"].eq(FULL) & table["有效次数"].gt(0)]
    if valid.empty:
        return "<p>广义森林没有可用的分折结果。各次限制见明细表。</p>"
    row = valid.iloc[0]
    relaxed = "本次放宽常规的 200 家门槛，保留每组 40 家和重叠要求。" if row["公司数"] < 200 else ""
    return (
        f"<p><b>因果森林仅作探索</b><br>{relaxed}广义样本外层两折共尝试 {int(row['尝试次数'])} 次，"
        f"在 {int(row['有效次数'])} 次有效划分中，森林有 {int(row['优于基准次数'])} 次优于统一斜率。"
        f"按平均损失计算的相对改善为 {row['平均损失改善_pct']:+.2f}%。"
        "正数表示损失降低。各次划分复用同一批公司，胜出次数无法充当显著性检验。</p>"
    )


def overview(tables: dict) -> str:
    """Omit unsupported estimates. Do not fill gaps from alternative seeds or variances."""
    models = tables["模型对照"]
    main = models if models.empty else models.loc[models["口径"].eq("主窗口")]
    if main.empty:
        return '<section id="overview"><h2>未得到主窗口估计</h2>请查阅下方估计限制。</section>'
    parts = [
        '<section id="overview"><h2>先看三日主窗口</h2>',
        "<small>2026 年 11 月 17–19 日。阶段差按验证交付组减研发组计算，负值表示前一组相对沪深 300 的收益更低。</small>",
        key_result(main, PRIMARY, "均值差", "广义业务原始差距"),
        key_result(main, PRIMARY, "OLS · 完整", "加入事前控制"),
        key_result(main, PRIMARY, RIDGE, "广义业务交叉拟合"),
        key_result(main, PROJECT, RIDGE, "按人形项目本身的进度分组"),
    ]
    primary = main.loc[
        main["研究"].eq(PRIMARY) & main["模型"].isin(["OLS · 完整", RIDGE, "DML · 随机森林"])
    ]
    if len(primary) == 3 and (primary["下限"].le(0) & primary["上限"].ge(0)).all():
        parts.append(
            "<p><b>广义主比较的三种调整结果都包含零。</b>现有样本未能确认两组之间存在稳定的收益差。"
            "区间内仍有正负两种可能，不能据此判断两组反应相同。</p>"
        )
    parts.extend(
        [
            "<details><summary>语义强度与样本范围</summary>",
            key_result(main, SEMANTIC, RIDGE, "全样本 BGE 强度提高一个标准差"),
        ]
    )
    extra = tables["追加对照"]
    if not extra.empty:
        subset = extra.loc[extra["口径"].eq("同样本联合调整")]
        parts.append(key_result(subset, SEMANTIC, RIDGE, "阶段样本中追加控制业务阶段和词频"))
    parts.append(
        "<p>两项均按全样本的语义强度标准差计量。联合调整与行业内比较是追加检查，"
        "不能仅凭不同样本的显著性变化断定系数有差异。</p></details>"
    )
    limits = tables["估计限制"]
    parts.append("<details><summary>小样本与因果森林限制</summary>")
    if {"研究", "口径", "原因"}.issubset(limits.columns):
        missing = limits.loc[limits["研究"].eq(PROJECT_DELIVERY) & limits["口径"].eq("主窗口")]
        if not missing.empty:
            reasons = "、".join(escape(r) for r in missing["原因"].unique())
            parts.append(f"<p>人形严格交付的主窗口估计受限。{reasons}。未用其他模型替填缺项。</p>")
    parts.extend(
        [
            forest_note(tables),
            "<p>阶段、叙事强度与项目范围回答不同问题。样本来自主题基金持仓，企业披露选择、共同冲击及遗漏变量均可能影响比较。</p>",
            "</details></section>",
        ]
    )
    return "".join(parts)
