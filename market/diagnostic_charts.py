"""One figure and a compact reading guide, based only on aggregate diagnostic rows."""

import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from market import dml
from market.charts import BLUE, NAVY, PALE, RUST, SLATE, TEAL, axes, sheet
from market.diagnostics import BASELINE, FULL, METRICS, RUNS, SUMMARY

LABELS = {
    (BASELINE, "常数"): "训练折均值 / 比例",
    (dml.RIDGE, FULL): "正则化 · 完整",
    (dml.FOREST, FULL): "随机森林 · 完整",
    (dml.RIDGE, "仅交易"): "仅用交易特征",
    (dml.RIDGE, "去交易"): "去掉交易特征",
    (dml.RIDGE, "去词频"): "去掉关键词频率",
}
COLORS = (RUST, TEAL, TEAL, BLUE, BLUE, BLUE)


def _comparison(runs: pd.DataFrame, metric: str, kind: str) -> str:
    """Pair by seed so a failed run cannot improve the apparent comparison."""
    pair = runs.loc[runs["模型"].isin([BASELINE, kind]) & runs["设定"].isin(["常数", FULL])]
    paired = pair.pivot(index="种子", columns="模型", values=metric).dropna()
    if paired.empty:
        return "没有可配对结果"
    base, model = paired[BASELINE], paired[kind]
    wins = int((model < base).sum())
    advantage = ""
    if base.median() > 0:
        gain = 1 - model.median() / base.median()
        advantage = f"中位数{'降低' if gain >= 0 else '升高'} {abs(gain):.1%}，"
    return f"{advantage}{wins}/{len(paired)} 次误差更小"


def _scores(frame: pd.DataFrame) -> str:
    values = frame.loc[list(LABELS), list(METRICS)].copy()
    values.columns = ["RMSE", "R²", "Brier", "AUC"]
    values.insert(0, "模型与特征", list(LABELS.values()))
    table = values.to_html(index=False, na_rep="—", border=0, float_format=lambda x: f"{x:.4f}")
    return f'<div class="scroll">{table}</div>'


def overview(tables: dict, seed: int) -> str:
    runs = tables[RUNS]
    first = runs.loc[runs["种子"].eq(seed)].set_index(["模型", "设定"])
    medians = tables[SUMMARY].pivot(index=["模型", "设定"], columns="指标", values="中位数")
    limited = runs["限制"].ne("").sum()
    parts = [
        '<section id="overview"><h2>与训练折均值相比</h2>',
        f"<p>广义业务阶段样本共 {first['样本量'].iloc[0]} 家。"
        "基准用训练公司的三日 CAR 均值预测收益，用其中验证交付组的占比预测组别概率。"
        "下列变化按配对种子的误差中位数计算，次数按每个种子分别比较。</p>",
    ]
    for kind in dml.LEARNERS:
        parts.append(
            f"<p><b>{kind}完整模型</b>　收益 RMSE {_comparison(runs, '收益RMSE', kind)}。"
            f"组别 Brier {_comparison(runs, 'Brier', kind)}。</p>"
        )
    if limited:
        parts.append(f"<p><b>有 {limited} 行受限。</b>各指标有效次数及原因见下方明细。</p>")
    parts.extend(
        [
            f"<h2>{runs['种子'].nunique()} 次分折的中位数</h2>",
            "<p>RMSE 衡量收益误差（百分点），Brier 衡量概率误差，两者越低越好。"
            "R² 衡量相对整体均值的拟合表现，AUC 衡量组别排序能力，两者越高越好。"
            "常数基准在折内无法排序，故不报 AUC。</p>",
            _scores(medians),
            "<p>正则化模型用岭回归预测收益，用逻辑回归预测组别概率。最后三行仅改变它的输入特征。"
            "交易特征包括公告前 20 个交易日的收益率与日波动率。词频和辅助判读同源，"
            "组别分数不能当作独立人工标注准确率。</p>",
            f"<details><summary>主种子 {seed} 的原始对照</summary>{_scores(first)}</details>",
            "<small>同一批公司重复分折仅反映划分和模型随机性。训练公司也使用本次公告后的收益，"
            "无法据此判断未来涨跌、阶段溢价或因果森林的异质性。</small></section>",
        ]
    )
    return "".join(parts)


def _panel(fig, data, left, right, title):
    ax = axes(fig, [left, 0.195, right - left - 0.076, 0.445], "x")
    ax.set_yticks([])
    ax.set_ylim(len(data) - 0.5, -0.5)
    ax.xaxis.set_major_locator(MaxNLocator(4))
    ax.ticklabel_format(axis="x", useOffset=False)
    ax.margins(x=0.09)
    fig.text(left, 0.671, title, size=12, weight="bold")
    fig.text(right, 0.671, "中位数", size=10.5, ha="right", color=SLATE)
    reference = data["中位数"].iloc[0]
    if pd.notna(reference):
        ax.axvline(reference, color=RUST, lw=1, ls=(0, (3, 3)), alpha=0.75)
    if not data["有效次数"].any():
        ax.set_xticks([])
    for row, (item, color) in enumerate(zip(data.itertuples(), COLORS, strict=True)):
        if item.有效次数:
            ax.plot([item.P25, item.P75], [row, row], color=color, lw=4, solid_capstyle="round")
            ax.scatter(
                item.中位数,
                row,
                marker="D" if row == 0 else "o",
                s=66,
                color=color,
                edgecolors="white",
                linewidths=1,
                zorder=3,
            )
        y = 0.64 - 0.445 * (row + 0.5) / len(data)
        value = f"{item.中位数:.3f}" if item.有效次数 else "—"
        fig.text(right, y, value, size=12, ha="right", va="center", color=color, weight="bold")


def diagnostic_charts(tables: dict):
    runs = tables[RUNS]
    sample = runs.iloc[0]
    folds = int(runs["折数"].max())
    total = runs["种子"].nunique()
    plan = f"分层 {folds} 折交叉验证，重复 {total} 次" if folds else "分折受限"
    fig = sheet(
        "diagnostics",
        "三日累计超额收益与业务组别的预测误差",
        f"{sample.样本量} 家公司   ·   研发 {sample.研发组数} 家，验证交付 {sample.验证交付组数} 家"
        f"   ·   {plan}   ·   两项误差均越低越好",
        "点为中位数，线段覆盖中间 50% 的分折结果。虚线为训练折基准。重复分折使用同一批公司，不能视为独立事件。",
    )
    fig.text(0.065, 0.671, "模型与特征", size=12, weight="bold")
    for i, (label, color) in enumerate(zip(LABELS.values(), COLORS, strict=True)):
        y = 0.64 - 0.445 * (i + 0.5) / len(LABELS)
        fig.text(0.065, y, label, size=12, color=color if i < 3 else NAVY, va="center")
    fig.add_artist(Line2D([0.065, 0.935], [0.4175, 0.4175], color=PALE, lw=1))
    summary = tables[SUMMARY]
    for metric, left, right, title in [
        ("收益RMSE", 0.265, 0.56, "收益 RMSE（百分点）"),
        ("Brier", 0.625, 0.935, "组别概率误差（Brier）"),
    ]:
        data = summary.loc[summary["指标"].eq(metric)].set_index(["模型", "设定"])
        _panel(fig, data.loc[list(LABELS)], left, right, title)
    note = "后三项均用正则化模型。交易特征包括事前 20 日收益率和日波动率。"
    if runs["限制"].ne("").any():
        note += " 有受限项，详见汇总表。"
    fig.text(0.065, 0.125, note, size=10, color=SLATE)
    yield "辅助预测对照", fig
