"""Plot split sensitivity separately from within-split uncertainty."""

import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator, PercentFormatter

from market.charts import BLUE, NAVY, RUST, SLATE, TEAL, axes, interval_chart, sheet
from market.forest_trial import DEPTH_CHECK, FULL, RESTRICTED


def performance(overview: pd.DataFrame, scores: pd.DataFrame, mode: str = "forest"):
    fig = sheet(
        mode,
        "按公司特征细分，能提高样本外预测表现吗？",
        "每个圆点代表一次分折。零线右侧表示森林的预测损失更低，菱形标出各次改善的中位数。",
        "基准在每个训练折估计统一斜率。平均损失改善按两种模型的平均损失之比计算。重复分折共用样本，胜出次数不能当作显著性。",
    )
    fig.text(0.065, 0.695, "分析范围", color=SLATE, size=10)
    for x, heading in [(0.704, "胜出次数"), (0.814, "改善中位数"), (0.935, "平均损失改善")]:
        fig.text(x, 0.695, heading, color=SLATE, size=10, ha="right")
    ax = axes(fig, [0.248, 0.225, 0.36, 0.44], "x")
    ax.axvline(0, lw=1.1, color=SLATE, ls="--", zorder=1)
    ax.set_yticks([])
    ax.set_ylim(len(overview) - 0.5, -0.5)
    ax.xaxis.set_major_locator(MaxNLocator(6))
    ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=1))
    ax.set_xlabel("留出样本的残差损失相对改善", color=SLATE, labelpad=7, size=10)
    for i, (_, row) in enumerate(overview.iterrows()):
        y = 0.665 - 0.44 * (i + 0.5) / len(overview)
        fig.text(0.065, y + 0.012, row["分析"], size=13, weight="bold", color=NAVY, va="center")
        fig.text(0.065, y - 0.027, f"{row['公司数']} 家公司", size=10.5, color=SLATE, va="center")
        values = scores.loc[scores["分析"].eq(row["分析"]), "相对改善_pct"].dropna().to_numpy()
        # Deterministic vertical offsets only separate overlapping points.
        jitter = (np.arange(len(values)) * 0.61803399 % 1 - 0.5) * 0.48
        ax.scatter(
            values,
            i + jitter,
            s=25,
            color=np.where(values > 0, TEAL, RUST),
            edgecolors="white",
            linewidths=0.35,
            alpha=0.8,
        )
        ax.scatter(
            row["改善中位数_pct"],
            i,
            s=83,
            color=NAVY,
            marker="D",
            zorder=3,
            edgecolors="white",
            linewidths=1.2,
        )
        wins = f"{int(row['优于基准次数'])} / {int(row['有效次数'])}"
        fig.text(0.704, y, wins, size=12, ha="right", va="center", color=NAVY)
        for x, metric in [(0.814, "改善中位数_pct"), (0.935, "平均损失改善_pct")]:
            value = row[metric]
            fig.text(
                x,
                y,
                f"{value:+.2f}%",
                size=12,
                weight="bold",
                ha="right",
                va="center",
                color=TEAL if value > 0 else RUST,
            )
    return fig


def depth_comparison(overview: pd.DataFrame, depths: pd.DataFrame, mode: str = "forest"):
    """One outcome and one population, with different external training fractions."""
    rows = overview.merge(depths, on=["分析", "外层折数"], validate="one_to_one").set_index("分析")
    fig = sheet(
        mode,
        "每折增加训练公司后，树能分得更深吗？",
        "固定同一批广义样本和树参数。深度至少为 2 表示沿一条路径可连续切分两次或更多次。",
        "五折为看到两折结果后追加的诊断。两种方案分别用自己的训练折拟合统一斜率，树的深度不代表预测准确度。",
    )
    for x, title in [(0.065, "外层验证方案"), (0.285, "深度至少为 2 的树占比")]:
        fig.text(x, 0.664, title, size=11, color=SLATE)
    fig.text(0.935, 0.664, "平均损失改善", size=11, color=SLATE, ha="right")
    ax = axes(fig, [0.285, 0.222, 0.395, 0.404], "x")
    ax.set_xlim(0, 100)
    ax.set_ylim(1.5, -0.5)
    ax.set_yticks([])
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    for i, (label, name) in enumerate([("两折主试算", FULL), ("五折追加检查", DEPTH_CHECK)]):
        row = rows.loc[name]
        y = 0.626 - (i + 0.5) * 0.202
        n, k = int(row["公司数"]), int(row["外层折数"])
        lo, hi = n - (n + k - 1) // k, n - n // k
        size = str(lo) if lo == hi else f"{lo}–{hi}"
        fig.text(0.065, y + 0.018, label, color=NAVY, size=14, weight="bold", va="center")
        fig.text(0.065, y - 0.028, f"每折训练 {size} 家", color=SLATE, size=11, va="center")
        share = row["深度至少二占比_pct"]
        ax.barh(i, 100, height=0.27, color="#E8EEF2")
        ax.barh(i, share, height=0.27, color=BLUE if i == 0 else TEAL)
        fig.text(
            0.784,
            y + 0.011,
            f"{share:.1f}%",
            size=15,
            weight="bold",
            ha="right",
            va="center",
            color=NAVY,
        )
        fig.text(
            0.784,
            y - 0.035,
            f"共 {int(row['树数']):,} 棵",
            size=10,
            ha="right",
            va="center",
            color=SLATE,
        )
        gain = row["平均损失改善_pct"]
        fig.text(
            0.935,
            y,
            f"{gain:+.2f}%",
            size=15,
            weight="bold",
            ha="right",
            va="center",
            color=TEAL if gain > 0 else RUST,
        )
    return fig


def forest_charts(tables: dict, mode: str = "forest"):
    overview = tables["样本外比较"]
    valid = overview.loc[overview["有效次数"].gt(0)]
    if not valid.empty:
        yield "样本外表现", performance(valid, tables["各次分折"], mode)
        if {FULL, DEPTH_CHECK} <= set(valid["分析"]):
            yield "树深度对照", depth_comparison(valid, tables["树深度"], mode)
    first = tables["首轮高低层差值"]
    if not first.empty:
        main = first.loc[first["分析"].eq(FULL)]
        if not main.empty:
            yield (
                "首轮差异",
                interval_chart(
                    main,
                    mode,
                    "高低两层企业的三日阶段差相差多少？",
                    f"广义主样本，首轮种子 {int(main['种子'].iloc[0])}。每层均以验证交付组减研发组，再用高层减低层。",
                    [
                        f"{r.维度}   ·   高 {r.高层公司数} / 低 {r.低层公司数} 家"
                        for r in main.itertuples()
                    ],
                    [BLUE, TEAL, NAVY][: len(main)],
                    "分界点取自训练折，阶段差来自留出公司。近似区间按给定分层计算，未计入分层学习、行业相关性与多重比较。",
                    heading="高层减低层    [近似 95% 区间]",
                ),
            )
    gaps = tables["分层稳定性"]
    if gaps.empty:
        return
    data = gaps.loc[gaps["分析"].isin([FULL, RESTRICTED])].rename(
        columns={"差值中位数": "估计值", "差值P10": "下限", "差值P90": "上限"}
    )
    if not data.empty:
        yield (
            "分层稳定性",
            interval_chart(
                data,
                mode,
                "改变训练样本后，分层差异是否稳定？",
                "每次分折重新训练森林并划分高低层。点为高层与低层的阶段差之差的中位数，线段覆盖中间 80% 的分折。",
                [
                    f"{'主样本' if r.分析 == FULL else '剔除投资'}  /  {r.维度}"
                    for r in data.itertuples()
                ],
                [BLUE if study == FULL else TEAL for study in data["分析"]],
                "各次分折使用同一批公司。线段只反映分折波动，不表示统计置信区间。剔除投资指去掉仅以战略投资布局的公司。",
                heading="中位数    [第 10、第 90 百分位]",
            ),
        )
