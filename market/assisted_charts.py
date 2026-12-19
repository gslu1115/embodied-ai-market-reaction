"""Publication figures for assisted analyses, using only checked aggregate tables."""

from collections.abc import Iterator

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import MaxNLocator

from market.assisted_study import MAIN_COMPARISONS
from market.charts import (
    BLUE,
    MINT,
    NAVY,
    RUST,
    SLATE,
    TEAL,
    axes,
    interval_chart,
    model_charts,
    scope_charts,
    sheet,
    signed,
    support_chart,
)
from market.contract import BROAD, HUMANOID
from market.forest_charts import forest_charts
from market.samples import (
    DELIVERY,
    DIRECT,
    GROUPS,
    NO_INVESTMENT,
    PRIMARY,
    PROJECT,
    PROJECT_DELIVERY,
    SEMANTIC,
)

MODE = "assisted"
RIDGE = "DML · 正则化"
OLS = "OLS · 完整"
LABELS = {
    PRIMARY: "广义主比较",
    DELIVERY: "广义严格交付",
    PROJECT: "人形项目阶段",
    PROJECT_DELIVERY: "人形严格交付",
    DIRECT: "人形企业按广义分组",
    NO_INVESTMENT: "剔除战略投资",
}


def block(fig, x, y, width, height, color):
    patch = FancyBboxPatch(
        (x, y),
        width,
        height,
        facecolor=color,
        edgecolor="none",
        transform=fig.transFigure,
        boxstyle="round,pad=0.001,rounding_size=0.009",
    )
    fig.add_artist(patch)


def study_flow(tables: dict, counts: dict) -> Figure:
    sizes = tables["分组样本"].set_index("研究")
    distribution = tables["阶段分布"]
    available = distribution.loc[distribution["范围"].eq("主表")].set_index("口径")
    excluded = counts["候选"] - counts["主表可用"]
    fig = sheet(
        MODE,
        "从候选公司到四组阶段比较",
        "主表要求复权和事前财务数据合格、窗口完整。阶段 0 与 U 从各自的阶段比较中排除。",
        "严格交付只取有明确订单、交付或销售证据的阶段 3，与相应研发组比较。各行样本有重叠，不能相加。",
    )
    flow = [
        ("候选公司", counts["候选"], "半年报与市场表按代码匹配"),
        ("主表可用", counts["主表可用"], f"排除 {excluded} 家，重复原因只计一次"),
    ]
    for scope, title, study in [(BROAD, "广义项目", PRIMARY), (HUMANOID, "人形项目", PROJECT)]:
        row = available.loc[scope]
        flow.append(
            (
                title,
                sizes.at[study, "主窗口"],
                f"阶段 0 有 {row['阶段0']} 家，待定 {row['阶段U']} 家",
            )
        )
    for i, (title, number, caption) in enumerate(flow):
        x = 0.065 + i * 0.222
        block(fig, x, 0.526, 0.204, 0.177, MINT if i >= 2 else "#EFF3F8")
        fig.text(
            x + 0.014, 0.612, f"{number}", size=29, color=TEAL if i >= 2 else BLUE, weight="bold"
        )
        fig.text(x + 0.188, 0.628, title, size=11, ha="right", weight="bold")
        fig.text(x + 0.014, 0.554, caption, size=9.1, color=SLATE)
    columns = [
        (0.065, "研究口径"),
        (0.405, "研发组"),
        (0.57, "处理组"),
        (0.746, "三日合计"),
        (0.935, "20 日共同样本"),
    ]
    for x, title in columns:
        fig.text(x, 0.449, title, size=11, color=SLATE, ha="left" if x < 0.1 else "right")
    for i, name in enumerate(MAIN_COMPARISONS):
        y = 0.380 - 0.067 * i
        row = sizes.loc[name]
        if i % 2 == 0:
            block(fig, 0.052, y - 0.018, 0.896, 0.061, "#F4F7F9")
        fig.text(0.065, y, LABELS[name], size=12, weight="bold")
        for (x, _), key in zip(columns[1:], ["研发组", "处理组", "主窗口", "共同样本"]):
            fig.text(
                x,
                y,
                str(row[key]),
                ha="right",
                size=13,
                weight="bold",
                color=TEAL if key == "主窗口" else NAVY,
            )
    return fig


def two_paths(general: pd.DataFrame, projects: pd.DataFrame) -> Figure:
    """Give both panels the same y scale and show unadjusted three-day differences."""
    fig = sheet(
        MODE,
        "公告后 20 个交易日，两组的平均超额收益如何变化？",
        "以 11 月 16 日收盘为基准，按公司等权计算。阴影标出前三个交易日。两幅图使用相同纵轴，单位为百分点。",
        "固定为各口径 20 日完整样本。图中三日差值为该批公司验证交付组减研发组的均值差，可能与主窗口全样本不同。",
    )
    low, high = 0.0, 0.0
    panels = []
    for i, (name, path) in enumerate((("广义具身智能", general), ("人形机器人", projects))):
        left = 0.104 + i * 0.457
        ax = axes(fig, (left, 0.223, 0.372, 0.345))
        panels.append(ax)
        ax.axvspan(0, 3, color=MINT, zorder=0)
        ax.axhline(0, lw=1, color="#89A1B0")
        for group, color, line in zip(GROUPS, (RUST, TEAL), ("--", "-")):
            values = np.r_[0.0, path[group]]
            low, high = min(low, values.min()), max(high, values.max())
            ax.plot(
                np.arange(len(values)),
                values,
                color=color,
                ls=line,
                lw=2.2,
                label=f"{group} {int(path[group + '样本量'].iloc[0])} 家",
            )
            ax.scatter([3, 20], values[[3, 20]], s=46, color=color, edgecolor="white", zorder=5)
        ax.set_xlim(0, 20.3)
        ax.set_xticks([0, 3, 5, 10, 15, 20], ["基准", "3", "5", "10", "15", "20"])
        ax.set_xlabel("公告后交易日", color=SLATE, fontsize=10, labelpad=7)
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.legend(
            loc="lower left",
            bbox_to_anchor=(-0.05, 1.015),
            fontsize=10,
            frameon=False,
            ncol=2,
            columnspacing=1.1,
            handlelength=1.8,
        )
        fig.text(left - 0.026, 0.671, name, weight="bold", size=14)
        fig.text(
            left + 0.375,
            0.671,
            "三日差 " + signed(path["组间差"].iloc[2]),
            ha="right",
            size=12,
            color=SLATE,
        )
    margin = max(0.4, 0.12 * (high - low))
    for ax in panels:
        ax.set_ylim(low - margin, high + margin)
    return fig


def comparison_grid(tables: dict) -> Figure:
    sizes = tables["分组样本"].set_index("研究")
    models = tables["模型对照"]
    main = models.loc[models["口径"].eq("主窗口")].set_index(["研究", "模型"])
    fig = sheet(
        MODE,
        "更换分组口径后，三日收益差如何变化？",
        "左侧依次列出研发组和处理组人数。右侧为处理组减研发组的估计差值，单位为百分点。",
        "横线表示该口径不满足估计条件。交易与完整 OLS 使用 HC3 区间。人形企业按广义分组时只筛公司，保留其广义阶段。",
    )
    specs = ["均值差", "OLS · 交易", OLS, RIDGE, "DML · 随机森林"]
    x_values = np.linspace(0.435, 0.933, len(specs))
    for x, label in [(0.065, "研究口径"), (0.326, "研发 / 处理")]:
        fig.text(x, 0.676, label, size=10, color=SLATE, ha="left" if x < 0.1 else "right")
    for x, name in zip(x_values, specs):
        label = name.replace(" · ", " ")
        fig.text(x, 0.676, label, size=10, ha="right", color=SLATE)
    for i, study in enumerate(LABELS):
        y = 0.596 - i * 0.083
        row = sizes.loc[study]
        if i % 2 == 0:
            block(fig, 0.052, y - 0.025, 0.896, 0.073, MINT if i == 0 else "#F2F6F9")
        fig.text(0.065, y, LABELS[study], fontsize=11.4, weight="bold")
        fig.text(0.326, y, f"{row['研发组']} / {row['处理组']}", ha="right", fontsize=11)
        for x, name in zip(x_values, specs):
            cell = (study, name)
            number = signed(main.at[cell, "估计值"]) if cell in main.index else "—"
            fig.text(
                x,
                y,
                number,
                fontsize=11.5,
                ha="right",
                color=TEAL if name == RIDGE else NAVY,
                weight="bold" if name == RIDGE else "normal",
            )
    return fig


def regrouping(table: pd.DataFrame) -> Figure:
    """Show company versus project progress without reporting individual companies."""
    grid = table.pivot(index=BROAD, columns=HUMANOID, values="公司数").to_numpy()
    changes = int(grid[1:, 0].sum())
    fig = sheet(
        MODE,
        "同一家公司，人形项目可能处于更早阶段",
        f"只看直接涉及人形机器人的 {grid.sum()} 家。行是广义阶段，列是人形项目阶段，格内数字为公司数。",
        "人形项目按自身进度分组。广义阶段为 3、人形阶段为 2 的公司在两种口径下都属于验证交付组。",
    )
    labels = ["1  研发", "2  验证", "3  生产交付"]
    fig.text(0.066, 0.656, "广义 / 人形", size=11, color=SLATE)
    for j, label in enumerate(labels):
        fig.text(0.252 + j * 0.132, 0.656, label, size=11, color=SLATE, ha="center")
    for i, row in enumerate(grid):
        y = 0.554 - 0.145 * i
        fig.text(0.066, y, labels[i], va="center", size=12)
        for j, count in enumerate(row):
            x = 0.252 + j * 0.132
            moved = j == 0 and i > 0
            block(
                fig,
                x - 0.060,
                y - 0.063,
                0.12,
                0.126,
                "#FBEAE1" if moved else MINT if i == j else "#F2F5F8",
            )
            fig.text(
                x,
                y,
                str(count),
                size=21,
                weight="bold",
                va="center",
                ha="center",
                color=RUST if moved else TEAL if i == j else SLATE,
            )
    fig.text(0.637, 0.54, f"{changes} 家", size=30, weight="bold", color=RUST)
    fig.text(0.637, 0.461, "从验证交付组改分至研发组", size=14, weight="bold")
    for i, (title, n) in enumerate(
        [
            ("按广义阶段分", grid[0].sum()),
            ("按人形项目分", grid[:, 0].sum()),
        ]
    ):
        fig.text(0.637, 0.365 - i * 0.091, title, size=11, color=SLATE)
        fig.text(
            0.935,
            0.365 - i * 0.091,
            f"研发 {n}   /   验证交付 {grid.sum() - n}",
            size=11,
            weight="bold",
            ha="right",
        )
    return fig


def follow_up_chart(tables: dict):
    models, extra = tables["模型对照"], tables["追加对照"]
    if models.empty or extra.empty:
        return
    specs = [
        (models, "主窗口", OLS, "全样本  /  完整 OLS"),
        (extra, "行业固定效应", "OLS · 行业内", "全样本  /  行业内 OLS"),
        (models, "主窗口", RIDGE, "全样本  /  正则化 DML"),
        (extra, "缩小语义样本", RIDGE, "阶段样本  /  正则化 DML"),
        (extra, "同样本联合调整", RIDGE, "阶段样本  /  联合调整"),
    ]
    selected, labels, colors = [], [], []
    for source, scope, model, label in specs:
        part = source.loc[
            source["研究"].eq(SEMANTIC) & source["口径"].eq(scope) & source["模型"].eq(model)
        ]
        if not part.empty:
            selected.append(part)
            labels.append(f"{label}   {int(part['样本量'].iloc[0])} 家")
            colors.append(TEAL if scope in {"主窗口", "行业固定效应"} else BLUE)
    if selected:
        yield (
            "语义与样本范围",
            interval_chart(
                pd.concat(selected),
                MODE,
                "把语义强度与业务阶段放在同一批公司中比较",
                "追加分析。所有系数均按全样本 BGE 强度增加一个标准差计算，线段表示逐项 95% 置信区间。",
                labels,
                colors,
                "行业内 OLS 加入行业固定效应并按行业聚类。联合调整为正则化 DML，额外控制业务阶段与词频。区间变宽也可能来自样本缩小。",
            ),
        )


def assisted_charts(tables: dict, counts: dict) -> Iterator[tuple[str, Figure]]:
    """Number by visible order and skip figures without estimated data."""

    def plots():
        yield "样本筛选", study_flow(tables, counts)
        if all(len(tables[key]) == 20 for key in ("事件路径", "人形事件路径")):
            yield "事件路径", two_paths(tables["事件路径"], tables["人形事件路径"])
        models = tables["模型对照"]
        if not models.empty:
            yield from model_charts(models, MODE)
            yield "口径对照", comparison_grid(tables)
            yield from follow_up_chart(tables)
        if tables["阶段对应"]["公司数"].sum() > 0:
            yield "人形项目重分组", regrouping(tables["阶段对应"])
        yield from scope_charts(tables, MODE, include_direct=False)
        if not tables["倾向分布"].empty:
            yield "倾向分布", support_chart(tables["倾向分布"], MODE)
        if "样本外比较" in tables:
            yield from forest_charts(tables, mode="assisted_forest")

    for n, (name, picture) in enumerate(plots(), start=1):
        yield f"{n:02d} {name}", picture
