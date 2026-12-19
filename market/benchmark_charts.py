"""Read only aggregate tables when rendering the benchmark supplement."""

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import MaxNLocator

from market.benchmarks import (
    BROAD_MEAN,
    CAR,
    HOLD,
    INDEX,
    NO_BUSINESS,
    UNIVERSE,
    VS_INDEX,
    VS_SAMPLE,
)
from market.charts import BLUE, MINT, NAVY, RUST, SLATE, TEAL, axes, sheet
from market.samples import GROUPS, PRIMARY, SEMANTIC


def signed(value: float) -> str:
    return "0.00" if abs(value) < 0.005 else f"{value:+.2f}"


def overview(tables):
    frame = tables["三日基准对照"].set_index("范围")
    control, progress = (frame.loc[name] for name in GROUPS)
    universe = frame.loc[UNIVERSE]
    n = int(universe["公司数"])
    gap = progress[HOLD] - control[HOLD]
    car_gap = progress[CAR] - control[CAR]
    parts = [
        '<section id="overview"><h2>先区分涨跌幅和超额收益</h2>',
        f"<p>11 月 16 日收盘至 19 日收盘，沪深 300 的涨跌幅为 <b>{signed(frame.at[INDEX, HOLD])}%</b>，"
        f"{n} 家市场数据可用公司的等权平均涨跌幅为 <b>{signed(universe[HOLD])}%</b>。每家公司先计算三日持有收益，再等权平均。</p>",
        f"<p>研发组为 <b>{signed(control[HOLD])}%</b>，验证交付组为 <b>{signed(progress[HOLD])}%</b>。"
        f"相对 {n} 家均值分别为 <b>{signed(control[VS_SAMPLE])}</b> 和 <b>{signed(progress[VS_SAMPLE])}</b> 个百分点。</p>",
        f"<p>验证交付组减研发组的持有收益差为 <b>{signed(gap)}</b> 个百分点。"
        f"原研究逐日累加超额收益，得到的 CAR 差为 <b>{signed(car_gap)}</b> 个百分点。"
        "用同一基准扣减两组，差值保持不变。两种差值的区别来自每日收益的复利计算。</p>",
    ]
    models = tables["模型复核"]
    if not models.empty:
        for study, label in (
            (PRIMARY, "验证交付组相对研发组"),
            (SEMANTIC, "BGE 语义强度每增加一个样本标准差"),
        ):
            part = models.loc[
                (models["研究"] == study)
                & (models["窗口"] == VS_SAMPLE)
                & (models["模型"] == "DML · 正则化")
            ]
            if not part.empty:
                r = part.iloc[0]
                parts.append(
                    f"<p><b>按三日持有收益重估 · {int(r['样本量'])} 家</b><br>{label}，正则化 DML 估计为 "
                    f"{signed(r['估计值'])} 个百分点，95% 区间 [{signed(r['下限'])}, {signed(r['上限'])}]，p = {r['p值']:.4f}。</p>"
                )
    parts.append(
        "<small>同行参照按公司剔除自身，门槛变化会改变样本。同行差仅作描述。模型复核中的行业内 OLS 使用行业固定效应和行业聚类标准误。共同基准不能消除企业对市场的敏感度差异。</small></section>"
    )
    return "".join(parts)


def market_chart(summary: pd.DataFrame):
    frame = summary.set_index("范围")
    n = int(frame.at[UNIVERSE, "公司数"])
    fig = sheet(
        "benchmark",
        "公告后三日，两组收益与大盘、样本均值相差多少？",
        "2026 年 11 月 16 日收盘至 19 日收盘。各公司先计算持有涨跌幅，再在组内等权平均。右侧为相对差值。",
        f"样本均值来自 {n} 家市场数据可用公司，不能代表全部 A 股。阶段样本及两组包含在其中。此图按收盘价首尾计算，原研究 CAR 逐日累加。",
    )
    colors = {
        INDEX: BLUE,
        UNIVERSE: NAVY,
        NO_BUSINESS: SLATE,
        BROAD_MEAN: BLUE,
        GROUPS[0]: RUST,
        GROUPS[1]: TEAL,
    }
    labels = {UNIVERSE: "样本均值", NO_BUSINESS: "无明确业务", BROAD_MEAN: "广义主样本"}
    for x, title, ha in (
        (0.064, "对照范围", "left"),
        (0.245, "家数", "right"),
        (0.445, "持有涨跌幅", "center"),
        (0.663, "三日收益", "right"),
        (0.797, "相对沪深 300", "right"),
        (0.935, "相对样本均值", "right"),
    ):
        fig.text(x, 0.671, title, ha=ha, size=11, color=SLATE)
    for x in (0.797, 0.935):
        fig.text(x, 0.634, "百分点", ha="right", size=9.3, color=SLATE)
    values = frame[HOLD]
    lo = min(values.min(), 0)
    hi = max(values.max(), 0)
    span = max(hi - lo, 0.1)

    def xc(v):
        return 0.297 + 0.24 * (v - lo) / span

    def rule(x, y, r, t, color, width, style="-"):
        fig.add_artist(
            Line2D(
                [x, r],
                [y, t],
                color=color,
                lw=width,
                linestyle=style,
                solid_capstyle="round",
                zorder=1,
            )
        )

    yy = np.linspace(0.594, 0.180, len(frame))
    for y, (name, row) in zip(yy, frame.iterrows(), strict=True):
        color = colors[name]
        if name in GROUPS:
            box = FancyBboxPatch(
                (0.05, y - 0.028),
                0.9,
                0.067,
                boxstyle="round,pad=0.001,rounding_size=0.009",
                fc=MINT if name == GROUPS[1] else "#FDF1EA",
                ec="none",
                zorder=0,
            )
            fig.add_artist(box)
        fig.text(0.064, y, labels.get(name, name), weight="bold", color=color, size=12.5)
        fig.text(
            0.245,
            y,
            "—" if pd.isna(row["公司数"]) else f"{int(row['公司数']):,}",
            ha="right",
            size=12,
        )
        width = abs(row[HOLD])
        if width > 0:
            rule(xc(0), y + 0.007, xc(row[HOLD]), y + 0.007, color, 6.8)
        fig.text(0.663, y, signed(row[HOLD]) + "%", ha="right", size=13, color=color, weight="bold")
        for x, column, key in ((0.797, VS_INDEX, INDEX), (0.935, VS_SAMPLE, UNIVERSE)):
            fig.text(
                x,
                y,
                "—" if name == key else signed(row[column]),
                ha="right",
                size=12.5,
                weight="bold" if name in GROUPS else "normal",
            )
    rule(xc(0), 0.148, xc(0), 0.635, SLATE, 0.85)
    rule(xc(frame.at[UNIVERSE, HOLD]), 0.148, xc(frame.at[UNIVERSE, HOLD]), 0.635, SLATE, 0.9, "--")
    fig.text(xc(0), 0.642, "0", ha="center", color=SLATE, size=9)
    fig.text(xc(frame.at[UNIVERSE, HOLD]), 0.119, "样本均值", ha="center", color=SLATE, size=9)
    return fig


def market_path(table: pd.DataFrame):
    fig = sheet(
        "benchmark",
        "从同一收盘基准看，三天内差距怎样形成？",
        "以 2026 年 11 月 16 日收盘为零点。纵轴为到当日收盘的累计持有收益率，单位为 %。",
        "三日内公司名单固定。各组曲线为个股累计持有收益率的等权均值。每个点均从同一个基准收盘日开始计算。",
    )
    ax = axes(fig, [0.102, 0.205, 0.807, 0.428])
    dates = ["11 / 16"] + [v[5:].replace("-", " / ") for v in table["日期"]]
    x = np.arange(len(dates))
    for name, color, style, marker in zip(
        (INDEX, UNIVERSE, *GROUPS),
        (BLUE, NAVY, RUST, TEAL),
        ("--", ":", "-", "-"),
        ("D", "s", "o", "o"),
        strict=True,
    ):
        y = [0, *table[name]]
        label = "样本均值" if name == UNIVERSE else name
        ax.plot(
            x,
            y,
            color=color,
            lw=2.6,
            marker=marker,
            ms=6,
            ls=style,
            label=label + "   " + signed(y[-1]) + "%",
        )
    ax.set_xticks(x, dates)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.margins(y=0.1, x=0.025)
    ax.legend(
        ncols=4,
        fontsize=10.9,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.035),
        frameon=False,
        handlelength=2.0,
    )
    return fig


def peer_chart(peers: pd.DataFrame):
    fig = sheet(
        "benchmark",
        "与同行相比，两组的收益差有多大？",
        "每家公司与同一行业的其他样本公司等权均值比较，再在组内求平均。一行内所有结果使用完全相同的公司。",
        "相对同行为公司收益减同行均值。组间差按验证交付组减研发组计算。门槛仅用于展示样本变化，本表未调整其他公司特征。",
    )
    for x, text, ha in (
        (0.066, "至少有几家同行", "left"),
        (0.309, "研发 / 验证交付家数", "center"),
        (0.478, "研发相对同行", "center"),
        (0.631, "验证交付相对同行", "center"),
        (0.78, "原始组间差", "center"),
        (0.903, "同行调整后", "center"),
    ):
        fig.text(x, 0.637, text, size=10.8, ha=ha, color=SLATE)
    fig.text(0.935, 0.699, "收益差的单位为百分点", ha="right", size=10, color=SLATE)
    for j, (_, row) in enumerate(peers.iterrows()):
        y = 0.543 - 0.093 * j
        if j % 2 == 0:
            fig.add_artist(
                FancyBboxPatch(
                    (0.05, y - 0.028),
                    0.91,
                    0.071,
                    boxstyle="round,pad=0.003,rounding_size=0.009",
                    fc="#F0F5F8",
                    ec="none",
                    zorder=0,
                )
            )
        fig.text(0.067, y, f"{int(row['最少同行数'])} 家", weight="bold", size=13)
        fig.text(
            0.309,
            y,
            f"{int(row[GROUPS[0] + '家数'])} / {int(row[GROUPS[1] + '家数'])}",
            size=12,
            ha="center",
        )
        for pos, key, color in [
            (0.478, GROUPS[0] + "相对同行_百分点", RUST),
            (0.631, GROUPS[1] + "相对同行_百分点", TEAL),
            (0.78, "原始差_百分点", SLATE),
            (0.903, "相对同行差_百分点", NAVY),
        ]:
            value = row.get(key, np.nan)
            fig.text(
                pos,
                y,
                "—" if pd.isna(value) else signed(value),
                ha="center",
                size=13.2,
                weight="bold",
                color=color,
            )
    fig.text(
        0.065,
        0.158,
        "同行范围限于市场数据合格的主表，始终剔除本公司。横线表示该组不足两家，无法展示。",
        size=10.6,
        color=SLATE,
    )
    return fig


def benchmark_charts(tables):
    yield "01 三日涨跌幅与均值", market_chart(tables["三日基准对照"])
    yield "02 三日持有路径", market_path(tables["持有收益路径_pct"])
    yield "03 同行业对照", peer_chart(tables["同行对照"])
