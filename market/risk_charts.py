"""Report the original prediction problem separately from changes in the benchmark."""

import pandas as pd
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator, PercentFormatter

from market import risk_study as study
from market.charts import BLUE, MINT, NAVY, RUST, SLATE, TEAL, axes, interval_chart, sheet


def _main(data):
    return data.loc[data["样本"].eq(study.LONG) & data["目标"].eq(study.RAW)]


def _table(frame):
    return (
        '<div class="scroll">'
        + frame.to_html(index=False, na_rep="—", border=0, float_format=lambda v: f"{v:.4f}")
        + "</div>"
    )


def _cards(runs):
    base = runs[runs.方案.eq(study.LASSO)].set_index("种子")
    new = runs[runs.方案.eq(study.EQUAL)].set_index("种子")
    parts = []
    for label, key, fmt in (
        ("均方根误差 RMSE", "RMSE", ".3f"),
        ("平均绝对误差 MAE", "MAE", ".3f"),
        ("误差大于 4 个百分点", "超过4占比", ".1%"),
    ):
        pair = pd.concat([base[key], new[key]], axis=1).dropna()
        if pair.empty:
            continue
        before, after = pair.median()
        wins = int((pair.iloc[:, 1] < pair.iloc[:, 0]).sum())
        parts.append(
            f"<div>{label}<strong>{before:{fmt}} → {after:{fmt}}</strong>"
            f"<small>{wins}/{len(pair)} 轮降低</small></div>"
        )
    return (
        '<div class="scorecards">' + "".join(parts) + "</div>"
        if parts
        else ("<p>没有可配对的预测，请在逐次表中核对限制。</p>")
    )


def _tail(tables):
    profile = tables[study.PROFILE]
    check = tables[study.LEAVE_ONE]
    if profile.empty or "方案" not in check or "RMSE" not in check:
        return ""
    full = profile.loc[profile.分层.eq("全样本")].set_index("方案")
    rows = check.dropna(subset=["RMSE"]).set_index("方案")
    if not {study.LASSO, study.EQUAL}.issubset(full.index.intersection(rows.index)):
        return ""
    first, last = rows.loc[study.LASSO], rows.loc[study.EQUAL]
    point = full.loc[study.EQUAL]
    return (
        f"<p>等权方案中，有 {int(point['每轮都超过4的公司数'])} 家在全部 {int(point['有效轮数'])} 轮有效预测中"
        f"绝对误差均超过 4 个百分点。另有 {int(point['每轮都不超过4的公司数'])} 家每轮都在这一范围内。</p>"
        f"<p>再单独留出每一个行业，原特征和等权方案的 RMSE 分别为 {first.RMSE:.3f} 和 {last.RMSE:.3f}。"
        f"{int(last['误差下降公司数'])} 家公司绝对误差下降，{int(last['行业数'])} 个行业中有 "
        f"{int(last['平方误差下降行业数'])} 个行业的总平方误差下降。这仍是同一次公告。</p>"
    )


def overview(tables, seed):
    runs = _main(tables[study.RUNS])
    info = runs.iloc[0]
    scores = _main(tables[study.SUMMARY])[
        ["方案", "特征数", "RMSE", "MAE", "超过4占比", "误差90分位", "收益R2", "Brier", "预测次数"]
    ].copy()
    scores["特征数"] = scores["特征数"].map(lambda n: str(int(n)) if pd.notna(n) else "组合")
    scores["超过4占比"] = scores["超过4占比"].map(lambda x: f"{x:.1%}" if pd.notna(x) else "—")
    scores.rename(
        columns={"收益R2": "收益 R²", "误差90分位": "误差 P90", "超过4占比": "大误差占比"},
        inplace=True,
    )
    first = tables[study.RUNS]
    stages = first.loc[
        first.种子.eq(seed) & first.用途.eq("阶段差"),
        ["样本", "公司数", "方案", "估计值", "下限", "上限", "p值", "限制"],
    ]
    return "".join(
        [
            '<section id="overview" class="controls"><h2>原特征与 250 日主题等权方案</h2>',
            f"<p>{info.公司数} 家公司，来自 {info.行业数} 个行业。研发组 {info.研发组} 家，"
            f"验证交付组 {info.验证交付组} 家。两种方案预测同一个三日 CAR，采用相同的行业划分和 Lasso。</p>",
            _cards(runs),
            "<small>箭头两端分别为各轮中位数。前两项以百分点计，第三项是绝对误差超过 4 个百分点的公司比例。"
            "重复分折只检查划分敏感性。主题方案在首轮比较后追加，仍需新事件验证。</small>",
            _tail(tables),
            "<h2>哪些事前信息有用？</h2>",
            "<p>原特征沿用控制项实验的全部扩展变量。先加市场与机器人指数的风险指标，再加入个股对各 ETF 主题的敏感度。"
            "每个主题均先剔除该公司，再用其余股票的等权或持仓加权收益估计。历史数据截至 11 月 9 日。</p>",
            _table(scores),
            "<small>P90 表示绝对误差的第 90 百分位。组别概率的 Brier 分数越小越好。"
            "Huber 和四模型等权只比较预测。四模型指原特征 Lasso、Huber 与增加 120 日、250 日风险的两个 Lasso。"
            "超过 4 个百分点仅为阅读误差的参照，不用于删样本或选模型。</small>",
            f"<h2>主种子 {seed} 的阶段差与 95% 区间</h2>",
            "<p>验证交付组减研发组，单位为百分点。阶段差用 DML 估计，区间按行业聚类。"
            "每行对应一次拟合，不将多次分折当成多次独立事件。OLS 与未调整均值差见下方明细。</p>",
            _table(stages),
            "<small>市场模型扣除按历史系数估算的正常收益。加入机器人指数还可能扣除公告引发的共同反应。"
            "同行基准仅用广义阶段样本外的同一行业公司，至少 3 家。换基准会改变预测目标，"
            "相应 RMSE 只与各自的训练折均值比较。</small></section>",
        ]
    )


def _tone(label):
    if label == study.EQUAL:
        return TEAL
    if label == study.LASSO:
        return NAVY
    return SLATE if label in (study.ROBUST, study.BLEND) else BLUE


def _errors(runs):
    fig = sheet(
        "risk",
        "三日超额收益的预测误差",
        "同一批公司、相同行业划分。圆点为各轮中位数，横线为中间 50% 的结果。三个指标均越低越好。",
        "虚线标出原特征 Lasso。横线反映分折波动，不能当作置信区间。大误差指绝对误差超过 4 个百分点。",
    )
    labels = list(runs.方案.unique())
    bottom, height = 0.19, 0.472
    step = height / len(labels)
    fig.text(0.065, 0.69, "预测方案", color=SLATE, size=11)
    for i, name in enumerate(labels):
        y = bottom + height - (i + 0.5) * step
        if name == study.EQUAL:
            fig.add_artist(
                Rectangle(
                    (0.058, y - step / 2),
                    0.889,
                    step,
                    color=MINT,
                    transform=fig.transFigure,
                    zorder=-1,
                )
            )
        fig.text(
            0.065,
            y,
            name,
            color=_tone(name),
            va="center",
            size=11,
            weight="bold" if name in (study.EQUAL, study.LASSO) else "normal",
        )
    for metric, title, left in [
        ("RMSE", "RMSE（百分点）", 0.267),
        ("MAE", "MAE（百分点）", 0.507),
        ("超过4占比", "大误差占比", 0.747),
    ]:
        fig.text(left, 0.69, title, size=11, weight="bold")
        ax = axes(fig, [left, bottom, 0.135, height], "x")
        ax.set_facecolor("none")
        ax.set(yticks=[], ylim=(len(labels) - 0.5, -0.5))
        ax.margins(x=0.10)
        ax.xaxis.set_major_locator(MaxNLocator(3))
        if metric == "超过4占比":
            ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        for i, label in enumerate(labels):
            values = runs.loc[runs.方案.eq(label), metric].dropna()
            if values.empty:
                continue
            lo, point, hi = values.quantile([0.25, 0.5, 0.75])
            color = _tone(label)
            if label == study.LASSO:
                ax.axvline(point, color=SLATE, ls="--", lw=1)
            ax.plot([lo, hi], [i, i], color=color, lw=4, alpha=0.45, solid_capstyle="round")
            ax.scatter(point, i, s=68, edgecolors="white", color=color, zorder=4)
            text = f"{point:.1%}" if metric == "超过4占比" else f"{point:.3f}"
            fig.text(
                left + 0.188,
                bottom + height - (i + 0.5) * step,
                text,
                color=color,
                va="center",
                ha="right",
                size=10.5,
            )
    return fig


def _tails(profile):
    full = profile[profile.方案.eq(study.EQUAL)].set_index("分层")
    prior = profile[profile.方案.eq(study.LASSO)].set_index("分层")
    fig = sheet(
        "risk",
        "哪些公司的三日收益更难预测？",
        "按公告前 250 个交易日的个股日波动率分为三组。分组只用于检查误差，所有公司仍参与预测。",
        "浅蓝表示原特征 Lasso，深绿表示 250 日主题等权。每根柱表示各轮中位数，右图按绝对误差统计。",
    )
    fig.text(0.065, 0.687, "波动率分组", size=11, color=SLATE)
    labels = ["低波动", "中波动", "高波动"]
    for i, name in enumerate(labels):
        fig.text(0.065, 0.583 - i * 0.155, name, color=NAVY, size=14, weight="bold")
        fig.text(
            0.065,
            0.545 - i * 0.155,
            f"{int(full.at[name, '公司数'])} 家公司",
            size=10.5,
            color=SLATE,
        )
    for metric, title, left in [
        ("RMSE", "RMSE（百分点）", 0.236),
        ("超过4占比", "绝对误差超过 4 个百分点的公司占比", 0.617),
    ]:
        fig.text(left, 0.687, title, size=11.2, weight="bold")
        ax = axes(fig, [left, 0.185, 0.314, 0.465], "x")
        ax.set(yticks=[], ylim=(2.5, -0.5))
        top = max(float(x.loc[labels, metric].max()) for x in (prior, full)) or 1
        ax.set_xlim(0, top * 1.24)
        ax.xaxis.set_major_locator(MaxNLocator(5))
        if metric == "超过4占比":
            ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        for offset, rows, color in ((-0.16, prior, "#A4BEDF"), (0.16, full, TEAL)):
            for i, value in enumerate(rows.loc[labels, metric]):
                ax.barh(i + offset, value, 0.24, color=color)
                text = f"{value:.1%}" if metric == "超过4占比" else f"{value:.3f}"
                ax.text(
                    value + 0.025 * top,
                    i + offset,
                    text,
                    va="center",
                    color=NAVY if offset < 0 else TEAL,
                    size=11,
                )
    return fig


def risk_charts(tables, seed):
    runs = tables[study.RUNS]
    main = _main(runs)
    if main.RMSE.notna().any():
        yield "三日预测误差", _errors(main)
    profile = tables[study.PROFILE]
    if not profile.empty and all(
        (profile.方案 == label).sum() == 4 for label in (study.LASSO, study.EQUAL)
    ):
        yield "事前波动与大误差", _tails(profile)
    first = runs.loc[runs.种子.eq(seed)].dropna(subset=["估计值"])
    fixed = _main(first)
    if not fixed.empty:
        yield (
            "控制项与阶段差",
            interval_chart(
                fixed,
                "risk",
                "增加风险特征后，业务阶段差有多大？",
                f"同一批 {int(fixed.公司数.iloc[0])} 家公司，固定三日 CAR。验证交付组减研发组，虚线表示零差异。",
                list(fixed.方案),
                [_tone(x) for x in fixed.方案],
                f"主种子 {seed} 的 DML 估计及行业聚类 95% 区间。更好的折外预测不能证明业务阶段与收益有因果关系。",
            ),
        )
    other = first.loc[first.方案.eq(study.LASSO) | first.目标.ne(study.RAW)]
    if other.目标.ne(study.RAW).any():
        yield (
            "收益基准与阶段差",
            interval_chart(
                other,
                "risk",
                "更换收益基准，阶段差会改变吗？",
                "使用相同的原特征。每批样本各自保留原三日 CAR 对照，数值为验证交付组减研发组。",
                [f"{r.目标}   ·   {r.公司数} 家" for r in other.itertuples()],
                [
                    TEAL if label == study.RAW else RUST if label == study.SECTOR else BLUE
                    for label in other.目标
                ],
                f"主种子 {seed} 的 DML 估计及行业聚类 95% 区间。扣除机器人板块的同期涨跌也可能扣除了部分公告反应。",
            ),
        )
