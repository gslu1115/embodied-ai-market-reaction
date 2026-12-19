"""Produce aggregate figures only, without company identifiers or labels."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.font_manager import fontManager
import numpy as np
import pandas as pd

from corpus import ROOT

INK = "#15344b"
GREY = "#526878"
TEAL = "#087366"
BLUE = "#38659f"


def style():
    installed = {f.name for f in fontManager.ttflist}
    families = (
        "Microsoft YaHei",
        "Noto Sans CJK SC",
        "PingFang SC",
        "SimHei",
        "WenQuanYi Micro Hei",
    )
    font = next((f for f in families if f in installed), None)
    if not font:
        raise RuntimeError("请安装中文字体，例如 Noto Sans CJK SC")
    plt.rcParams.update(
        {"font.family": font, "text.color": INK, "axes.unicode_minus": False}
    )


def chart(df):
    fig, axes = plt.subplots(1, 3, figsize=(13, 7.3), sharey=True)
    fig.subplots_adjust(left=0.155, right=0.975, wspace=0.16, top=0.738, bottom=0.165)
    fig.text(
        0.045,
        0.912,
        "企业业务阶段识别   /   同一批公司的折外结果",
        size=20,
        weight="bold",
    )
    n = int(df["公司数"].iloc[0])
    positives = int((df["交付判对"] + df["漏报"]).iloc[0])
    fig.text(
        0.045,
        0.852,
        f"v04-ai 辅助参考    ·    {n} 家开发公司    ·    其中 {positives} 家属于生产交付阶段    ·    外层五折，内层四折",
        size=12,
        color=GREY,
    )
    names = df["方法"].tolist()
    colors = [
        TEAL if name == "内层选模" else BLUE if i >= 4 else "#859bad"
        for i, name in enumerate(names)
    ]
    y = np.arange(len(names))[::-1]
    for ax, field in zip(axes, ["宏F1", "阶段3召回率", "阶段3精确率"]):
        ax.set_title(
            field.replace("阶段3", "生产交付").replace("宏F1", "宏平均 F1"),
            loc="left",
            fontsize=14,
            weight="bold",
            pad=14,
        )
        ax.set_xlim(0, 1)
        ax.set_yticks(y, names, color=INK, fontsize=12)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
        ax.grid(axis="x", color="#e6edef", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.tick_params(axis="both", length=0, pad=8)
        ax.tick_params(axis="x", labelcolor=GREY)
        ax.axhline(len(df) - 4.5, color="#d3dfe4", lw=1)
        ax.barh(y, df[field], color=colors, height=0.57)
        for yi, value in zip(y, df[field]):
            ax.text(
                value + 0.025,
                yi,
                f"{value:.3f}" if field == "宏F1" else f"{value:.1%}",
                va="center",
                size=11,
            )
    fig.text(
        0.045,
        0.048,
        "灰色为原方法，蓝色为固定监督对照，绿色为内层选模。每家公司只在外层留出时计分一次。",
        color=GREY,
        size=11,
    )
    return fig


def matrices(rows):
    cmap = LinearSegmentedColormap.from_list("coverage", ["#f0f5f5", TEAL])
    fig, axes = plt.subplots(1, 4, figsize=(15.5, 5.6))
    fig.subplots_adjust(left=0.089, right=0.974, top=0.735, bottom=0.21, wspace=0.22)
    fig.text(
        0.043,
        0.89,
        "业务阶段混淆矩阵   /   每行对应一个参考阶段",
        size=20,
        weight="bold",
    )
    fig.text(
        0.043,
        0.806,
        "横轴为预测阶段，纵轴为 v04-ai 参考阶段。格内数字是公司数，底色深浅按行内比例表示。",
        size=12,
        color=GREY,
    )
    for i, (ax, label) in enumerate(
        zip(axes, ["关键词", "BGE+语境", "等权融合", "内层选模"])
    ):
        counts = (
            rows.loc[rows["方法"] == label]
            .sort_values("参考阶段")
            .iloc[:, -4:]
            .to_numpy(int)
        )
        ratios = counts / counts.sum(axis=1, keepdims=True)
        ax.imshow(ratios, vmin=0, vmax=1, cmap=cmap)
        ax.set_title(label, size=14, weight="bold", pad=11)
        ax.set_xticks(range(4))
        ax.set_yticks(
            range(4),
            ["0  无明确业务", "1  布局研发", "2  送样验证", "3  生产交付"]
            if i == 0
            else [],
        )
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=7)
        for (r, c), v in np.ndenumerate(counts):
            ax.text(
                c,
                r,
                str(v),
                ha="center",
                va="center",
                color="white" if ratios[r, c] > 0.58 else INK,
                fontsize=13,
            )
    fig.text(
        0.043,
        0.065,
        "四个面板采用相同公司名单。比较最下行可观察交付企业被归为研发或验证的情况。",
        size=11,
        color=GREY,
    )
    return fig


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, default=ROOT / "private/text_v05")
    folder = parser.parse_args().folder
    style()
    for name, source, draw in [
        ("方法对照", "方法对照", chart),
        ("阶段混淆", "混淆矩阵", matrices),
    ]:
        fig = draw(pd.read_csv(folder / (source + ".csv")))
        for fmt in ("png", "svg"):
            fig.savefig(folder / f"{name}.{fmt}", dpi=155, facecolor="white")
        plt.close(fig)


if __name__ == "__main__":
    main()
