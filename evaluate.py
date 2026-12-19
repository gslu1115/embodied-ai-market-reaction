"""Score all methods against the very same company-level reference records."""

import argparse
from pathlib import Path

import numpy as np
from sklearn.metrics import precision_recall_fscore_support

from classify import METHODS
from corpus import CACHE, RESULTS, rows, save
from handoff import keyed


def test_set(predictions, records, provisional):
    pool = keyed(predictions)
    references = keyed(records, pool)
    selected = []
    for k, r in pool.items():
        if r["数据集"] != "测试":
            continue
        ref = references[k]
        if provisional:
            if ref["来源"] != "双轮AI复核":
                continue
            target = ref["AI建议阶段"]
        else:
            if ref["标注状态"] != "已冻结":
                continue
            target = ref["业务阶段"]
        if target in ("0", "1", "2", "3"):
            selected.append((int(target), r))
    if not selected:
        raise ValueError("No eligible test labels. Blank labels cannot be treated as zero.")
    return selected


def comparison(selected):
    truth = [t for t, _ in selected]
    tables, details, matrices = [], [], {}
    for model in METHODS:
        # summarize() emits integers, whereas the same predictions read from CSV are strings.
        labels = ["" if row[model] is None else str(row[model]) for _, row in selected]
        pred = [int(label) if label in ("0", "1", "2", "3") else 4 for label in labels]
        p, r, f, n = precision_recall_fscore_support(
            truth, pred, labels=[0, 1, 2, 3], zero_division=0
        )
        matrix = np.zeros((4, 5), dtype=int)
        np.add.at(matrix, (truth, pred), 1)
        matrices[model] = matrix
        tables.append(
            {
                "方法": model,
                "公司数": len(truth),
                "准确率": np.trace(matrix) / len(truth),
                "宏精确率": p.mean(),
                "宏召回率": r.mean(),
                "宏F1": f.mean(),
                "预测U": labels.count("U"),
                "无预测": labels.count(""),
            }
        )
        for j in range(4):
            details.append(
                {
                    "方法": model,
                    "阶段": j,
                    "支持数": n[j],
                    "精确率": p[j],
                    "召回率": r[j],
                    "F1": f[j],
                }
            )
    return tables, details, matrices


def charts(tables, matrices, title, folder):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.colors import LinearSegmentedColormap

    available = {f.name for f in font_manager.fontManager.ttflist}
    cn = next(
        (
            f
            for f in [
                "Microsoft YaHei",
                "Noto Sans CJK SC",
                "PingFang SC",
                "SimHei",
                "WenQuanYi Micro Hei",
            ]
            if f in available
        ),
        None,
    )
    if not cn:
        raise RuntimeError("Install a Chinese font, e.g. Noto Sans CJK SC, to plot.")
    plt.rcParams.update(
        {"font.family": cn, "font.size": 11, "text.color": "#173348", "axes.unicode_minus": False}
    )
    colors = ["#66829b", "#c98139", "#327c9b", "#087768"]
    fig, ax = plt.subplots(figsize=(10.8, 5.2))
    fig.subplots_adjust(top=0.75, bottom=0.16, left=0.16, right=0.94)
    fig.text(0.055, 0.89, "四种方法识别业务阶段的表现", fontsize=19, weight="bold")
    fig.text(
        0.055,
        0.805,
        f"{title}    /    公司级测试样本 {tables[0]['公司数']} 家    /    指标范围 0 至 1",
        color="#476376",
    )
    y = np.arange(4)
    for j, row in enumerate(tables):
        bars = ax.barh(j, row["宏F1"], height=0.46, color=colors[j])
        ax.bar_label(bars, fmt="%.3f", padding=6, fontweight="bold")
    ax.set_yticks(y, METHODS)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.05)
    ax.spines[:].set_visible(False)
    ax.grid(axis="x", color="#dee6e9")
    ax.tick_params(length=0, pad=8)
    ax.set_axisbelow(True)
    fig.text(
        0.055,
        0.035,
        "宏平均 F1 对四个阶段等权。未预测或预测为 U 的公司仍计入分母。",
        color="#476376",
        fontsize=10,
    )
    fig.savefig(folder / "方法对比.png", dpi=180, facecolor="white")
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(10.6, 8.7))
    fig.subplots_adjust(top=0.82, bottom=0.12, left=0.12, right=0.94, hspace=0.5, wspace=0.42)
    fig.text(0.055, 0.935, "各阶段误判分布", fontsize=19, weight="bold")
    fig.text(
        0.055,
        0.882,
        title + "    /    纵轴为参考阶段，横轴为预测阶段。数字为公司数，色深表示行内比例。",
        color="#476376",
    )
    cmap = LinearSegmentedColormap.from_list("mint", ["#f0f5f6", "#087768"])
    for ax, (model, m) in zip(axes.flat, matrices.items()):
        frac = m / np.maximum(m.sum(axis=1, keepdims=True), 1)
        ax.imshow(frac, vmin=0, vmax=1, cmap=cmap, aspect="auto")
        for (j, k), n in np.ndenumerate(m):
            ax.text(
                k,
                j,
                str(n),
                ha="center",
                va="center",
                color="white" if frac[j, k] > 0.57 else "#193447",
                fontsize=12,
            )
        ax.set_title(model, pad=7, loc="left", weight="bold")
        ax.set_xticks(range(5), ["0", "1", "2", "3", "U / 空"])
        ax.set_yticks(range(4), ["0 无关", "1 研发", "2 验证", "3 生产交付"])
        ax.tick_params(length=0, pad=6)
        ax.spines[:].set_visible(False)
    fig.text(
        0.055,
        0.035,
        "只比较同一批有明确参考阶段的测试公司。类别不均衡时应同时结合逐类召回率。",
        color="#476376",
        fontsize=10,
    )
    fig.savefig(folder / "混淆矩阵.png", dpi=180, facecolor="white")
    plt.close(fig)


def export_comparison(test, folder, title, *, source=None):
    """Export aggregate diagnostics. Keep public CSV schemas when no source is requested."""
    tables, details, matrices = comparison(test)
    matrix_rows = [
        {
            "方法": m,
            "参考阶段": i,
            **dict(zip(["预测0", "预测1", "预测2", "预测3", "预测U或空"], line)),
        }
        for m, a in matrices.items()
        for i, line in enumerate(a)
    ]
    for name, data in (("模型对比", tables), ("分类指标", details), ("混淆矩阵", matrix_rows)):
        if source is not None:
            data = [{**row, "对照口径": source} for row in data]
        save(folder / (name + ".csv"), data)
    charts(tables, matrices, title, folder)
    return tables


def run(reference, provisional, folder):
    if not reference.exists():
        raise FileNotFoundError(reference)
    test = test_set(rows(CACHE / "模型结果.csv"), rows(reference), provisional)
    title = "AI 双轮预标注对照，未经人工冻结" if provisional else "双人已冻结标签"
    tables = export_comparison(test, folder, title)
    print(title, len(test), [(t["方法"], round(t["宏F1"], 4)) for t in tables])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("reference", type=Path)
    p.add_argument(
        "--provisional",
        action="store_true",
        help="Use only independently reviewed AI suggestions for a preliminary diagnostic",
    )
    args = p.parse_args()
    run(args.reference, args.provisional, RESULTS / ("预评估" if args.provisional else "正式评估"))
