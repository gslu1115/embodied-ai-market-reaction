"""用公开汇总表重算文本指标和组均值差，调用项目绘图函数。"""

from pathlib import Path

import numpy as np
import pandas as pd

from check_delivery import check
from market.assisted_charts import assisted_charts
from market.benchmark_charts import benchmark_charts
from market.charts import render
from market.diagnostic_charts import diagnostic_charts
from market.report import report

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "results/交接"
OUTPUT = ROOT / "private/图表复现"


def check_text(folder, filename, n):
    matrix = pd.read_csv(folder / "混淆矩阵.csv")
    published = pd.read_csv(folder / filename).set_index("方法")
    for method, rows in matrix.groupby("方法", sort=False):
        cells = rows.sort_values("参考阶段").filter(regex="^预测").to_numpy(int)
        if cells.sum() != n or len(cells) != 4 or (cells < 0).any():
            raise ValueError(f"{method} 的混淆矩阵需要复核")
        # 第五列如有待定预测，保留在召回率和准确率的分母内。
        correct = np.diag(cells)
        actual = cells.sum(axis=1)
        predicted = cells.sum(axis=0)[:4]
        macro = (2 * correct / (actual + predicted)).mean()
        recall = correct[3] / actual[3]
        expected = published.loc[method]
        np.testing.assert_allclose(
            [correct.sum() / n, macro],
            [expected["准确率"], expected["宏F1"]],
            rtol=0,
            atol=1e-9,
        )
        print(f"{method}  宏 F1 {macro:.3f}  生产交付召回率 {recall:.1%}")


def check_market(tables):
    means = tables["分组描述"]
    primary = (
        (means["研究"] == "业务阶段")
        & (means["口径"] == "主窗口")
        & (means["窗口"] == "3日CAR")
    )
    groups = means.loc[primary].set_index("分组")
    delta = groups.at["验证交付组", "均值"] - groups.at["研发组", "均值"]
    models = tables["模型对照"]
    mask = (
        (models["研究"] == "业务阶段")
        & (models["口径"] == "主窗口")
        & (models["窗口"] == "3日CAR")
        & (models["模型"] == "均值差")
    )
    np.testing.assert_allclose(
        delta, models.loc[mask, "估计值"].item(), atol=1e-7, rtol=0
    )
    print(groups[["样本量", "均值"]].to_string())
    print(f"三日 CAR 均值差为 {delta:+.3f} 个百分点，尚未控制其他特征。")


def draw(section, mode):
    tables = {
        file.stem: pd.read_csv(file, float_precision="round_trip").drop(
            columns="运行模式", errors="ignore"
        )
        for file in sorted((DATA / section).glob("*.csv"))
    }
    counts = None
    if mode == "assisted":
        check_market(tables)
        counts = tables.pop("覆盖记录").iloc[0].astype(int).to_dict()
        tables["异质性"] = pd.DataFrame()
        figures = assisted_charts(tables, counts)
    elif mode == "benchmark":
        figures = benchmark_charts(tables)
    else:
        figures = diagnostic_charts(tables)
    folder = OUTPUT / section
    pictures = render(folder / "图表", figures)
    path, _ = report(folder, mode, pictures, tables, 20261117, counts)
    print(f"{section}生成 {len(pictures)} 张图，见 {path.relative_to(ROOT)}")


def main():
    check(ROOT / "03_数据与程序/文本交付/v01")
    print("原测试集可评价的 138 家")
    check_text(DATA / "文本留出", "模型对比.csv", 138)
    print("另取开发集 400 家进行嵌套验证")
    check_text(ROOT / "results/文本改进", "方法对照.csv", 400)
    for section, mode in [
        ("市场反应", "assisted"),
        ("基准对照", "benchmark"),
        ("预测诊断", "diagnostics"),
    ]:
        draw(section, mode)


if __name__ == "__main__":
    main()
