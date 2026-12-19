"""Company-level scope checks, restricted to the already eligible stage population."""

import numpy as np
import pandas as pd

from market.contract import RELEVANCE
from market.inference import InsufficientData, linear
from market.samples import MAIN, PRIMARY, covariates, exposure

DIFFERENCE = "直接相关减其他"
INTERACTION = "阶段差之差"


def coverage(primary: pd.DataFrame) -> list[dict]:
    """Report missing scope explicitly. A blank or U never means 'other'."""
    flag = primary[RELEVANCE]
    masks = [
        ("人形直接相关", flag.eq("1")),
        ("其他具身智能", flag.eq("0")),
        ("相关性未定", ~flag.isin(["0", "1"])),
    ]
    rows = []
    for name, mask in masks:
        group = primary.loc[mask]
        advanced = int(exposure(group, PRIMARY).sum())
        rows.append(
            {
                "公司范围": name,
                "样本量": len(group),
                "研发组": len(group) - advanced,
                "验证交付组": advanced,
                "三日CAR均值": group[MAIN].mean()
                if len(group) >= 2 and name != "相关性未定"
                else None,
            }
        )
    return rows


def contrasts(primary: pd.DataFrame) -> list[dict]:
    """Separate a scope-level difference from moderation of the stage contrast.

    Let R denote direct involvement and D denote validation/delivery. The
    interaction coefficient compares (D1-D0 | R1) with (D1-D0 | R0).
    A single regression estimates the uncertainty of that difference.
    """
    known = primary.loc[primary[RELEVANCE].isin(["0", "1"])]
    if known.empty:
        return [{"样本量": 0, "限制": "主比较中没有明确相关性的公司"}]
    complete = np.isfinite(covariates(known, PRIMARY)).all(axis=1)
    sample = known.loc[complete]
    r = sample[RELEVANCE].eq("1").to_numpy(float)
    d = exposure(sample, PRIMARY)
    cells = np.bincount((2 * r + d).astype(int), minlength=4)
    info = {
        "样本量": len(sample),
        "控制项缺失": len(known) - len(sample),
        "最小单元": int(cells.min()),
    }
    if len(sample) < 60 or cells.min() < 10:
        return [
            {**info, "限制": "相关性已知且控制完整的样本不足 60 家，或四个交叉组中有组不足 10 家"}
        ]

    y = sample[MAIN].to_numpy(float)
    controls = covariates(sample, PRIMARY).to_numpy()
    both = np.column_stack([r, d])
    models = [
        (DIFFERENCE, "未调整", r, None),
        (DIFFERENCE, "完整调整", r, np.column_stack([d, controls])),
        (INTERACTION, "未调整", r * d, both),
        (INTERACTION, "完整调整", r * d, np.column_stack([both, controls])),
    ]
    rows = []
    for question, adjustment, target, design in models:
        row = {**info, "比较": question, "模型": adjustment}
        try:
            row.update(linear(y, target, design).record())
        except InsufficientData as exc:
            row["限制"] = str(exc)
        rows.append(row)
    return rows
