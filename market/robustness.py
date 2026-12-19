"""Targeted sensitivity checks using the same pre-event adjustment as the full OLS."""

import numpy as np
import pandas as pd

from market.events import VOLATILITY
from market.inference import InsufficientData, linear
from market.samples import MAIN, PRIMARY, covariates, exposure


def leave_one_out(sample: pd.DataFrame, study: str) -> list[dict]:
    """Remove all companies exposed to a theme, including multi-theme companies."""
    themes = sample["来源主题"].str.get_dummies(sep="、")
    industries = sample["行业参考"].value_counts().head(5)
    masks = [("来源主题", name, col.eq(1)) for name, col in themes.items()]
    masks.extend(
        ("行业参考", name, sample["行业参考"].eq(name))
        for name, count in industries.items()
        if count >= 10
    )
    outputs = []
    for source, name, omitted in masks:
        keep = sample.loc[~omitted]
        record = {
            "研究": study,
            "类型": source,
            "剔除项": name,
            "剔除数": int(omitted.sum()),
            "样本量": len(keep),
        }
        try:
            if len(keep) < 4 or (study != PRIMARY and keep[study].nunique() < 2):
                raise InsufficientData("剩余样本或特征变化不足")
            d = exposure(keep, study)
            if study == PRIMARY and min(d.sum(), len(d) - d.sum()) < 2:
                raise InsufficientData("剩余组别不足")
            if study != PRIMARY:
                record["原量纲标准差"] = keep[study].std(ddof=1)
            estimate = linear(keep[MAIN].to_numpy(), d, covariates(keep, study).to_numpy())
            record.update(estimate.record())
        except InsufficientData as exc:
            record["限制"] = str(exc)
        outputs.append(record)
    return outputs


def interaction_slopes(x: pd.DataFrame, y: np.ndarray, d: np.ndarray, study: str) -> list[dict]:
    """Separate, prespecified interactions for a one-SD increase in each modifier."""
    outputs = []
    for name in ("总资产自然对数", VOLATILITY):
        if name not in x:
            continue
        moderator = (x[name] - x[name].mean()) / x[name].std(ddof=1)
        record = {"研究": study, "交互项": name, "样本量": len(y)}
        try:
            controls = np.column_stack([d, x.to_numpy()])
            record.update(linear(y, d * moderator.to_numpy(), controls).record())
        except InsufficientData as exc:
            record["限制"] = str(exc)
        outputs.append(record)
    return outputs
