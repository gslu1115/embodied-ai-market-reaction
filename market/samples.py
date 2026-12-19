"""Prespecified study populations and a positive list of pre-event covariates."""

import numpy as np
import pandas as pd

from market.contract import (
    FINANCE,
    KEYWORD,
    RELEVANCE,
    SEMANTIC,
    STAGE,
    STRICT,
    TRADING,
)

PRIMARY = "业务阶段"
DIRECT = "仅人形直接相关"
DELIVERY = "严格交付"
PROJECT = "人形项目阶段"
PROJECT_DELIVERY = "人形严格交付"
NO_INVESTMENT = "剔除战略投资"
CONTINUOUS = (KEYWORD, SEMANTIC)
MAIN = "3日CAR"
DYNAMIC = ["首日CAR", MAIN, "5日CAR", "20日CAR", "第6至20日CAR"]
GROUPS = ["研发组", "验证交付组"]


def eligible(companies: pd.DataFrame, study: str, *, balanced: bool = False) -> pd.DataFrame:
    """Never select on predicted stage. Compare continuous features on identical rows."""
    required = DYNAMIC if balanced else [MAIN]
    keep = companies["主表可用"] & companies[required].notna().all(axis=1)
    if study in CONTINUOUS:
        keep &= companies[[*CONTINUOUS, "报告字符数"]].notna().all(axis=1)
    elif study in (PRIMARY, DIRECT, DELIVERY):
        stage = companies[STAGE]
        if study == DIRECT:
            keep &= companies[RELEVANCE].eq("1")
        advanced = stage.isin(["2", "3"])
        if study == DELIVERY:
            advanced = stage.eq("3") & companies[STRICT].eq("1")
        keep &= companies["标注状态"].eq("已冻结") & (stage.eq("1") | advanced)
    else:
        raise ValueError(f"未知分析口径 {study}")
    return companies.loc[keep].sort_index()


def exposure(sample: pd.DataFrame, study: str) -> np.ndarray:
    """One standard deviation refers to the selected sample, not the candidate pool."""
    if study in CONTINUOUS:
        values = sample[study].to_numpy(float)
        if len(values) < 2 or not np.isfinite(values).all() or values.std(ddof=1) <= 1e-12:
            raise ValueError("连续特征缺失或没有有效变异")
        return (values - values.mean()) / values.std(ddof=1)
    return sample[STAGE].isin(["2", "3"]).to_numpy(float)


def covariates(sample: pd.DataFrame, study: str, *, full: bool = True) -> pd.DataFrame:
    """Exclude outcome flags, stage predictions and post-cutoff information by construction."""
    if not full:
        return sample[TRADING].astype(float)
    numeric = sample[TRADING + FINANCE].astype(float).copy()
    numeric["报告长度对数"] = np.log(sample["报告字符数"])
    if study not in CONTINUOUS:
        numeric[KEYWORD] = sample[KEYWORD]
    board = pd.Series(
        np.select(
            [
                sample.index.str.startswith("688"),
                sample.index.str.startswith("30"),
                sample.index.str.endswith(".SH"),
            ],
            ["科创板", "创业板", "沪市主板"],
            default="深市主板",
        ),
        index=sample.index,
    )
    themes = sample["来源主题"].str.get_dummies(sep="、").add_prefix("主题_")
    boards = pd.get_dummies(board, prefix="板块", drop_first=True, dtype=float)
    design = pd.concat([numeric, boards, themes], axis=1).astype(float)
    # A required control missing for everyone must still fail the complete-case check.
    return design.loc[:, design.isna().any() | design.nunique().gt(1)]
