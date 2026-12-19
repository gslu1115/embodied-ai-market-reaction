"""Exploratory honest forests with external, out-of-fold group validation."""

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, StratifiedKFold

from market.dml import RIDGE, Settings, learner, predict_oof
from market.events import VOLATILITY
from market.inference import InsufficientData, partial_slope


def forest_groups(
    x: pd.DataFrame, y: np.ndarray, d: np.ndarray, binary: bool, settings: Settings
) -> list[dict]:
    """Only two ex-ante effect modifiers; all other pre-event features are controls."""
    if len(y) < 200 or (binary and min(d.sum(), len(y) - d.sum()) < 40):
        raise InsufficientData("森林要求至少 200 家，二元比较每组至少 40 家")
    from econml.dml import CausalForestDML

    modifiers = ["总资产自然对数", VOLATILITY]
    if not set(modifiers).issubset(x.columns):
        raise InsufficientData("规模或波动率无变化")
    z, w = x[modifiers].to_numpy(), x.drop(columns=modifiers).to_numpy()
    split_class = StratifiedKFold if binary else KFold
    outer = list(split_class(2, shuffle=True, random_state=settings.seed).split(z, d))
    predicted = np.empty(len(y))
    above = np.zeros((len(y), 3), dtype=bool)
    for train, test in outer:
        forest = CausalForestDML(
            model_y=learner(RIDGE, False, settings),
            model_t=learner(RIDGE, binary, settings),
            discrete_treatment=binary,
            cv=3,
            n_estimators=400,
            min_samples_leaf=8,
            honest=True,
            inference=False,
            drate=False,
            n_jobs=1,
            random_state=settings.seed,
        )
        forest.fit(
            y[train], d[train], X=z[train], W=w[train] if w.shape[1] else None, inference=None
        )
        predicted[test] = forest.effect(z[test]).ravel()
        above[test, :2] = z[test] > np.median(z[train], axis=0)
        above[test, 2] = predicted[test] > np.median(forest.effect(z[train]))

    # The validation outcome was never used for the company's predicted group.
    u = y - predict_oof(x.to_numpy(), y, outer, RIDGE, False, settings)
    v = d - predict_oof(x.to_numpy(), d, outer, RIDGE, binary, settings)
    records = []
    for name, flag in zip(["资产规模", "事前波动", "森林预测"], above.T):
        for side, mask in [("低", ~flag), ("高", flag)]:
            record = {"维度": name, "分层": side, "样本量": int(mask.sum())}
            if mask.sum() < 30 or (binary and min(d[mask].sum(), (1 - d[mask]).sum()) < 10):
                record["说明"] = "留出子组支持不足"
            elif np.mean(v[mask] ** 2) < 0.01:
                record["说明"] = "留出子组剩余变异不足"
            else:
                try:
                    record.update(partial_slope(u[mask], v[mask]).record())
                    record["森林预测均值"] = predicted[mask].mean()
                except InsufficientData as exc:
                    record["说明"] = str(exc)
            records.append(record)
    return records
