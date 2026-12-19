"""Honest forests, with out-of-fold predictions and independent validation within each split."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, StratifiedKFold

from market.dml import RIDGE, Settings, learner, predict_oof
from market.events import VOLATILITY
from market.inference import InsufficientData, partial_slope

MODIFIERS = ["总资产自然对数", VOLATILITY]
STRATA = ["资产规模", "事前波动", "森林预测"]
FOREST_TREES = 400
LEAF_SIZE = 8
SUBSAMPLE = 0.45
INNER_FOLDS = 3
OUTER_FOLDS = 2


@dataclass
class Validation:
    """Company-level arrays stay in memory. Only aggregate diagnostics leave this module."""

    predicted: np.ndarray
    constant: np.ndarray
    above: np.ndarray
    u: np.ndarray
    v: np.ndarray
    depths: np.ndarray

    def complexity(self) -> dict:
        """Actual tree depths, before any aggregation across repetitions."""
        return {
            "树数": len(self.depths),
            "根节点未分裂": int((self.depths == 0).sum()),
            "深度为一": int((self.depths == 1).sum()),
            "深度至少二": int((self.depths >= 2).sum()),
            "最大深度": int(self.depths.max()),
        }

    def losses(self) -> dict:
        """Compare two estimators trained on the same outer training folds."""
        baseline = np.mean((self.u - self.constant * self.v) ** 2)
        fitted = np.mean((self.u - self.predicted * self.v) ** 2)
        if not np.isfinite([baseline, fitted]).all() or baseline <= 1e-12:
            raise InsufficientData("基准残差损失无效")
        return {
            "基准损失": baseline,
            "森林损失": fitted,
            "相对改善_pct": 100 * (1 - fitted / baseline),
            "森林预测均值": self.predicted.mean(),
            "森林预测标准差": self.predicted.std(ddof=1),
        }

    def strata(self, d: np.ndarray, binary: bool) -> list[dict]:
        records = []
        for name, flag in zip(STRATA, self.above.T):
            for side, mask in [("低", ~flag), ("高", flag)]:
                record = {"维度": name, "分层": side, "样本量": int(mask.sum())}
                if mask.sum() < 30 or (binary and min(d[mask].sum(), (1 - d[mask]).sum()) < 10):
                    record["说明"] = "留出子组支持不足"
                elif np.mean(self.v[mask] ** 2) < 0.01:
                    record["说明"] = "留出子组剩余变异不足"
                else:
                    try:
                        record.update(partial_slope(self.u[mask], self.v[mask]).record())
                        record["森林预测均值"] = self.predicted[mask].mean()
                    except InsufficientData as exc:
                        record["说明"] = str(exc)
                records.append(record)
        return records


def validate_forest(
    x: pd.DataFrame,
    y: np.ndarray,
    d: np.ndarray,
    binary: bool,
    settings: Settings,
    *,
    auxiliary_stage: bool = False,
    outer_folds: int = OUTER_FOLDS,
) -> Validation:
    """Only the explicitly auxiliary broad-stage trial may relax the total count."""
    if len(y) < 200 and not (auxiliary_stage and binary):
        raise InsufficientData("常规森林要求至少 200 家")
    if binary and min(d.sum(), len(y) - d.sum()) < 40:
        raise InsufficientData("二元比较每组至少 40 家")
    if not set(MODIFIERS).issubset(x.columns):
        raise InsufficientData("规模或波动率无变化")
    from econml.dml import CausalForestDML

    z = x[MODIFIERS].to_numpy()
    w = x.drop(columns=MODIFIERS).to_numpy()
    split_class = StratifiedKFold if binary else KFold
    outer = list(split_class(outer_folds, shuffle=True, random_state=settings.seed).split(z, d))
    depths = []
    predicted = np.empty(len(y))
    constant = np.empty(len(y))
    above = np.zeros((len(y), 3), dtype=bool)
    for train, test in outer:
        forest = CausalForestDML(
            model_y=learner(RIDGE, False, settings),
            model_t=learner(RIDGE, binary, settings),
            discrete_treatment=binary,
            cv=INNER_FOLDS,
            n_estimators=FOREST_TREES,
            min_samples_leaf=LEAF_SIZE,
            max_samples=SUBSAMPLE,
            honest=True,
            inference=False,
            drate=False,
            n_jobs=1,
            random_state=settings.seed,
        )
        forest.fit(
            y[train],
            d[train],
            X=z[train],
            W=w[train] if w.shape[1] else None,
            inference=None,
            cache_values=True,
        )
        # Inner out-of-fold residuals belong to the outer TRAINING sample only.
        # The constant and forest use identical nuisance fits and neither sees test Y.
        u_train, v_train, _, _ = forest.residuals_
        trees = forest.model_cate.estimators_[0].estimators_
        depths.extend(tree.get_depth() for tree in trees)
        u_train, v_train = u_train.ravel(), v_train.ravel()
        denom = v_train @ v_train
        if not np.isfinite(denom) or denom <= 1e-12:
            raise InsufficientData("训练折残差变异不足")
        constant[test] = (v_train @ u_train) / denom
        predicted[test] = forest.effect(z[test]).ravel()
        above[test, :2] = z[test] > np.median(z[train], axis=0)
        above[test, 2] = predicted[test] > np.median(forest.effect(z[train]))

    u = y - predict_oof(x.to_numpy(), y, outer, RIDGE, False, settings)
    v = d - predict_oof(x.to_numpy(), d, outer, RIDGE, binary, settings)
    return Validation(predicted, constant, above, u, v, np.asarray(depths))


def forest_groups(
    x: pd.DataFrame, y: np.ndarray, d: np.ndarray, binary: bool, settings: Settings
) -> list[dict]:
    """The standard study always uses the original support requirements."""
    validation = validate_forest(x, y, d, binary, settings)
    return validation.strata(d, binary)
