"""Fold-local selection of the two nuisance regressions, with industry-held-out validation."""

from dataclasses import dataclass
from warnings import catch_warnings, simplefilter

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Lasso, LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from market import dml
from market.inference import InsufficientData

SPARSE = "L1 筛选"
ADAPTIVE = "分别选模"
INNER = 3
# Ridge and Lasso use alpha. Logistic regression uses inverse penalty C.
GRID = {
    "收益": {"L1": (0.03, 0.1, 0.3, 1.0, 3.0), "L2": (1, 10, 30, 100, 300)},
    "组别": {"L1": (0.03, 0.1, 0.3, 1.0, 3.0), "L2": (0.01, 0.03, 0.1, 0.3, 1.0)},
}


@dataclass(frozen=True)
class Candidate:
    family: str
    penalty: float | None = None

    def learner(self, binary: bool, settings: dml.Settings):
        if self.family == dml.FOREST:
            return dml.learner(dml.FOREST, binary, settings)
        if self.family == "L1":
            model = (
                LogisticRegression(
                    C=self.penalty,
                    solver="liblinear",
                    l1_ratio=1,
                    intercept_scaling=100,
                    random_state=settings.seed,
                    max_iter=5000,
                    tol=1e-6,
                )
                if binary
                else Lasso(alpha=self.penalty, max_iter=10000, tol=1e-6)
            )
        elif self.family == "L2":
            model = (
                LogisticRegression(C=self.penalty, max_iter=2000)
                if binary
                else Ridge(alpha=self.penalty)
            )
        else:
            raise ValueError("未知辅助预测模型")
        return make_pipeline(StandardScaler(), model)


def _predict(candidate, x, target, train, held, binary, settings):
    with catch_warnings():
        simplefilter("error", ConvergenceWarning)
        model = candidate.learner(binary, settings)
        model.fit(x[train], target[train])
    values = model.predict_proba(x[held])[:, 1] if binary else model.predict(x[held])
    if not np.isfinite(values).all():
        raise InsufficientData("辅助模型预测不可用")
    return values, model


def select(x, target, inner, task, settings):
    """Each company contributes once to squared loss. Never look at the outer test fold."""
    candidates = [Candidate(name, p) for name, grid in GRID[task].items() for p in grid]
    candidates.append(Candidate(dml.FOREST))
    loss = {}
    for candidate in candidates:
        error = 0.0
        for train, held in inner:
            pred, _ = _predict(candidate, x, target, train, held, task == "组别", settings)
            error += np.sum((target[held] - pred) ** 2)
        loss[candidate] = error / len(target)
    sparse = [m for m in candidates if m.family == "L1"]
    return {
        SPARSE: min(sparse, key=loss.get),
        ADAPTIVE: min(candidates, key=loss.get),
    }, loss


def cross_fit(frame, y, d, industries, outer, settings):
    """Refit each inner winner on its outer training set. Return no firm IDs or labels."""
    x = frame.to_numpy(float)
    predictions = {mode: np.full((2, len(d)), np.nan) for mode in (SPARSE, ADAPTIVE)}
    records = []
    for fold, (train, held) in enumerate(outer, 1):
        if np.intersect1d(industries[train], industries[held]).size:
            raise ValueError("外层训练和验证行业重叠")
        if np.isfinite(predictions[SPARSE][:, held]).any():
            raise ValueError("外层验证公司重复")
        inner = dml.industry_folds(industries[train], INNER, settings.seed + fold)
        if any(np.unique(d[train][idx]).size != 2 for idx, _ in inner):
            raise InsufficientData("内层训练折缺少业务组别")
        for j, (task, target) in enumerate((("收益", y), ("组别", d))):
            winners, losses = select(x[train], target[train], inner, task, settings)
            fitted = {}
            for mode, winner in winners.items():
                if winner not in fitted:
                    fitted[winner] = _predict(winner, x, target, train, held, j == 1, settings)
                pred, model = fitted[winner]
                predictions[mode][j, held] = pred
                nonzero = None
                features = ""
                if winner.family == "L1":
                    mask = np.abs(model[-1].coef_.ravel()) > 1e-9
                    nonzero = int(mask.sum())
                    features = "、".join(frame.columns[mask])
                records.append(
                    {
                        "外折": fold,
                        "任务": task,
                        "方法": mode,
                        "学习器": winner.family,
                        "参数": winner.penalty,
                        "内层均方误差": losses[winner],
                        "非零列数": nonzero,
                        "非零特征": features,
                    }
                )
    if not all(np.isfinite(a).all() for a in predictions.values()):
        raise ValueError("嵌套交叉拟合预测不完整")
    return predictions, records
