"""Cross-fitted nuisance regressions for partially linear (PLR) estimation."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import brier_score_loss, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from market.inference import InsufficientData, partial_slope

RIDGE = "正则化"
FOREST = "随机森林"
LEARNERS = (RIDGE, FOREST)


@dataclass(frozen=True)
class Settings:
    seed: int = 20261117
    folds: int = 5
    trees: int = 200

    def __post_init__(self):
        if self.folds < 2 or self.trees < 1 or self.seed < 0:
            raise ValueError("折数、树数或随机种子设置无效")


def learner(kind: str, classification: bool, settings: Settings):
    if kind == RIDGE:
        estimator = LogisticRegression(C=0.1, max_iter=2000) if classification else Ridge(alpha=10)
        return make_pipeline(StandardScaler(), estimator)
    if kind == FOREST:
        cls = RandomForestClassifier if classification else RandomForestRegressor
        return cls(
            n_estimators=settings.trees,
            min_samples_leaf=5,
            max_features=0.7,
            n_jobs=1,
            random_state=settings.seed,
        )
    raise ValueError(f"未知学习器 {kind}")


def folds(d: np.ndarray, binary: bool, settings: Settings):
    """Outcome and exposure use identical splits. A company is a single observation."""
    if len(d) < 60:
        raise InsufficientData("可用公司不足 60 家")
    k = min(settings.folds, len(d) // 10)
    if binary:
        minority = min((d == 0).sum(), (d == 1).sum())
        if minority < 15:
            raise InsufficientData("较小组不足 15 家")
        k = min(k, minority // 4)
        splitter = StratifiedKFold(n_splits=k, shuffle=True, random_state=settings.seed)
    else:
        splitter = KFold(n_splits=k, shuffle=True, random_state=settings.seed)
    return list(splitter.split(d, d))


def predict_oof(
    x: np.ndarray,
    target: np.ndarray,
    splits: list,
    kind: str,
    classification: bool,
    settings: Settings,
) -> np.ndarray:
    predictions = np.full(len(target), np.nan)
    for train, test in splits:
        if np.intersect1d(train, test).size or np.isfinite(predictions[test]).any():
            raise ValueError("折间公司重复")
        if classification and (
            len(np.unique(target[train])) != 2 or len(np.unique(target[test])) != 2
        ):
            raise InsufficientData("训练折或验证折缺少组别")
        model = learner(kind, classification, settings)
        model.fit(x[train], target[train])
        if classification:
            predictions[test] = model.predict_proba(x[test])[:, 1]
        else:
            predictions[test] = model.predict(x[test])
    if not np.isfinite(predictions).all():
        raise ValueError("样本外预测不完整")
    return predictions


def overlap(x: np.ndarray, d: np.ndarray, p: np.ndarray) -> dict:
    """Overlap weights are used for balance diagnostics only, never to refit PLR."""
    weights = np.where(d == 1, 1 - p, p)
    scale = x.std(axis=0, ddof=1)
    scale = np.where(scale > 1e-12, scale, 1)
    means, weighted, ess = [], [], []
    for level in (0, 1):
        z, w = x[d == level], weights[d == level]
        means.append(z.mean(axis=0))
        weighted.append(
            np.average(z, axis=0, weights=w) if w.sum() > 0 else np.full(x.shape[1], np.nan)
        )
        ess.append(float(w.sum() ** 2 / (w @ w)) if w.sum() > 0 else 0.0)
    return {
        "Brier": brier_score_loss(d, p),
        "倾向P05": np.quantile(p, 0.05),
        "倾向P95": np.quantile(p, 0.95),
        "极端占比": np.mean((p < 0.05) | (p > 0.95)),
        "研发有效样本": ess[0],
        "验证有效样本": ess[1],
        "最大标准差异": np.max(abs(means[1] - means[0]) / scale),
        "加权后最大标准差异": np.max(abs(weighted[1] - weighted[0]) / scale),
    }


@dataclass
class CrossFit:
    u: np.ndarray
    v: np.ndarray
    predicted_d: np.ndarray
    diagnostics: dict
    warning: str

    def estimate(self, clusters=None):
        if self.warning:
            raise InsufficientData(self.warning)
        return partial_slope(self.u, self.v, clusters)


def fit(
    x: np.ndarray, y: np.ndarray, d: np.ndarray, binary: bool, kind: str, settings: Settings
) -> CrossFit:
    if not all(np.isfinite(a).all() for a in (x, y, d)):
        raise ValueError("交叉拟合输入存在缺失或无穷值")
    if x.shape[1] == 0 or np.var(d) <= 1e-12:
        raise InsufficientData("控制变量或目标变量没有有效变异")
    split = folds(d, binary, settings)
    l_hat = predict_oof(x, y, split, kind, False, settings)
    m_hat = predict_oof(x, d, split, kind, binary, settings)
    residual = d - m_hat
    diagnostics = {
        "折数": len(split),
        "收益RMSE": root_mean_squared_error(y, l_hat),
        "收益R2": r2_score(y, l_hat),
        "暴露RMSE": root_mean_squared_error(d, m_hat),
        "暴露R2": r2_score(d, m_hat),
        "残差均方": np.mean(residual**2),
    }
    warning = ""
    if binary:
        diagnostics.update(overlap(x, d, m_hat))
        if (
            diagnostics["极端占比"] > 0.2
            or min(diagnostics["研发有效样本"], diagnostics["验证有效样本"]) < 10
            or m_hat[d == 1].min() > m_hat[d == 0].max()
            or m_hat[d == 0].min() > m_hat[d == 1].max()
        ):
            warning = "两组倾向重叠不足"
    elif np.mean(residual**2) < 0.01:
        warning = "连续特征剩余变异过低"
    return CrossFit(y - l_hat, residual, m_hat, diagnostics, warning)


def calibration(d: np.ndarray, p: np.ndarray) -> list[dict]:
    """Fixed bins show support and empirical rates without releasing OOF rows."""
    bins = pd.cut(p, bins=np.linspace(0, 1, 11), include_lowest=True, labels=False)
    return [
        {
            "下界": i / 10,
            "上界": (i + 1) / 10,
            "研发组": int(((d == 0) & (bins == i)).sum()),
            "验证交付组": int(((d == 1) & (bins == i)).sum()),
            "平均概率": p[bins == i].mean() if (bins == i).any() else None,
            "实际比例": d[bins == i].mean() if (bins == i).any() else None,
        }
        for i in range(10)
    ]
