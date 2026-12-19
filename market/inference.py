"""Estimate a scalar slope with heteroskedastic or industry-clustered uncertainty."""

from dataclasses import dataclass

import numpy as np
import statsmodels.api as sm
from scipy import stats


@dataclass(frozen=True)
class Estimate:
    value: float
    se: float
    low: float
    high: float
    p: float
    variance: str

    def record(self):
        return {
            "估计值": self.value,
            "标准误": self.se,
            "下限": self.low,
            "上限": self.high,
            "p值": self.p,
            "区间口径": self.variance,
        }


def interval(value: float, se: float, variance: str, df: int | None = None) -> Estimate:
    if not np.isfinite([value, se]).all() or se <= 0:
        raise InsufficientData("标准误不可估计")
    distribution = stats.norm if df is None else stats.t(df)
    width = float(distribution.ppf(0.975)) * se
    return Estimate(
        float(value),
        float(se),
        value - width,
        value + width,
        float(2 * distribution.sf(abs(value / se))),
        variance,
    )


class InsufficientData(ValueError):
    """A pre-specified support or identification condition failed; report the reason."""


def linear(
    y: np.ndarray, d: np.ndarray, x: np.ndarray | None = None, clusters: np.ndarray | None = None
) -> Estimate:
    """A binary unadjusted slope is the difference between the two group means."""
    z = np.ones((len(y), 1))
    if x is not None:
        # The column space (not a particular dummy coefficient) is the control.
        # Orthogonalizing handles redundant ETF indicators and small subgroups.
        u, s, _ = np.linalg.svd(np.column_stack([z, x]), full_matrices=False)
        z = u[:, s > s.max() * max(x.shape) * np.finfo(float).eps]
    design = np.column_stack([d, z])
    if len(y) <= design.shape[1] + 1 or np.linalg.matrix_rank(design) < design.shape[1]:
        raise InsufficientData("自由度不足或目标变量被控制项完全解释")
    model = sm.OLS(y, design, hasconst=True)
    if clusters is None:
        if (np.linalg.qr(design)[0] ** 2).sum(axis=1).max() >= 1 - 1e-10:
            raise InsufficientData("存在完全杠杆点，HC3 区间不可估计")
        result = model.fit(cov_type="HC3")
        return interval(result.params[0], result.bse[0], "HC3", int(result.df_resid))
    groups = len(np.unique(clusters))
    if groups < 10:
        raise InsufficientData("有效行业簇少于 10")
    fit = model.fit(cov_type="cluster", cov_kwds={"groups": clusters, "use_correction": True})
    return interval(fit.params[0], fit.bse[0], f"行业聚类 G={groups}", groups - 1)


def partial_slope(u: np.ndarray, v: np.ndarray, clusters: np.ndarray | None = None) -> Estimate:
    """Pooled PLR score v*(u - theta*v), u=Y-l(X), v=D-m(X), no intercept."""
    norm = v @ v
    if not np.isfinite(norm) or norm <= 1e-12:
        raise InsufficientData("残差变异不足")
    value = (v @ u) / norm
    influence = v * (u - value * v) / norm
    if clusters is None:
        return interval(value, np.linalg.norm(influence), "正交得分")
    _, group = np.unique(clusters, return_inverse=True)
    sums = np.bincount(group, weights=influence)
    g = len(sums)
    if g < 10:
        raise InsufficientData("有效行业簇少于 10")
    return interval(value, np.linalg.norm(sums) * np.sqrt(g / (g - 1)), f"行业聚类 G={g}", g - 1)
