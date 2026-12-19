"""Run with python -m tests.simulation_check. Monte Carlo diagnostic, not a significance test."""

import numpy as np
from scipy.special import expit

from market.demo import simulate as synthetic_companies
from market.dml import RIDGE, Settings, fit
from market.relevance import INTERACTION, contrasts


def summarize(estimates):
    values, se, covered = np.array(estimates).T
    return {
        "平均估计": float(values.mean()),
        "平均标准误": float(se.mean()),
        "经验标准差": float(values.std(ddof=1)),
        "覆盖率": float(covered.mean()),
    }


def simulate(binary: bool, repetitions: int = 100, n: int = 400, truth: float = 1.5) -> dict:
    estimates = []
    for i in range(repetitions):
        rng = np.random.default_rng(1900 + i)
        x = rng.normal(size=(n, 6))
        confounder = x[:, 0] - 0.5 * x[:, 1]
        d = rng.binomial(1, expit(confounder)) if binary else confounder + rng.normal(size=n)
        y = truth * d + confounder + 0.3 * x[:, 2] + rng.normal(size=n)
        estimate = fit(x, y, d, binary, RIDGE, Settings(seed=300 + i)).estimate()
        estimates.append([estimate.value, estimate.se, estimate.low <= truth <= estimate.high])
    return summarize(estimates)


def scope_check(repetitions: int = 100):
    """The demo assigns direct scope independently and adds 0.9 pp to its stage slope."""
    estimates = []
    for i in range(repetitions):
        companies, _ = synthetic_companies(1900 + i)
        row = next(
            item
            for item in contrasts(companies)
            if item["比较"] == INTERACTION and item["模型"] == "完整调整"
        )
        estimates.append([row["估计值"], row["标准误"], row["下限"] <= 0.9 <= row["上限"]])
    return summarize(estimates)


if __name__ == "__main__":
    for binary in (False, True):
        print("二元" if binary else "连续", simulate(binary))
    print("范围交互", scope_check())
