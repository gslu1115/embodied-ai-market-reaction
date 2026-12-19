"""Synthetic companies for validating the entire pipeline without unlocking human labels."""

import numpy as np
import pandas as pd
from scipy.special import expit

from market.contract import FINANCE, KEYWORD, RELEVANCE, SEMANTIC, STAGE, STRICT
from market.events import MOMENTUM, POST, VOLATILITY


def simulate(seed: int, n: int = 420) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    sample = pd.DataFrame(index=pd.Index([f"demo-{i:04d}" for i in range(n)], name="代码"))
    size, risk, interest = rng.normal(size=(3, n))
    sample[MOMENTUM] = rng.normal(size=n) * 7
    sample[VOLATILITY] = np.exp(0.25 * risk + 1)
    sample[FINANCE[0]] = size + 22
    sample[FINANCE[1:]] = rng.normal(size=(n, 3)) * 10 + [45, 4, 8]
    sample["主表可用"] = True
    sample["来源主题"] = rng.choice(["主题甲", "主题乙", "主题丙", "主题甲、主题丙"], n)
    sample["行业参考"] = rng.integers(0, 25, n).astype(str)
    sample["报告字符数"] = rng.integers(8000, 42000, n)
    sample[KEYWORD] = rng.poisson(np.exp(interest * 0.5))
    sample[SEMANTIC] = expit(0.7 + 0.5 * interest + rng.normal(size=n) * 0.35)
    advanced = rng.binomial(1, expit(0.4 * size - 0.45 * risk + 0.25 * interest))
    stage = 1 + advanced * (1 + rng.binomial(1, 0.6, n))
    sample[STAGE] = stage.astype(str)
    sample[STRICT] = np.where((stage == 3) & (rng.random(n) > 0.2), "1", "0")
    sample["标注状态"] = "已冻结"
    direct = rng.binomial(1, 0.5, n)
    sample[RELEVANCE] = direct.astype(str)
    # The population contrast is 1.6 pp on average, 0.9 pp larger for direct involvement.
    contrast = 1.6 + 0.65 * size - 0.3 * risk + 0.9 * (direct - 0.5)
    signal = advanced * contrast + 0.6 * size + 0.4 * risk + 0.3 * interest
    daily = rng.normal(0, 1.6, size=(n, 20))
    daily[:, :3] += signal[:, None] * np.array([0.5, 0.32, 0.18])
    daily[:, 3:] += np.sin(np.arange(17) / 2) * 0.16
    sample["公告前5日CAR"] = rng.normal(0, 3.5, n)
    for window, name in [(1, "首日CAR"), (3, "3日CAR"), (5, "5日CAR"), (20, "20日CAR")]:
        sample[name] = daily[:, :window].sum(axis=1)
    sample["第6至20日CAR"] = daily[:, 5:].sum(axis=1)
    return sample, pd.DataFrame(daily, index=sample.index, columns=POST)
