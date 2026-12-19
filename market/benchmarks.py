"""Compare market-adjusted CAR and buy-and-hold returns on a fixed three-day sample."""

import numpy as np
import pandas as pd

from market import dml
from market.assisted_study import select_stages
from market.contract import BROAD
from market.events import WINDOWS
from market.experiments import Results, compare_dml, compare_linear, describe
from market.samples import (
    GROUPS,
    MAIN,
    PRIMARY,
    SEMANTIC,
    STAGE,
    covariates,
    eligible,
    exposure,
)

INDEX = "沪深 300"
UNIVERSE = "主表等权均值"
BROAD_MEAN = "广义阶段样本"
NO_BUSINESS = "无明确业务组"
PEER_MINIMA = (1, 3, 5, 10)
HOLD = "三日持有收益_pct"
DAILY_SUM = "每日收益合计_pct"
VS_INDEX = "持有收益减沪深300_百分点"
VS_SAMPLE = "持有收益减主表均值_百分点"
VS_BROAD = "持有收益减广义均值_百分点"
CAR = "沪深300口径CAR_百分点"
CENTERED = "主表均值口径CAR_百分点"


def buy_and_hold(daily: pd.DataFrame) -> pd.DataFrame:
    """Compound each company's own percentage returns before averaging across firms."""
    if not np.isfinite(daily.to_numpy()).all() or (daily <= -100).any().any():
        raise ValueError("三日收益无效，不能补零或移动窗口")
    return ((daily / 100 + 1).cumprod(axis=1) - 1) * 100


def aligned_returns(base, excess, market):
    """Reverse the index subtraction using the very same date-aligned return panel."""
    dates = WINDOWS[MAIN]
    if not base.index.is_unique or not excess.index.is_unique or not market.index.is_unique:
        raise ValueError("公司或交易日重复")
    daily = excess.reindex(index=base.index, columns=dates)
    if not np.allclose(daily.sum(axis=1, skipna=False), base[MAIN], atol=5.01e-7, rtol=0):
        raise ValueError("逐日超额收益与三日 CAR 不符")
    index = market.reindex(dates)
    raw = daily.add(index, axis="columns")
    path = buy_and_hold(raw)
    market_path = buy_and_hold(index.to_frame().T).iloc[0]
    return path, market_path, raw.sum(axis=1), float(index.sum())


def summarize_returns(base, main, path, market_path, sums, market_sum):
    """The full eligible sample and the stage subset have distinct denominators."""
    groups = {
        UNIVERSE: base.index,
        NO_BUSINESS: base.index[base[BROAD].eq("0")],
        BROAD_MEAN: main.index,
        GROUPS[0]: main.index[main[STAGE].eq("1")],
        GROUPS[1]: main.index[main[STAGE].isin(["2", "3"])],
    }
    paths = {INDEX: market_path}
    records = [{"范围": INDEX, "公司数": None, HOLD: market_path.iloc[-1], DAILY_SUM: market_sum}]
    for name, codes in groups.items():
        if len(codes) < 2:
            continue
        paths[name] = path.loc[codes].mean()
        records.append(
            {
                "范围": name,
                "公司数": len(codes),
                HOLD: paths[name].iloc[-1],
                DAILY_SUM: sums.loc[codes].mean(),
            }
        )
    means = pd.DataFrame(records).set_index("范围")
    means[VS_INDEX] = means[HOLD] - means.at[INDEX, HOLD]
    means[VS_SAMPLE] = means[HOLD] - means.at[UNIVERSE, HOLD]
    means[VS_BROAD] = means[HOLD] - means.at[BROAD_MEAN, HOLD]
    means[CAR] = means[DAILY_SUM] - market_sum
    means[CENTERED] = means[DAILY_SUM] - means.at[UNIVERSE, DAILY_SUM]
    changes = pd.DataFrame(paths).rename_axis("日期").reset_index()
    return means.reset_index(), changes


def peer_summary(base, main, holding):
    """Exclude self from its sector benchmark, never from the sample-wide reference."""
    sector = base["行业参考"]
    if sector.isna().any() or sector.str.strip().eq("").any():
        raise ValueError("行业缺失，无法构造同行对照")
    groups = holding.loc[base.index].groupby(sector)
    peers = groups.transform("size") - 1
    relative = (groups.transform("sum") - holding) / peers.where(peers > 0)
    records = []
    for minimum in PEER_MINIMA:
        sample = main.loc[peers.loc[main.index].ge(minimum)]
        record = {
            "最少同行数": minimum,
            "样本量": len(sample),
            "行业数": sample["行业参考"].nunique(),
        }
        for name, mask in zip(
            GROUPS, (sample[STAGE].eq("1"), sample[STAGE].isin(["2", "3"])), strict=True
        ):
            members = sample.index[mask]
            record[name + "家数"] = len(members)
            if len(members) >= 2:
                record[name + "收益_pct"] = holding.loc[members].mean()
                record[name + "同行均值_pct"] = relative.loc[members].mean()
                record[name + "相对同行_百分点"] = (
                    record[name + "收益_pct"] - record[name + "同行均值_pct"]
                )
        # Compare the very same companies before and after sector adjustment.
        if min(record[name + "家数"] for name in GROUPS) >= 2:
            record["原始差_百分点"] = (
                record[GROUPS[1] + "收益_pct"] - record[GROUPS[0] + "收益_pct"]
            )
            record["相对同行差_百分点"] = (
                record[GROUPS[1] + "相对同行_百分点"] - record[GROUPS[0] + "相对同行_百分点"]
            )
        records.append(record)
    return pd.DataFrame(records)


def model_checks(base, main, holding, market_hold, settings):
    """A shared benchmark shifts the intercept only. Model sector differences separately."""
    results = Results()
    car = base[MAIN]
    outcomes = {
        CAR: car,
        CENTERED: car - car.mean(),
        VS_INDEX: holding - market_hold,
        VS_SAMPLE: holding - holding.mean(),
    }
    for study, sample in ((PRIMARY, main), (SEMANTIC, eligible(base, SEMANTIC))):
        if len(sample) < 4 or (study == SEMANTIC and sample[study].nunique() < 2):
            results.limits.append({"研究": study, "原因": "样本或特征变化不足"})
            continue
        d = exposure(sample, study)
        x = covariates(sample, study)
        sector = sample["行业参考"]
        design = np.column_stack([x, pd.get_dummies(sector, drop_first=True, dtype=float)])
        for label, values in outcomes.items():
            info = describe(sample, study, label, "基准对照", d)
            y = values.loc[sample.index].to_numpy()
            compare_dml(results, info, y, d, x, settings, dml.RIDGE)
            compare_linear(results, info, y, d, design, "OLS · 行业内", sector.to_numpy())
    return pd.DataFrame(results.models), pd.DataFrame(results.limits)


def benchmark_tables(companies, daily, market_daily, settings):
    base = companies.loc[companies["主表可用"] & companies[MAIN].notna()].sort_index()
    main = select_stages(base, PRIMARY)
    if main[STAGE].eq("1").value_counts().reindex([True, False], fill_value=0).min() < 2:
        raise ValueError("阶段比较每组至少需要两家公司")
    path, index_path, sums, market_sum = aligned_returns(base, daily, market_daily)
    means, changes = summarize_returns(base, main, path, index_path, sums, market_sum)
    holding = path.iloc[:, -1]
    peers = peer_summary(base, main, holding)
    models, limits = model_checks(base, main, holding, index_path.iloc[-1], settings)
    return {
        "三日基准对照": means,
        "持有收益路径_pct": changes,
        "同行对照": peers,
        "模型复核": models,
        "估计限制": limits,
    }
