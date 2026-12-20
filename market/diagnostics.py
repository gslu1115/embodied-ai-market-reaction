"""Repeated out-of-fold checks of the two predictions used by the broad-stage DML."""

from dataclasses import replace

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, r2_score, roc_auc_score, root_mean_squared_error

from market import dml, samples
from market.assisted_labels import VERSION
from market.assisted_study import select_stages
from market.contract import KEYWORD, TRADING

RUNS = "辅助预测逐次"
SUMMARY = "辅助预测汇总"
BASELINE = "训练折均值"
FULL = "完整"
SCOPE = {"版本": VERSION, "研究": samples.PRIMARY, "窗口": samples.MAIN}
METRICS = {"收益RMSE": "百分点", "收益R2": "原值", "Brier": "原值", "组别AUC": "原值"}
FIT_ERRORS = (ValueError, FloatingPointError, np.linalg.LinAlgError, RuntimeError)


def designs(x: pd.DataFrame) -> dict[tuple[str, str], np.ndarray | None]:
    """Remove columns only. Constant controls may already have been dropped by covariates."""
    full = x.to_numpy(float)
    trading = x.columns.isin(TRADING)
    return {
        (BASELINE, "常数"): None,
        (dml.RIDGE, FULL): full,
        (dml.FOREST, FULL): full,
        (dml.RIDGE, "仅交易"): full[:, trading],
        (dml.RIDGE, "去交易"): full[:, ~trading],
        (dml.RIDGE, "去词频"): full[:, x.columns != KEYWORD],
    }


def training_means(target: np.ndarray, splits: list) -> np.ndarray:
    """Each held-out firm receives the mean of its own training fold only."""
    predicted = np.full(len(target), np.nan)
    for train, held_out in splits:
        if np.intersect1d(train, held_out).size or np.isfinite(predicted[held_out]).any():
            raise ValueError("训练折与留出公司重复，或同一公司被重复预测")
        predicted[held_out] = target[train].mean()
    if not np.isfinite(predicted).all():
        raise ValueError("训练折均值预测不完整")
    return predicted


def score(
    x: np.ndarray | None,
    y: np.ndarray,
    d: np.ndarray,
    splits: list,
    kind: str,
    settings: dml.Settings,
) -> dict:
    """Score pooled predictions, never average fold-specific R² or AUC values."""
    if x is None:
        fitted = training_means(y, splits)
        probability = training_means(d, splits)
    else:
        if not x.shape[1]:
            raise ValueError("此设定没有可用特征")
        fitted = dml.predict_oof(x, y, splits, kind, False, settings)
        probability = dml.predict_oof(x, d, splits, kind, True, settings)
    varying = np.ptp(y) > 0
    return {
        "收益RMSE": root_mean_squared_error(y, fitted),
        "收益R2": r2_score(y, fitted) if varying else np.nan,
        "Brier": brier_score_loss(d, probability),
        # Fold proportions can differ by rounding but cannot rank firms within a fold.
        "组别AUC": roc_auc_score(d, probability) if x is not None else np.nan,
        "限制": "" if varying else "三日 CAR 无变异，收益 R² 不可用",
    }


def repeat(companies: pd.DataFrame, settings: dml.Settings, repeats: int) -> pd.DataFrame:
    """Match the original primary sample, then share a single split across all six fits."""
    if repeats < 1 or settings.seed + repeats - 1 > np.iinfo(np.uint32).max:
        raise ValueError("重复次数须为正，连续种子不能超过 4294967295")
    sample = select_stages(companies, samples.PRIMARY)
    x = samples.covariates(sample, samples.PRIMARY)
    complete = np.isfinite(x).all(axis=1)
    if not complete.all():
        sample = sample.loc[complete]
        x = samples.covariates(sample, samples.PRIMARY)
    variants = designs(x)
    y = sample[samples.MAIN].to_numpy(float)
    d = samples.exposure(sample, samples.PRIMARY)
    sizes = {"样本量": len(d), "研发组数": int((d == 0).sum()), "验证交付组数": int(d.sum())}
    rows = []
    for seed in range(settings.seed, settings.seed + repeats):
        current = replace(settings, seed=seed)
        split_error = "未生成有效分折"
        try:
            splits = dml.folds(d, True, current)
        except FIT_ERRORS as error:
            splits = []
            split_error = str(error) or type(error).__name__
        for (kind, spec), design in variants.items():
            row = {
                **SCOPE,
                "种子": seed,
                "折数": len(splits),
                "模型": kind,
                "设定": spec,
                **sizes,
                **dict.fromkeys(METRICS, np.nan),
            }
            if not splits:
                row["限制"] = split_error
            else:
                try:
                    row.update(score(design, y, d, splits, kind, current))
                except FIT_ERRORS as error:
                    row["限制"] = str(error) or type(error).__name__
            rows.append(row)
    return pd.DataFrame(rows)


def summarize(runs: pd.DataFrame) -> pd.DataFrame:
    """Keep missing settings visible, including the deliberately undefined baseline AUC."""
    rows = []
    for (kind, spec), group in runs.groupby(["模型", "设定"], sort=False):
        for metric, unit in METRICS.items():
            values = group[metric].dropna()
            reason = ""
            if kind == BASELINE and metric == "组别AUC":
                reason = "训练折比例不作组别排序"
            elif len(values) < len(group):
                reason = f"{len(group) - len(values)} 次不可用，见逐次表"
            low, median, high = values.quantile([0.25, 0.5, 0.75])
            rows.append(
                {
                    **SCOPE,
                    "模型": kind,
                    "设定": spec,
                    "指标": metric,
                    "单位": unit,
                    "有效次数": len(values),
                    "中位数": median,
                    "P25": low,
                    "P75": high,
                    "限制": reason,
                }
            )
    return pd.DataFrame(rows)
