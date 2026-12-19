"""Compare honest forests with constant slopes on separately checked auxiliary inputs."""

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from handoff import GROUP
from market import dml
from market.contract import BROAD, INVESTMENT, KEYWORD, SEMANTIC, keyed, numeric
from market.events import verify_numeric
from market.heterogeneity import OUTER_FOLDS, STRATA, validate_forest
from market.inference import InsufficientData
from market.samples import MAIN, PRIMARY, covariates, eligible, exposure

FULL = "广义阶段主比较"
RESTRICTED = "剔除战略投资"
INTENSITY = "BGE 语义强度"
DEPTH_CHECK = "广义追加五折"
AUX_FIELDS = (
    "代码,简称,关键词频率,BGE语义强度,主表可用,广义阶段,广义分组,广义严格交付,"
    "人形机器人相关性,人形阶段,人形分组,人形严格交付,以战略投资布局,广义来源,"
    "标注状态,数据集,报告字符数,人形机器人次数,具身智能次数,进展同句数,有效段数"
).split(",")


@dataclass
class Population:
    name: str
    binary: bool
    x: pd.DataFrame
    y: np.ndarray
    d: np.ndarray
    outer_folds: int = OUTER_FOLDS

    def counts(self) -> dict:
        info = {
            "分析": self.name,
            "公司数": len(self.y),
            "控制项数": self.x.shape[1],
            "外层折数": self.outer_folds,
        }
        if self.binary:
            info.update({"研发组": int((self.d == 0).sum()), "验证交付组": int(self.d.sum())})
        return info


def populations(checked, path) -> list[Population]:
    """Use v03 business stages only here. Never alter status or create formal label columns."""
    companies = checked.companies
    aux = keyed(path, companies.index, AUX_FIELDS)
    if not aux["标注状态"].eq("待复核").all():
        raise ValueError("专项试算只接收待复核的 v03 辅助表")
    if not aux["主表可用"].equals(companies["主表可用"].astype(int).astype(str)):
        raise ValueError("v03 主表标志与本地核验结果不一致")
    if not aux["数据集"].equals(checked.features["数据集"]):
        raise ValueError("v03 数据集划分不一致")
    if not aux[BROAD].isin(["0", "1", "2", "3", "U"]).all() or not aux[BROAD].map(GROUP).equals(
        aux["广义分组"]
    ):
        raise ValueError("广义分组或阶段无效")
    if not aux[INVESTMENT].isin(["0", "1"]).all():
        raise ValueError("战略投资标志无效")
    fields = [KEYWORD, SEMANTIC, "报告字符数"]
    numeric(aux, fields)
    verify_numeric(checked.features[[KEYWORD, "报告字符数"]], aux, 0)
    verify_numeric(checked.features[[SEMANTIC]], aux, 1.01e-6)
    joined = companies.join(aux[[*fields, BROAD, INVESTMENT]], validate="one_to_one")
    return comparison_populations(joined)


def comparison_populations(joined: pd.DataFrame) -> list[Population]:
    """Share the same four experiments across v03 and v04-ai without relabeling either."""
    if not joined.index.is_unique:
        raise ValueError("森林试算要求公司代码唯一")
    joined = joined.sort_index()
    broad = joined.loc[
        joined["主表可用"] & joined[MAIN].notna() & joined[BROAD].isin(["1", "2", "3"])
    ]
    no_investment = broad.loc[broad[INVESTMENT].eq("0")]
    samples = [(FULL, broad), (RESTRICTED, no_investment), (INTENSITY, eligible(joined, SEMANTIC))]
    result = []
    for name, sample in samples:
        binary = name != INTENSITY
        x = covariates(sample, PRIMARY if binary else SEMANTIC)
        if not np.isfinite(x.to_numpy()).all():
            raise ValueError(f"{name}存在不完整控制项，请核验样本")
        d = sample[BROAD].isin(["2", "3"]).to_numpy(float) if binary else exposure(sample, SEMANTIC)
        result.append(Population(name, binary, x, sample[MAIN].to_numpy(float), d))
    # Follow-up diagnostic only. Keep the original two-fold comparison first.
    return [*result, replace(result[0], name=DEPTH_CHECK, outer_folds=5)]


def one_split(sample: Population, settings: dml.Settings) -> tuple[dict, list[dict]]:
    """Retain weak-support or failed attempts in the denominator. Never replace a seed."""
    info = {"分析": sample.name, "种子": settings.seed, "外层折数": sample.outer_folds}
    score = dict(info)
    try:
        check = dml.fit(sample.x.to_numpy(), sample.y, sample.d, sample.binary, dml.RIDGE, settings)
        score.update(check.diagnostics)
        estimate = check.estimate()
        score.update({"DML估计": estimate.value, "DML下限": estimate.low, "DML上限": estimate.high})
        validation = validate_forest(
            sample.x,
            sample.y,
            sample.d,
            sample.binary,
            settings,
            auxiliary_stage=sample.binary,
            outer_folds=sample.outer_folds,
        )
        score.update(validation.losses())
        score.update(validation.complexity())
        groups = validation.strata(sample.d, sample.binary)
    except InsufficientData as exc:
        return {**score, "限制": str(exc)}, []
    return {**score, "限制": ""}, [{**info, **group} for group in groups]


def repeat(
    samples: list[Population], settings: dml.Settings, repeats: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if repeats < 1 or settings.seed + repeats - 1 >= 2**32:
        raise ValueError("请使用正的重复次数和有效的随机种子范围")
    scores, strata = [], []
    for sample in samples:
        print("开始试算", sample.counts(), flush=True)
        for i in range(repeats):
            score, groups = one_split(sample, replace(settings, seed=settings.seed + i))
            scores.append(score)
            strata.extend(groups)
            if (i + 1) % 10 == 0 or i + 1 == repeats:
                print(f"{sample.name}  {i + 1}/{repeats}", flush=True)
    return pd.DataFrame(scores), pd.DataFrame(strata)


def performance_summary(sample: Population, part: pd.DataFrame) -> dict:
    valid = part.loc[part["限制"].eq("")]
    info = {**sample.counts(), "尝试次数": len(part), "有效次数": len(valid)}
    if not valid.empty:
        change = valid["相对改善_pct"]
        base = valid["基准损失"].mean()
        forest = valid["森林损失"].mean()
        info.update(
            {
                "优于基准次数": int(change.gt(0).sum()),
                "首轮改善_pct": part.iloc[0]["相对改善_pct"],
                "平均损失改善_pct": 100 * (1 - forest / base),
                "改善P10_pct": change.quantile(0.10),
                "改善中位数_pct": change.median(),
                "改善P90_pct": change.quantile(0.90),
                "平均基准损失": base,
                "平均森林损失": forest,
                "DML估计中位数": valid["DML估计"].median(),
            }
        )
    return info


def paired_gaps(name: str, dimension: str, seed: int, sub: pd.DataFrame):
    """Subtract slopes within the same split before taking any quantiles."""
    wide = sub.pivot(index="种子", columns="分层", values="估计值")
    if not {"高", "低"} <= set(wide.columns):
        return None, None
    wide = wide.dropna(subset=["高", "低"])
    gap = wide["高"] - wide["低"]
    if gap.empty:
        return None, None
    summary = {
        "分析": name,
        "维度": dimension,
        "有效配对": len(gap),
        "低层中位数": wide["低"].median(),
        "高层中位数": wide["高"].median(),
        "差值P10": gap.quantile(0.1),
        "差值中位数": gap.median(),
        "差值P90": gap.quantile(0.9),
        "高层更大次数": int(gap.gt(0).sum()),
    }
    if seed not in gap.index:
        return summary, None
    # Conditional on the split. The two strata contain disjoint companies.
    # This rough interval ignores partition learning and cross-company dependence.
    pair = sub.loc[sub["种子"].eq(seed)].set_index("分层")
    width = 1.96 * np.hypot(pair.loc["低", "标准误"], pair.loc["高", "标准误"])
    first = {
        "分析": name,
        "维度": dimension,
        "种子": seed,
        "低层公司数": pair.loc["低", "样本量"],
        "高层公司数": pair.loc["高", "样本量"],
        "估计值": gap.loc[seed],
        "下限": gap.loc[seed] - width,
        "上限": gap.loc[seed] + width,
    }
    return summary, first


def tree_summary(scores: pd.DataFrame) -> pd.DataFrame:
    if "树数" not in scores:
        return pd.DataFrame()
    valid = scores.loc[scores["限制"].eq("")]
    depth_table = valid.groupby(["分析", "外层折数"], as_index=False, sort=False).agg(
        树数=("树数", "sum"),
        根节点未分裂=("根节点未分裂", "sum"),
        深度为一=("深度为一", "sum"),
        深度至少二=("深度至少二", "sum"),
        最大深度=("最大深度", "max"),
    )
    depth_table["深度至少二占比_pct"] = 100 * depth_table["深度至少二"] / depth_table["树数"]
    return depth_table


def summarize(samples: list[Population], scores: pd.DataFrame, strata: pd.DataFrame) -> dict:
    """Do not pool p-values or treat overlapping splits as independent samples."""
    overview, gaps, first = [], [], []
    for sample in samples:
        part = scores.loc[scores["分析"].eq(sample.name)]
        overview.append(performance_summary(sample, part))
        if strata.empty or "估计值" not in strata:
            continue
        seed = int(part.iloc[0]["种子"])
        for dimension in STRATA:
            mask = strata["分析"].eq(sample.name) & strata["维度"].eq(dimension)
            summary, pair = paired_gaps(sample.name, dimension, seed, strata.loc[mask])
            if summary is not None:
                gaps.append(summary)
            if pair is not None:
                first.append(pair)
    return {
        "样本外比较": pd.DataFrame(overview),
        "树深度": tree_summary(scores),
        "分层稳定性": pd.DataFrame(gaps),
        "首轮高低层差值": pd.DataFrame(first),
        "各次分折": scores,
        "各次分层": strata,
    }
