"""Study definitions for the separately identified AI-assisted release."""

import numpy as np
import pandas as pd

from market import dml, relevance
from market.assisted_labels import ACTIVE, BROAD_STRICT, HUMANOID_STRICT, STAGES, STATUS
from market.contract import BROAD, HUMANOID, INVESTMENT, RELEVANCE, STAGE, STRICT
from market.dml import Settings
from market.experiments import (
    Results,
    compare_dml,
    compare_linear,
    describe,
    event_path,
    run_series,
    run_window,
)
from market.samples import (
    CONTINUOUS,
    DELIVERY,
    DIRECT,
    DYNAMIC,
    MAIN,
    NO_INVESTMENT,
    PRIMARY,
    PROJECT,
    PROJECT_DELIVERY,
    SEMANTIC,
    covariates,
    eligible,
    exposure,
)

MAIN_COMPARISONS = (PRIMARY, DELIVERY, PROJECT, PROJECT_DELIVERY)
PROJECT_STUDIES = (PROJECT, PROJECT_DELIVERY)
STRICT_STUDIES = (DELIVERY, PROJECT_DELIVERY)


def select_stages(companies: pd.DataFrame, study: str) -> pd.DataFrame:
    """Assign a scope-specific exposure. A direct project can lag the firm's other work."""
    if study not in (*MAIN_COMPARISONS, DIRECT, NO_INVESTMENT):
        raise ValueError(f"未知阶段比较 {study}")
    if not companies.index.is_unique or not companies["标注状态"].eq(STATUS).all():
        raise ValueError("只能使用逐公司唯一的 AI 辅助冻结版本")
    stage, strict = (
        (HUMANOID, HUMANOID_STRICT) if study in PROJECT_STUDIES else (BROAD, BROAD_STRICT)
    )
    keep = companies["主表可用"] & companies[MAIN].notna() & companies[stage].isin(ACTIVE)
    if study in STRICT_STUDIES:
        delivered = companies[stage].eq("3") & companies[strict].eq("1")
        keep &= companies[stage].eq("1") | delivered
    elif study == DIRECT:
        keep &= companies[RELEVANCE].eq("1")
    elif study == NO_INVESTMENT:
        keep &= companies[INVESTMENT].eq("0")
    selected = companies.loc[keep].sort_index().copy()
    selected[STAGE] = selected[stage]
    selected[STRICT] = selected[strict]
    return selected


def stage_counts(samples: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Report attrition separately for each comparison. Rows may overlap."""
    rows = []
    for study, main in samples.items():
        stage = main[STAGE]
        group = stage.eq("1")
        balanced = main[DYNAMIC].notna().all(axis=1)
        rows.append(
            {
                "研究": study,
                "分组依据": HUMANOID if study in PROJECT_STUDIES else BROAD,
                "研发组": int(group.sum()),
                "阶段2": int(stage.eq("2").sum()),
                "阶段3": int(stage.eq("3").sum()),
                "处理组": int((~group).sum()),
                "主窗口": len(main),
                "共同样本": int(balanced.sum()),
                "共同研发组": int((balanced & group).sum()),
                "共同处理组": int((balanced & ~group).sum()),
            }
        )
    return pd.DataFrame(rows)


def crosswalk(direct: pd.DataFrame) -> pd.DataFrame:
    """A 3 × 3 table on exactly the same directly involved companies."""
    return pd.DataFrame(
        [
            {
                BROAD: broad,
                HUMANOID: project,
                "公司数": int((direct[BROAD].eq(broad) & direct[HUMANOID].eq(project)).sum()),
            }
            for broad in ACTIVE
            for project in ACTIVE
        ]
    )


def coverage(companies: pd.DataFrame) -> pd.DataFrame:
    usable = companies.loc[companies["主表可用"] & companies[MAIN].notna()]
    rows = []
    for name, frame in (("候选", companies), ("主表", usable)):
        for field in (BROAD, HUMANOID):
            counts = frame[field].value_counts()
            rows.append(
                {
                    "范围": name,
                    "口径": field,
                    "合计": len(frame),
                    **{"阶段" + k: int(counts.get(k, 0)) for k in STAGES},
                }
            )
    return pd.DataFrame(rows)


def follow_up(primary: pd.DataFrame, text: pd.DataFrame, settings: Settings) -> Results:
    """Post-hoc checks. Keep the full text population's SD fixed in the smaller sample."""
    result = Results()
    scale = text[SEMANTIC].std(ddof=1)
    if not np.isfinite(scale) or scale <= 1e-12:
        result.limits.append({"口径": "追加对照", "原因": "语义强度没有可用变异"})
        return result
    for name, frame in ((PRIMARY, primary), (SEMANTIC, text)):
        if len(frame) < 4:
            continue
        x = covariates(frame, name)
        sector = frame["行业参考"]
        sector_terms = pd.get_dummies(sector, drop_first=True, dtype=float)
        design = np.column_stack([x, sector_terms])
        valid = np.isfinite(design).all(axis=1) & sector.ne("").to_numpy()
        if not valid.all() or (name == PRIMARY and frame[STAGE].eq("1").nunique() < 2):
            result.limits.append(
                {"研究": name, "口径": "行业固定效应", "原因": "存在缺失或组别不足"}
            )
            continue
        d = exposure(frame, name)
        info = describe(frame, name, MAIN, "行业固定效应", d)
        compare_linear(
            result, info, frame[MAIN].to_numpy(), d, design, "OLS · 行业内", sector.to_numpy()
        )

    # Same firms and same controls for both coefficients in the joint linear regression.
    sample = primary.loc[primary.index.isin(text.index)]
    sample = sample.loc[np.isfinite(covariates(sample, PRIMARY)).all(axis=1)]
    if (
        len(sample) < 4
        or sample[STAGE].eq("1").value_counts().reindex([True, False], fill_value=0).min() < 2
    ):
        result.limits.append({"口径": "同样本对照", "原因": "共同样本或组别不足"})
        return result
    y = sample[MAIN].to_numpy()
    stage = exposure(sample, PRIMARY)
    score = ((sample[SEMANTIC] - text[SEMANTIC].mean()) / scale).to_numpy()
    base = covariates(sample, PRIMARY)
    designs = (
        ("缩小语义样本", SEMANTIC, score, covariates(sample, SEMANTIC)),
        ("同样本联合调整", SEMANTIC, score, base.assign(验证交付标志=stage)),
        ("同样本联合调整", PRIMARY, stage, base.assign(标准化语义=score)),
    )
    for scope, study, target, controls in designs:
        info = describe(sample, study, MAIN, scope, target)
        if study == SEMANTIC:
            info["原量纲标准差"] = scale
        compare_linear(result, info, y, target, controls.to_numpy(), "OLS · 完整")
        compare_dml(result, info, y, target, controls, settings, dml.RIDGE)
    return result


def estimate(
    companies: pd.DataFrame, daily: pd.DataFrame, settings: Settings
) -> dict[str, pd.DataFrame]:
    """Preserve AI provenance. Standard human-label eligibility is never overridden."""
    if not daily.index.is_unique or not companies.index.sort_values().equals(
        daily.index.sort_values()
    ):
        raise ValueError("公司和日行情清单必须一一对应")
    samples = {
        name: select_stages(companies, name) for name in (*MAIN_COMPARISONS, DIRECT, NO_INVESTMENT)
    }
    if not samples[DIRECT].index.equals(samples[PROJECT].index):
        raise ValueError("仅筛相关性与人形项目主比较的公司名单不一致")

    results = Results()
    additional = {
        "阶段分布": coverage(companies),
        "分组样本": stage_counts(samples),
        "阶段对应": crosswalk(samples[DIRECT]),
    }
    for study, main in samples.items():
        if study in (DIRECT, NO_INVESTMENT):
            run_window(results, main, study, MAIN, "主窗口", settings)
            continue
        common = run_series(results, main, study, settings)
        if study == PRIMARY:
            results.path = event_path(common, daily)
            results.scope_counts = relevance.coverage(main)
            results.scope_contrasts = relevance.contrasts(main)
            if len(main) < 200:
                results.limits.append(
                    {
                        "研究": study,
                        "模型": "常规因果森林",
                        "样本量": len(main),
                        "原因": "少于 200 家。辅助森林的放宽试算单独报告。",
                    }
                )
        if study == PROJECT:
            additional["人形事件路径"] = event_path(common, daily)
    for study in CONTINUOUS:
        run_series(results, eligible(companies, study), study, settings)

    extra = follow_up(samples[PRIMARY], eligible(companies, SEMANTIC), settings)
    additional["追加对照"] = pd.DataFrame(extra.models)
    additional["追加诊断"] = pd.DataFrame(extra.diagnostics)
    results.limits.extend(extra.limits)
    return {**additional, **results.tables()}
