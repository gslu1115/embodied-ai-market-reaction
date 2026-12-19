"""Cross-check market tables, the raw snapshot and the blind A → B contract."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from check_delivery import check
from corpus import ROOT
from market.contract import (
    CONTROLS,
    FINANCE,
    KEYWORD,
    SEMANTIC,
    keyed,
    read_features,
    read_tables,
)
from market.events import CUTOFF, WINDOWS, EventPanel, replicate, verify_numeric
from market.snapshot import load_json


@dataclass
class AuditedData:
    companies: pd.DataFrame
    features: pd.DataFrame
    panel: EventPanel
    counts: dict
    exclusions: pd.DataFrame
    corrections: pd.DataFrame


def verify_finance(snapshot: Path, tables: pd.DataFrame) -> pd.DataFrame:
    """Audit time, identity, period and the provenance of every manual correction."""
    balance = load_json(snapshot / "balance.json")
    profit = load_json(snapshot / "profit.json")
    sources = load_json(ROOT / "roe_sources.json")
    repairs = []
    for ticker, row in tables.iterrows():
        code = ticker[:6]
        b, p = balance[code], profit[code]
        if not (
            code == b["SECURITY_CODE"] == p["SECURITY_CODE"]
            and b["REPORT_DATE"][:10] == p["REPORTDATE"][:10] == "2026-09-30"
        ):
            raise ValueError("三季报主体或报告期不符")
        dates = [b["NOTICE_DATE"][:10], p["NOTICE_DATE"][:10], (p.get("UPDATE_DATE") or "")[:10]]
        if not all(dates[:2]) or max(dates) != row["财务最近日期"]:
            raise ValueError("财报版本日期有误")
        if max(dates) > CUTOFF:
            if row[FINANCE].notna().any() or row["行业参考"]:
                raise ValueError("使用了截止日后的财务数据")
            continue
        assets = b["TOTAL_ASSETS"]
        expected = {
            "总资产自然对数": np.log(assets) if assets is not None and assets > 0 else None,
            "资产负债率_pct": b["DEBT_ASSET_RATIO"],
            "营收同比_pct": p["YSTZ"],
        }
        if row["行业参考"] != (b["INDUSTRY_NAME"] or ""):
            raise ValueError("行业参考与三季报快照不一致")
        if row["ROE核验链接"]:
            source = sources[code]
            if (
                p["WEIGHTAVG_ROE"] is not None
                or source["published"] != dates[1]
                or source["period"] != p["REPORTDATE"][:10]
                or row["ROE核验链接"] != source["url"]
                or row["加权ROE_pct"] != float(source["ytd_roe_pct"])
            ):
                raise ValueError("ROE 校订与原报告来源不符")
            repairs.append(
                [ticker, None, source["ytd_roe_pct"], source["published"], source["url"]]
            )
        else:
            expected["加权ROE_pct"] = p["WEIGHTAVG_ROE"]
        for name, raw in expected.items():
            value = np.nan if raw is None else raw
            if not np.isclose(value, row[name], rtol=1e-10, atol=1e-8, equal_nan=True):
                raise ValueError(f"{name} 与三季报快照不一致")
    return pd.DataFrame(
        repairs, columns=["代码", "快照ROE_pct", "原文ROE_pct", "披露日", "核验链接"]
    )


def compare_legacy(source: Path, data: pd.DataFrame, repairs: pd.DataFrame) -> dict:
    """No stock-level reporting. Check all old windows, and isolate ROE-only changes."""
    codes = keyed(ROOT / "sample/companies_v1.csv").index
    before = keyed(source / "05_事前变量.csv", codes)
    original = keyed(source / "06_市场反应.csv", codes)
    current = data.loc[codes]
    verify_numeric(
        original[list(WINDOWS)].replace("", float("nan")).astype(float), current, 5.01e-7
    )
    old_controls = before[CONTROLS].replace("", float("nan")).astype(float)
    restored = current[CONTROLS].copy()
    restored.loc[codes.intersection(repairs["代码"]), "加权ROE_pct"] = np.nan
    verify_numeric(old_controls, restored, 1e-8)
    was_valid = before["主表可用"].eq("1")
    changed = set(codes[was_valid.ne(current["主表可用"])])
    if changed - set(repairs["代码"]) or (was_valid & ~current["主表可用"]).any():
        raise ValueError("旧清单可用性发生 ROE 校订以外的变化")
    return {
        "原名单": len(codes),
        "原版可用": int(was_valid.sum()),
        "原名单校订后可用": int(current["主表可用"].sum()),
    }


def audit(snapshot: Path, delivery: Path, legacy: Path | None = None) -> AuditedData:
    check(delivery)
    sample = keyed(ROOT / "sample/companies_v2.csv")
    roster = keyed(delivery / "公司清单.csv", sample.index)
    if not roster["来源主题"].equals(sample["基金主题"]):
        raise ValueError("交接来源与 v2 样本不一致")
    folder = snapshot / "复算输出"
    data = read_tables(folder, roster)
    features = read_features(delivery, data.index, frozen=False)
    baseline = keyed(folder / "04_词频基线.csv", data.index)
    verify_numeric(
        baseline[["每万字符次数", "去空白字符数含页眉"]]
        .astype(float)
        .rename(columns={"每万字符次数": KEYWORD, "去空白字符数含页眉": "报告字符数"}),
        features,
        5.01e-7,
    )
    panel = replicate(snapshot / "行情", data.index)
    verify_numeric(panel.windows, data, 5.01e-7)
    verify_numeric(panel.pre, data, 1e-8)
    if not panel.fields.equals(data["行情字段"]):
        raise ValueError("行情字段与快照不符")
    repairs = verify_finance(snapshot, data)
    valid = (
        panel.fields.eq("qfqday")
        & data["财务最近日期"].le(CUTOFF)
        & data[CONTROLS + ["3日CAR", "5日CAR"]].notna().all(axis=1)
        & data["行业参考"].ne("")
    )
    complete = panel.windows["20日CAR"].notna()
    if (
        not valid.equals(data["主表可用"])
        or not valid.equals(data["排除原因"].eq(""))
        or not complete.equals(data["20日完整"].eq("1"))
    ):
        raise ValueError("样本可用性或长窗口完整标记不符")
    exclusions = data.loc[~valid, ["排除原因", "行情字段", "财务最近日期"]].reset_index()
    counts = {
        "候选": len(data),
        "主表可用": int(valid.sum()),
        "主表且20日完整": int((valid & complete).sum()),
        "复权待核": int(panel.fields.ne("qfqday").sum()),
        "财报逾期": int(data["财务最近日期"].gt(CUTOFF).sum()),
        "ROE校订": len(repairs),
        "排除": exclusions["排除原因"].value_counts().to_dict(),
        "窗口核对项": panel.windows.size,
        "窗口缺失项": int(panel.windows.isna().sum().sum()),
        "连续共同样本": int((valid & features[[KEYWORD, SEMANTIC]].notna().all(axis=1)).sum()),
    }
    if legacy is not None:
        counts.update(compare_legacy(legacy, data, repairs))
    # Keep the outcome data separate from the A handoff until the requested mode is validated.
    return AuditedData(data, features, panel, counts, exclusions, repairs)
