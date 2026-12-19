"""Independent, calendar-aligned replication of the event and pre-event windows."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

CUTOFF = "2026-11-09"
BASE = "2026-11-16"
EVENT = "2026-11-17"
# The index has no exchange holiday in this particular interval. Do not generalize
# this check to another event without supplying its exchange trading calendar.
CALENDAR = pd.bdate_range("2026-10-12", "2026-12-14").strftime("%Y-%m-%d")
PRE = CALENDAR[:21]
POST = CALENDAR[26:]
WINDOWS = {
    "公告前5日CAR": CALENDAR[21:26],
    "首日CAR": POST[:1],
    "3日CAR": POST[:3],
    "5日CAR": POST[:5],
    "20日CAR": POST,
    "第6至20日CAR": POST[5:],
}
MOMENTUM = "前20日收益率_pct"
VOLATILITY = "前20日日波动率_pct"


@dataclass
class EventPanel:
    daily: pd.DataFrame
    windows: pd.DataFrame
    pre: pd.DataFrame
    fields: pd.Series
    market_daily: pd.Series


def read_prices(path: Path) -> tuple[pd.Series, str]:
    data = pd.read_csv(path, index_col="date", encoding="utf-8-sig", dtype={"date": str})
    if data.empty or data.index.has_duplicates or data.index.hasnans:
        raise ValueError(f"{path.name} 日期缺失或重复")
    if data.field.nunique(dropna=False) != 1 or data.field.iloc[0] not in {"day", "qfqday"}:
        raise ValueError(f"{path.name} 行情字段不明确")
    valid = (
        data.volume.gt(0) & data.close.gt(0) & np.isfinite(data.close) & np.isfinite(data.volume)
    )
    # Reindex before differencing. A trading halt invalidates both adjacent returns.
    return data.close.where(valid).reindex(CALENDAR), data.field.iloc[0]


def compute_panel(prices: pd.DataFrame, index: pd.Series, fields: pd.Series) -> EventPanel:
    """Rows are trading dates and columns are tickers. All returns are in percentage points."""
    market = index.reindex(CALENDAR)
    if market.isna().any() or not np.isfinite(market).all() or market.le(0).any():
        raise ValueError("基准交易日不完整，不能移动事件窗口")
    close = prices.reindex(CALENDAR)
    returns = close.pct_change(fill_method=None)
    index_returns = market.pct_change(fill_method=None)
    excess = returns.sub(index_returns, axis=0) * 100
    windows = pd.DataFrame(
        {name: excess.loc[dates].sum(min_count=len(dates)) for name, dates in WINDOWS.items()}
    )
    history = close.loc[PRE]
    controls = pd.DataFrame(
        {
            MOMENTUM: 100 * (history.iloc[-1] / history.iloc[0] - 1),
            VOLATILITY: 100 * returns.loc[PRE[1:]].std(ddof=1, skipna=False),
        }
    )
    controls.loc[history.isna().any()] = np.nan
    return EventPanel(excess.loc[POST].T, windows, controls, fields, index_returns.loc[POST] * 100)


def replicate(directory: Path, codes: pd.Index) -> EventPanel:
    index, _ = read_prices(directory / "000300.csv")
    prices, fields = {}, {}
    for ticker in codes:
        prices[ticker], fields[ticker] = read_prices(directory / f"{ticker[:6]}.csv")
    return compute_panel(pd.DataFrame(prices), index, pd.Series(fields))


def verify_numeric(reference: pd.DataFrame, actual: pd.DataFrame, tolerance: float) -> None:
    """Compare both numbers and missingness without printing individual returns."""
    if not reference.index.equals(actual.index):
        raise ValueError("两表代码或顺序不一致")
    for name in reference:
        a, b = reference[name].to_numpy(float), actual[name].to_numpy(float)
        ok = np.isclose(a, b, rtol=1e-10, atol=tolerance, equal_nan=True)
        if not ok.all():
            raise ValueError(f"{name} 独立复算有 {(~ok).sum()} 处不符")
