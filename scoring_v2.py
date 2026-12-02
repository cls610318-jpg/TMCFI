

import pandas as pd
from factors_v2 import (
    FACTOR_GROUPS,
    calculate_factors,
    normalize_factors,
)

VERSION = "2.0"

DEFAULT_WEIGHTS = {
    "volume": 15,
    "active": 15,
    "institutional": 25,
    "leverage": 15,
    "holders": 10,
    "broker": 10,
    "divergence": 10,
}


def calculate_cri(
    data,
    weights=None,
    min_coverage=0.40,
    window=5,
    lookback=120,
    min_periods=60,
):
    if weights is None:
        weights = DEFAULT_WEIGHTS.copy()

    w = pd.Series(
        weights, dtype=float
    ).reindex(
        list(FACTOR_GROUPS),
        fill_value=0,
    )

    if (
        w.isna().any()
        or w.isin([
            float("inf"),
            float("-inf"),
        ]).any()
        or (w < 0).any()
        or w.sum() <= 0
    ):
        raise ValueError("權重設定無效")

    if not 0 < min_coverage <= 1:
        raise ValueError("覆蓋率設定無效")

    w = w / w.sum()

    raw = calculate_factors(
        data,
        window=window,
    )

    normalized = normalize_factors(
        raw,
        lookback=lookback,
        min_periods=min_periods,
    )

    groups = pd.DataFrame(
        index=normalized.index
    )

    for name, columns in FACTOR_GROUPS.items():
        groups[name] = normalized.reindex(
            columns=columns
        ).mean(axis=1)

    available = groups.notna()

    coverage = available.mul(
        w, axis=1
    ).sum(axis=1)

    numerator = groups.mul(
        w, axis=1
    ).sum(axis=1, min_count=1)

    cri = numerator / coverage.replace(
        0, float("nan")
    )

    cri = cri.where(
        coverage >= min_coverage - 1e-12
    ).clip(0, 100)

    result = pd.DataFrame(
        index=groups.index
    )

    result["CRI"] = cri

    result["coverage_pct"] = (
        coverage * 100
    ).round(2)

    result["CRI_MA5"] = (
        cri.rolling(5).mean()
    )

    result["CRI_MA20"] = (
        cri.rolling(20).mean()
    )

    result["CRI_change_5d"] = (
        cri.diff(5)
    )

    result["market_state"] = "資料不足"

    result.loc[
        cri.notna(),
        "market_state"
    ] = "中性整理"

    result.loc[
        cri < 40,
        "market_state"
    ] = "資金動能偏弱"

    result.loc[
        cri < 25,
        "market_state"
    ] = "資金動能低迷"

    result.loc[
        cri >= 60,
        "market_state"
    ] = "資金動能偏強"

    result.loc[
        cri >= 80,
        "market_state"
    ] = "資金動能強勁"

    return result, groups, raw, normalized


def weekly_summary(result):
    d = result.copy()

    d.index = pd.to_datetime(
        d.index
    )

    d = d.sort_index()

    if d.empty:
        return d

    weekly = d.groupby(
        pd.Grouper(freq="W-FRI")
    ).tail(1).copy()

    weekly.index = (
        weekly.index
        .to_period("W-FRI")
        .end_time
        .normalize()
    )

    weekly["CRI_change_1w"] = (
        weekly["CRI"].diff()
    )

    return weekly
