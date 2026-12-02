
# TMCFI 2.1 - CRI Engine

import pandas as pd
import numpy as np

VERSION = "2.1"

DEFAULT_WEIGHTS = {
    "foreign": 30,
    "trust": 20,
    "dealer": 10,
    "volume": 15,
    "margin": 15,
    "short": 10,
}

DEFAULT_DIRECTIONS = {
    "foreign": 1,
    "trust": 1,
    "dealer": 1,
    "volume": 1,
    "margin": -1,
    "short": -1,
}

FACTOR_GROUPS = {
    "foreign": [
        "foreign_net_5",
        "foreign_net_10",
        "foreign_net_20",
        "foreign_net_change_5",
        "foreign_net_change_10",
        "foreign_net_change_20",
    ],
    "trust": [
        "trust_net_5",
        "trust_net_10",
        "trust_net_20",
        "trust_net_change_5",
        "trust_net_change_10",
        "trust_net_change_20",
    ],
    "dealer": [
        "dealer_net_5",
        "dealer_net_10",
        "dealer_net_20",
        "dealer_net_change_5",
        "dealer_net_change_10",
        "dealer_net_change_20",
    ],
    "volume": [
        "volume_ratio_5",
        "volume_ratio_10",
        "volume_ratio_20",
    ],
    "margin": [
        "margin_balance_5",
        "margin_balance_10",
        "margin_balance_20",
    ],
    "short": [
        "short_balance_5",
        "short_balance_10",
        "short_balance_20",
    ],
}


def validate_weights(weights):

    if set(weights) != set(FACTOR_GROUPS):
        raise ValueError("Invalid weight groups")

    values = np.array(
        list(weights.values()),
        dtype=float,
    )

    if not np.isfinite(values).all():
        raise ValueError("Invalid weights")

    if (values < 0).any():
        raise ValueError("Negative weights")

    if not np.isclose(values.sum(), 100):
        raise ValueError("Weights must sum to 100")


def calculate_cri(
    normalized,
    weights=None,
    directions=None,
    min_coverage=0.70,
):

    weights = (
        DEFAULT_WEIGHTS.copy()
        if weights is None
        else dict(weights)
    )

    directions = (
        DEFAULT_DIRECTIONS.copy()
        if directions is None
        else dict(directions)
    )

    validate_weights(weights)

    if set(directions) != set(FACTOR_GROUPS):
        raise ValueError("Invalid directions")

    if any(
        v not in (-1, 1)
        for v in directions.values()
    ):
        raise ValueError("Directions must be 1 or -1")

    if not 0 < min_coverage <= 1:
        raise ValueError("Invalid coverage")

    if normalized.empty:
        return pd.DataFrame()

    d = normalized.copy()

    d["date"] = pd.to_datetime(
        d["date"],
        errors="raise",
    )

    d = d.sort_values(
        ["stock_id", "date"]
    ).reset_index(drop=True)

    if d["date"].isna().any():
        raise ValueError("Invalid dates")

    if d.duplicated(
        ["stock_id", "date"]
    ).any():
        raise ValueError("Duplicate stock dates")

    meta = [
        c for c in [
            "date",
            "stock_id",
            "name",
            "sector",
            "market",
            "adj_close",
            "volume",
        ]
        if c in d.columns
    ]

    result = d[meta].copy()

    weighted_sum = pd.Series(
        0.0, index=d.index
    )

    available_weight = pd.Series(
        0.0, index=d.index
    )

    valid_groups = pd.Series(
        0, index=d.index
    )

    for group, columns in FACTOR_GROUPS.items():

        x = d.reindex(
            columns=columns
        ).apply(
            pd.to_numeric,
            errors="coerce",
        )

        x = x.replace(
            [np.inf, -np.inf],
            np.nan,
        ).clip(-3, 3)

        coverage = (
            x.notna().sum(axis=1)
            / len(columns)
        )

        group_z = x.mean(axis=1)

        group_z = group_z.where(
            coverage >= 0.50
        )

        group_z = (
            group_z * directions[group]
        )

        group_score = (
            50 + group_z * (50 / 3)
        ).clip(0, 100)

        result[group + "_score"] = (
            group_score
        )

        result[group + "_coverage"] = (
            coverage
        )

        weight = float(weights[group])

        effective_weight = (
            coverage * weight
        ).where(
            group_score.notna(),
            0.0,
        )

        weighted_sum += (
            group_score.fillna(0)
            * effective_weight
        )

        available_weight += (
            effective_weight
        )

        if weight > 0:
            valid_groups += (
                group_score.notna().astype(int)
            )

    result["cri_coverage"] = (
        available_weight / 100
    )

    result["valid_groups"] = valid_groups

    score = weighted_sum / (
        available_weight.replace(0, np.nan)
    )

    result["cri"] = score.where(
        result["cri_coverage"] >= min_coverage
    ).round(2)

    result["cri_5ma"] = (
        result.groupby("stock_id")["cri"]
        .transform(
            lambda s: s.rolling(
                5, min_periods=5
            ).mean()
        )
    )

    result["cri_20ma"] = (
        result.groupby("stock_id")["cri"]
        .transform(
            lambda s: s.rolling(
                20, min_periods=20
            ).mean()
        )
    )

    result["cri_change_5"] = (
        result.groupby("stock_id")["cri"]
        .diff(5)
    )

    result["cri_change_20"] = (
        result.groupby("stock_id")["cri"]
        .diff(20)
    )

    result["cri_status"] = pd.cut(
        result["cri"],
        bins=[
            -np.inf,
            30,
            45,
            55,
            70,
            np.inf,
        ],
        labels=[
            "Very Weak",
            "Weak",
            "Neutral",
            "Strong",
            "Very Strong",
        ],
        right=False,
    ).astype("object")

    result.loc[
        result["cri"].isna(),
        "cri_status"
    ] = "Insufficient Data"

    return result


def calculate_weekly(daily):

    if daily.empty:
        return pd.DataFrame()

    d = daily.copy()

    d["date"] = pd.to_datetime(
        d["date"]
    )

    d = d.sort_values(
        ["stock_id", "date"]
    )

    d["week_end"] = (
        d["date"]
        .dt.to_period("W-FRI")
        .dt.end_time
        .dt.normalize()
    )

    weekly = (
        d.groupby(
            ["stock_id", "week_end"],
            sort=True,
        )
        .tail(1)
        .copy()
    )

    weekly["cri_weekly"] = (
        weekly["cri"]
    )

    weekly["cri_weekly_change"] = (
        weekly.groupby(
            "stock_id"
        )["cri_weekly"].diff()
    )

    weekly["cri_weekly_4ma"] = (
        weekly.groupby(
            "stock_id"
        )["cri_weekly"]
        .transform(
            lambda s: s.rolling(
                4, min_periods=4
            ).mean()
        )
    )

    return weekly.reset_index(drop=True)


def latest_ranking(daily):

    if daily.empty:
        return pd.DataFrame()

    d = daily.sort_values("date")

    latest = (
        d.groupby("stock_id")
        .tail(1)
        .copy()
    )

    latest["stale_data"] = (
        latest["date"] < d["date"].max()
    )

    latest["rank"] = (
        latest["cri"]
        .where(~latest["stale_data"])
        .rank(
            ascending=False,
            method="min",
        )
    )

    return latest.sort_values(
        ["rank", "stock_id"],
        na_position="last",
    ).reset_index(drop=True)

