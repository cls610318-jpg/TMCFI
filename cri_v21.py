
# TMCFI 2.1.3 - CRI Engine

import pandas as pd
import numpy as np

VERSION = "2.1.3"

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

WINDOWS = (5, 10, 20)

FACTOR_GROUPS = {
    **{
        g: [
            f"{g}_{kind}_{w}"
            for kind in ("net", "net_change")
            for w in WINDOWS
        ]
        for g in ("foreign", "trust", "dealer")
    },
    "volume": [
        f"volume_ratio_{w}"
        for w in WINDOWS
    ],
    **{
        g: [
            f"{g}_balance_{w}"
            for w in WINDOWS
        ]
        for g in ("margin", "short")
    },
}


def validate_weights(weights):
    if set(weights) != set(DEFAULT_WEIGHTS):
        raise ValueError("Invalid weight groups")

    v = np.array(
        list(weights.values()),
        dtype=float
    )

    if (
        not np.isfinite(v).all()
        or (v < 0).any()
        or not np.isclose(v.sum(), 100)
    ):
        raise ValueError(
            "Weights must be nonnegative and sum to 100"
        )


def _prepare(data):
    d = data.copy()

    d["date"] = pd.to_datetime(
        d["date"], errors="raise"
    )

    if (
        d["date"].isna().any()
        or d["stock_id"].isna().any()
    ):
        raise ValueError("Invalid date or stock ID")

    d["stock_id"] = d["stock_id"].astype(str)

    if d.duplicated(["stock_id", "date"]).any():
        raise ValueError("Duplicate stock dates")

    return d.sort_values(
        ["stock_id", "date"]
    ).reset_index(drop=True)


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

    if (
        set(directions) != set(DEFAULT_DIRECTIONS)
        or any(
            v not in (-1, 1)
            for v in directions.values()
        )
    ):
        raise ValueError("Invalid directions")

    if not 0 < min_coverage <= 1:
        raise ValueError("Invalid minimum coverage")

    if normalized.empty:
        return pd.DataFrame()

    d = _prepare(normalized)

    r = d[
        [
            c for c in (
                "date",
                "stock_id",
                "name",
                "sector",
                "market",
                "adj_close",
                "volume",
            )
            if c in d
        ]
    ].copy()

    numerator = pd.Series(0.0, index=d.index)
    available = numerator.copy()
    valid_groups = pd.Series(0, index=d.index)

    for group, columns in FACTOR_GROUPS.items():

        x = d.reindex(
            columns=columns
        ).apply(
            pd.to_numeric,
            errors="coerce"
        )

        x = x.replace(
            [np.inf, -np.inf],
            np.nan
        ).clip(-3, 3)

        coverage = x.notna().mean(axis=1)

        z = x.mean(axis=1).where(
            coverage >= 0.5
        )

        score = (
            50 + z * directions[group] * 50 / 3
        ).clip(0, 100)

        r[group + "_score"] = score
        r[group + "_coverage"] = coverage

        effective = (
            coverage * float(weights[group])
        ).where(score.notna(), 0)

        numerator += score.fillna(0) * effective
        available += effective
        valid_groups += (effective > 0).astype(int)

    r["valid_groups"] = valid_groups
    r["cri_coverage"] = available / 100

    r["cri"] = (
        numerator / available.replace(0, np.nan)
    ).where(
        r["cri_coverage"] >= min_coverage
    ).round(2)

    g = r.groupby("stock_id", sort=False)

    # CRI moving averages

    for w in (5, 20):
        r[f"cri_{w}ma"] = g["cri"].transform(
            lambda s: s.rolling(
                w, min_periods=w
            ).mean()
        )

    # CRI momentum changes

    for w in (3, 5, 10, 20):
        r[f"cri_change_{w}"] = g["cri"].diff(w)

    # CRI acceleration

    r["cri_acceleration_5"] = (
        r.groupby("stock_id")["cri_change_5"]
        .diff(5)
    )

    # CRI status

    r["cri_status"] = pd.cut(
        r["cri"],
        [-np.inf, 30, 45, 55, 70, np.inf],
        labels=[
            "Very Weak",
            "Weak",
            "Neutral",
            "Strong",
            "Very Strong",
        ],
        right=False,
    ).astype(object).fillna(
        "Insufficient Data"
    )

    # Price and CRI divergence

    for w in (5, 10, 20):

        if "adj_close" in r:

            price = pd.to_numeric(
                r["adj_close"],
                errors="coerce"
            ).replace(
                [np.inf, -np.inf],
                np.nan
            )

            price = price.where(price > 0)

            ret = (
                price
                / price.groupby(r["stock_id"]).shift(w)
                - 1
            )

        else:
            ret = pd.Series(np.nan, index=r.index)

        r[f"price_return_{w}"] = ret

        change = r[f"cri_change_{w}"]

        valid = ret.notna() & change.notna()

        r[f"bullish_divergence_{w}"] = (
            (ret < 0) & (change > 0)
        ).where(valid).astype("boolean")

        r[f"bearish_divergence_{w}"] = (
            (ret > 0) & (change < 0)
        ).where(valid).astype("boolean")

    # CRI moving average crossover

    spread = r["cri_5ma"] - r["cri_20ma"]

    prev = spread.groupby(
        r["stock_id"]
    ).shift(1)

    r["cri_cross_up"] = (
        (spread > 0) & (prev <= 0)
    ).where(
        spread.notna() & prev.notna()
    ).astype("boolean")

    # Daily and weekly confirmation
    # Only use previous calendar weeks.

    w = calculate_weekly(r)

    lookup = w.set_index(
        ["stock_id", "week_end"]
    )["cri_weekly_change"]

    previous_week = (
        r["date"]
        .dt.to_period("W-FRI")
        .dt.end_time
        .dt.normalize()
        - pd.Timedelta(days=7)
    )

    keys = pd.MultiIndex.from_arrays(
        [r["stock_id"], previous_week]
    )

    r["previous_week_cri_change"] = (
        lookup.reindex(keys).to_numpy()
    )

    a = r["cri_change_5"]
    b = r["previous_week_cri_change"]

    r["daily_weekly_bullish"] = (
        (a > 0) & (b > 0)
    ).where(
        a.notna() & b.notna()
    ).astype("boolean")

    return r


def calculate_weekly(daily):

    if daily.empty:
        return pd.DataFrame()

    d = _prepare(daily)

    d["week_end"] = (
        d["date"]
        .dt.to_period("W-FRI")
        .dt.end_time
        .dt.normalize()
    )

    w = d.groupby(
        ["stock_id", "week_end"],
        sort=False
    ).tail(1).copy().reset_index(drop=True)

    w["cri_weekly"] = w["cri"]

    g = w.groupby("stock_id")

    w["cri_weekly_change"] = (
        g["cri_weekly"].diff()
    )

    w["cri_weekly_change"] = (
        w["cri_weekly_change"].where(
            g["week_end"].diff().dt.days == 7
        )
    )

    w["cri_weekly_4ma"] = (
        g["cri_weekly"].transform(
            lambda s: s.rolling(
                4, min_periods=4
            ).mean()
        )
    )

    w["week_may_be_partial"] = (
        w["week_end"] > d["date"].max().normalize()
    )

    return w


def latest_ranking(daily):

    if daily.empty:
        return pd.DataFrame()

    d = _prepare(daily)

    latest = d.groupby(
        "stock_id", sort=False
    ).tail(1).copy()

    valid = d[d["cri"].notna()].copy()

    n = d["stock_id"].nunique()

    counts = valid.groupby(
        "date"
    )["stock_id"].nunique()

    common = counts[counts == n]

    asof = (
        common.index.max()
        if not common.empty
        else pd.NaT
    )

    if pd.notna(asof):

        r = valid[
            valid["date"] == asof
        ].copy()

        r["rank"] = r["cri"].rank(
            method="min",
            ascending=False
        ).astype("Int64")

    else:

        r = latest.copy()

        r["rank"] = pd.Series(
            pd.NA,
            index=r.index,
            dtype="Int64"
        )

    r["ranking_date"] = asof

    r["latest_price_date"] = r["stock_id"].map(
        latest.set_index("stock_id")["date"]
    )

    r["latest_valid_cri_date"] = r["stock_id"].map(
        valid.groupby("stock_id")["date"].max()
    )

    r["stale_data"] = (
        r["date"].lt(d["date"].max())
        | pd.isna(asof)
    )

    r["ranking_age_days"] = (
        (d["date"].max() - r["date"]).dt.days
        if pd.notna(asof)
        else np.nan
    )

    r["ranking_status"] = (
        "Common Date"
        if pd.notna(asof)
        else "No Common Valid Date"
    )

    return r.sort_values(
        ["rank", "stock_id"],
        na_position="last"
    ).reset_index(drop=True)
