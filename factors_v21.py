
# TMCFI 2.1 - Multi Factor Engine

import pandas as pd
import numpy as np

VERSION = "2.1"

WINDOWS = (5, 10, 20)
ZSCORE_WINDOW = 60
MIN_PERIODS = 40

META_COLUMNS = [
    "date",
    "stock_id",
    "name",
    "sector",
    "market",
]


def safe_divide(a, b):

    return (
        a / b.replace(0, np.nan)
    ).replace([np.inf, -np.inf], np.nan)


def rolling_zscore(
    series,
    window=ZSCORE_WINDOW,
    min_periods=MIN_PERIODS,
):

    history = series.shift(1)

    mean = history.rolling(
        window,
        min_periods=min_periods,
    ).mean()

    std = history.rolling(
        window,
        min_periods=min_periods,
    ).std()

    z = safe_divide(series - mean, std)

    return z.clip(-3, 3)


def calculate_stock(data):

    d = data.copy()

    d["date"] = pd.to_datetime(
        d["date"],
        errors="raise",
    )

    d = d.sort_values("date")
    d = d.reset_index(drop=True)

    if d["date"].duplicated().any():
        raise ValueError("Duplicate dates")

    if d["date"].isna().any():
        raise ValueError("Invalid dates")

    required = [
        "adj_close",
        "volume",
    ]

    optional = [
        "foreign_net",
        "trust_net",
        "dealer_net",
        "margin_balance",
        "short_balance",
        "short_borrow_balance",
        "large_holder_pct",
        "active_buy",
        "active_sell",
    ]

    for col in required:

        if col not in d.columns:
            raise ValueError(
                "Missing column: " + col
            )

    for col in required + optional:

        if col in d.columns:
            d[col] = pd.to_numeric(
                d[col],
                errors="coerce",
            )

    if "short_balance" not in d.columns:

        d["short_balance"] = np.nan

    if "short_borrow_balance" in d.columns:

        d["short_balance"] = (
            d["short_balance"].combine_first(
                d["short_borrow_balance"]
            )
        )

    if (
        d["adj_close"].isna().any()
        or (d["adj_close"] <= 0).any()
    ):
        raise ValueError("Invalid prices")

    d.loc[d["volume"] < 0, "volume"] = np.nan

    price = d["adj_close"]
    volume = d["volume"]

    meta = [
        c for c in META_COLUMNS
        if c in d.columns
    ]

    raw = d[meta].copy()
    raw["adj_close"] = price
    raw["volume"] = volume

    factors = {}

    # Price and volume factors

    for w in WINDOWS:

        factors[f"price_return_{w}"] = (
            price.pct_change(
                w,
                fill_method=None,
            )
        )

        avg_volume = volume.shift(1).rolling(
            w,
            min_periods=w,
        ).mean()

        factors[f"volume_ratio_{w}"] = (
            safe_divide(volume, avg_volume) - 1
        )

        # Institutional net buying

        total_volume = volume.rolling(
            w,
            min_periods=w,
        ).sum()

        for col in [
            "foreign_net",
            "trust_net",
            "dealer_net",
        ]:

            if col not in d.columns:
                continue

            total_net = d[col].rolling(
                w,
                min_periods=w,
            ).sum()

            ratio = safe_divide(
                total_net,
                total_volume,
            )

            factors[f"{col}_{w}"] = ratio

            factors[f"{col}_change_{w}"] = (
                ratio.diff(w)
            )

        # Margin and short balances

        for col in [
            "margin_balance",
            "short_balance",
        ]:

            if col not in d.columns:
                continue

            balance = d[col].where(
                d[col] >= 0
            )

            factors[f"{col}_{w}"] = (
                safe_divide(
                    balance,
                    balance.shift(w),
                ) - 1
            )

        # Optional large holder data

        if "large_holder_pct" in d.columns:

            factors[f"large_holder_{w}"] = (
                d["large_holder_pct"].diff(w)
            )

        # Optional active buy and sell

        if {
            "active_buy",
            "active_sell",
        }.issubset(d.columns):

            buy = d["active_buy"].rolling(
                w,
                min_periods=w,
            ).sum()

            sell = d["active_sell"].rolling(
                w,
                min_periods=w,
            ).sum()

            factors[f"active_flow_{w}"] = (
                safe_divide(
                    buy - sell,
                    buy + sell,
                )
            )

    factor_data = pd.DataFrame(
        factors,
        index=d.index,
    )

    factor_data = factor_data.replace(
        [np.inf, -np.inf],
        np.nan,
    )

    raw = pd.concat(
        [raw, factor_data],
        axis=1,
    )

    normalized = raw[
        meta + ["adj_close", "volume"]
    ].copy()

    for col in factor_data.columns:

        normalized[col] = rolling_zscore(
            factor_data[col]
        )

    normalized["valid_factor_count"] = (
        normalized[
            list(factor_data.columns)
        ].notna().sum(axis=1)
    )

    normalized["factor_coverage"] = (
        normalized["valid_factor_count"]
        / len(factor_data.columns)
    )

    return raw, normalized


def calculate_all(history):

    if history.empty:
        return (
            pd.DataFrame(),
            pd.DataFrame(),
            pd.DataFrame(),
        )

    if "stock_id" not in history.columns:
        raise ValueError("Missing stock_id")

    raw_frames = []
    normalized_frames = []
    reports = []

    for stock, data in history.groupby(
        "stock_id",
        sort=False,
    ):

        report = {
            "stock_id": str(stock),
            "rows": len(data),
        }

        try:

            raw, normalized = calculate_stock(
                data
            )

            raw_frames.append(raw)
            normalized_frames.append(
                normalized
            )

            report.update({
                "status": "OK",
                "mean_coverage": round(
                    normalized[
                        "factor_coverage"
                    ].mean() * 100,
                    2,
                ),
                "latest_coverage": round(
                    normalized[
                        "factor_coverage"
                    ].iloc[-1] * 100,
                    2,
                ),
                "latest_valid_factors": int(
                    normalized[
                        "valid_factor_count"
                    ].iloc[-1]
                ),
            })

        except Exception as error:

            report.update({
                "status": "FAILED",
                "error": str(error),
            })

        reports.append(report)

    raw_all = (
        pd.concat(
            raw_frames,
            ignore_index=True,
        )
        if raw_frames
        else pd.DataFrame()
    )

    normalized_all = (
        pd.concat(
            normalized_frames,
            ignore_index=True,
        )
        if normalized_frames
        else pd.DataFrame()
    )

    quality = pd.DataFrame(reports)

    return raw_all, normalized_all, quality

