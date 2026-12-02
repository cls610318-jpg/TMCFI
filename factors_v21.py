
# TMCFI 2.1.5 - Multi Factor Engine

import pandas as pd
import numpy as np

VERSION = "2.1.5"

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

CORE_INPUTS = [
    "volume",
    "foreign_net",
    "trust_net",
    "dealer_net",
    "margin_balance",
    "short_balance",
]

CORE_FACTORS = (
    [
        f"{g}_{kind}_{w}"
        for g in ("foreign", "trust", "dealer")
        for kind in ("net", "net_change")
        for w in WINDOWS
    ]
    + [
        f"volume_ratio_{w}"
        for w in WINDOWS
    ]
    + [
        f"{g}_balance_{w}"
        for g in ("margin", "short")
        for w in WINDOWS
    ]
)

PRICE_FACTORS = [
    f"price_return_{w}"
    for w in WINDOWS
]


def safe_divide(a, b):

    return (
        a / b.replace(0, np.nan)
    ).replace(
        [np.inf, -np.inf],
        np.nan,
    )


def rolling_zscore(
    series,
    window=ZSCORE_WINDOW,
    min_periods=MIN_PERIODS,
):

    series = pd.to_numeric(
        series,
        errors="coerce",
    ).replace(
        [np.inf, -np.inf],
        np.nan,
    )

    history = series.shift(1)

    rolling = history.rolling(
        window,
        min_periods=min_periods,
    )

    mean = rolling.mean()
    std = rolling.std()

    z = safe_divide(
        series - mean,
        std,
    )

    constant = (
        std.eq(0)
        & series.notna()
        & mean.notna()
        & series.eq(mean)
    )

    z = z.mask(constant, 0.0)

    return z.clip(-3, 3)


def calculate_stock(data):

    d = data.copy()

    if "date" not in d.columns:
        raise ValueError("Missing date")

    d["date"] = pd.to_datetime(
        d["date"],
        errors="raise",
    ).dt.normalize()

    d = d.sort_values(
        "date"
    ).reset_index(drop=True)

    if d["date"].isna().any():
        raise ValueError("Invalid dates")

    if d["date"].duplicated().any():
        raise ValueError("Duplicate dates")

    if (
        "stock_id" in d.columns
        and d["stock_id"].nunique() > 1
    ):
        raise ValueError("Multiple stocks")

    for col in ["adj_close", "volume"]:

        if col not in d.columns:
            raise ValueError(
                "Missing column: " + col
            )

    optional = [
        "short_borrow_balance",
        "large_holder_pct",
        "active_buy",
        "active_sell",
    ]

    for col in CORE_INPUTS:

        if col not in d.columns:
            d[col] = np.nan

    for col in (
        ["adj_close"]
        + CORE_INPUTS
        + optional
    ):

        if col in d.columns:

            d[col] = pd.to_numeric(
                d[col],
                errors="coerce",
            ).replace(
                [np.inf, -np.inf],
                np.nan,
            )

    if (
        d["adj_close"].isna().any()
        or (d["adj_close"] <= 0).any()
    ):
        raise ValueError("Invalid prices")

    for col in [
        "volume",
        "margin_balance",
        "short_balance",
        "short_borrow_balance",
        "active_buy",
        "active_sell",
    ]:

        if col in d.columns:
            d.loc[d[col] < 0, col] = np.nan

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

    for w in WINDOWS:

        factors[f"price_return_{w}"] = (
            price.pct_change(
                w,
                fill_method=None,
            )
        )

        avg_volume = (
            volume.shift(1)
            .rolling(w, min_periods=w)
            .mean()
        )

        factors[f"volume_ratio_{w}"] = (
            safe_divide(
                volume,
                avg_volume,
            ) - 1
        )

        total_volume = volume.rolling(
            w,
            min_periods=w,
        ).sum()

        for col in [
            "foreign_net",
            "trust_net",
            "dealer_net",
        ]:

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

        for col in [
            "margin_balance",
            "short_balance",
        ]:

            balance = d[col]

            previous = balance.shift(w)

            change = (
                safe_divide(
                    balance,
                    previous,
                ) - 1
            )

            both_zero = (
                balance.eq(0)
                & previous.eq(0)
            )

            change = change.mask(
                both_zero,
                0.0,
            )

            factors[f"{col}_{w}"] = change

        # Borrowed shares remain independent.

        if "short_borrow_balance" in d:

            balance = d["short_borrow_balance"]

            previous = balance.shift(w)

            change = (
                safe_divide(
                    balance,
                    previous,
                ) - 1
            )

            factors[f"short_borrow_{w}"] = (
                change.mask(
                    balance.eq(0)
                    & previous.eq(0),
                    0.0,
                )
            )

        if "large_holder_pct" in d:

            factors[f"large_holder_{w}"] = (
                d["large_holder_pct"].diff(w)
            )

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
    ).replace(
        [np.inf, -np.inf],
        np.nan,
    )

    raw = pd.concat(
        [raw, factor_data],
        axis=1,
    )

    z_data = pd.DataFrame({
        col: rolling_zscore(
            factor_data[col]
        )
        for col in factor_data.columns
    }, index=d.index)

    normalized = pd.concat(
        [
            raw[
                meta + ["adj_close", "volume"]
            ],
            z_data,
        ],
        axis=1,
    )

    core_valid = normalized[
        CORE_FACTORS
    ].notna()

    normalized["valid_factor_count"] = (
        core_valid.sum(axis=1)
    )

    normalized["factor_coverage"] = (
        normalized["valid_factor_count"]
        / len(CORE_FACTORS)
    )

    normalized["core_factor_count"] = (
        len(CORE_FACTORS)
    )

    normalized["core_factor_coverage"] = (
        normalized["factor_coverage"]
    )

    normalized["price_factor_coverage"] = (
        normalized[
            PRICE_FACTORS
        ].notna().mean(axis=1)
    )

    normalized["all_factor_coverage"] = (
        z_data.notna().mean(axis=1)
    )

    normalized["raw_input_coverage"] = (
        d[CORE_INPUTS].notna().mean(axis=1)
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

    if history["stock_id"].isna().any():
        raise ValueError("Invalid stock ID")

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
            "version": VERSION,
            "expected_core_factors": len(
                CORE_FACTORS
            ),
        }

        try:

            raw, normalized = calculate_stock(
                data
            )

            raw_frames.append(raw)

            normalized_frames.append(
                normalized
            )

            latest = normalized.iloc[-1]

            report.update({

                "status": (
                    "OK"
                    if latest["factor_coverage"] == 1
                    else "PARTIAL"
                    if latest["factor_coverage"] > 0
                    else "INSUFFICIENT"
                ),

                "mean_coverage": round(
                    normalized[
                        "factor_coverage"
                    ].mean() * 100,
                    2,
                ),

                "latest_coverage": round(
                    latest["factor_coverage"] * 100,
                    2,
                ),

                "latest_valid_factors": int(
                    latest["valid_factor_count"]
                ),

                "latest_raw_input_coverage": round(
                    latest["raw_input_coverage"] * 100,
                    2,
                ),

                "first_date": str(
                    normalized["date"].min()
                )[:10],

                "last_date": str(
                    normalized["date"].max()
                )[:10],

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


# END OF TMCFI FACTOR ENGINE V2.1.5

