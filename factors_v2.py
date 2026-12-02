import pandas as pd

VERSION = "2.0"

FACTOR_GROUPS = {
    "volume": [
        "volume_pressure",
    ],
    "active": [
        "active_pressure",
    ],
    "institutional": [
        "foreign_flow",
        "foreign_easing",
        "trust_flow",
        "dealer_flow",
    ],
    "leverage": [
        "margin_change",
        "short_change",
        "borrow_change",
    ],
    "holders": [
        "holder_change",
    ],
    "broker": [
        "broker_flow",
    ],
    "divergence": [
        "price_flow_divergence",
    ],
}


def safe_div(a, b):
    return a / b.replace(
        0, float("nan")
    )


def calculate_factors(data, window=5):
    if window < 2:
        raise ValueError(
            "window must be >= 2"
        )

    d = data.copy()

    if "date" in d.columns:
        d["date"] = pd.to_datetime(
            d["date"], errors="raise"
        )
        d = d.set_index("date")
    else:
        d.index = pd.to_datetime(
            d.index, errors="raise"
        )

    d = d.sort_index()

    if d.index.has_duplicates:
        raise ValueError("日期重複")

    if d.index.isna().any():
        raise ValueError("日期無效")

    if "adj_close" not in d:
        raise ValueError("缺少股價")

    def series(name):
        if name not in d:
            return pd.Series(
                float("nan"),
                index=d.index,
                dtype=float,
            )

        return pd.to_numeric(
            d[name], errors="coerce"
        ).replace(
            [float("inf"), float("-inf")],
            float("nan"),
        )

    close = series("adj_close")

    if close.isna().any() or (close <= 0).any():
        raise ValueError("股價無效")

    volume = series("volume")
    volume = volume.where(volume >= 0)

    f = pd.DataFrame(index=d.index)

    daily_return = close.pct_change(
        fill_method=None
    )

    price_return = close.pct_change(
        window, fill_method=None
    )

    vol_sum = volume.rolling(
        window
    ).sum()

    # 1. Volume pressure proxy

    direction = (
        (daily_return > 0).astype(float)
        -
        (daily_return < 0).astype(float)
    ).where(daily_return.notna())

    signed_volume = volume * direction

    f["volume_pressure"] = safe_div(
        signed_volume.rolling(window).sum(),
        vol_sum,
    )

    # 2. Active buy and sell

    buy = series("active_buy")
    sell = series("active_sell")

    buy = buy.where(buy >= 0)
    sell = sell.where(sell >= 0)

    b = buy.rolling(window).sum()
    s = sell.rolling(window).sum()

    f["active_pressure"] = safe_div(
        b - s,
        b + s,
    )

    # 3. Institutional flows

    for source, target in [
        ("foreign_net", "foreign_flow"),
        ("trust_net", "trust_flow"),
        ("dealer_net", "dealer_flow"),
    ]:
        flow = series(source)

        f[target] = safe_div(
            flow.rolling(window).sum(),
            vol_sum,
        )

    f["foreign_easing"] = (
        f["foreign_flow"].diff(window)
    )

    # 4. Margin and short balances

    for source, target in [
        ("margin_balance", "margin_change"),
        ("short_balance", "short_change"),
        ("short_borrow_balance", "borrow_change"),
    ]:
        balance = series(source)
        balance = balance.where(balance >= 0)

        f[target] = -safe_div(
            balance.diff(window),
            balance.shift(window),
        )

    # 5. Large shareholders

    holders = series("large_holder_pct")

    f["holder_change"] = holders.diff(
        window
    )

    # 6. Broker flow

    broker = series("broker_net")

    f["broker_flow"] = safe_div(
        broker.rolling(window).sum(),
        vol_sum,
    )

    # 7. Price and capital divergence

    f["price_flow_divergence"] = (
        f["foreign_flow"] - price_return
    )

    return f.replace(
        [float("inf"), float("-inf")],
        float("nan"),
    )


def normalize_factors(
    factors,
    lookback=120,
    min_periods=60,
):
    if not 2 <= min_periods <= lookback:
        raise ValueError(
            "Invalid normalization window"
        )

    result = pd.DataFrame(
        index=factors.index
    )

    for col in factors.columns:
        x = factors[col]

        history = x.shift(1)

        mean = history.rolling(
            lookback,
            min_periods=min_periods,
        ).mean()

        std = history.rolling(
            lookback,
            min_periods=min_periods,
        ).std()

        z = safe_div(x - mean, std)

        result[col] = (
            50 + z.clip(-3, 3) * (50 / 3)
        ).clip(0, 100)

    return result


def factor_coverage(factors):
    return pd.DataFrame({
        "valid": factors.notna().sum(),
        "missing": factors.isna().sum(),
        "coverage_pct": (
            factors.notna().mean() * 100
        ).round(2),
    })
