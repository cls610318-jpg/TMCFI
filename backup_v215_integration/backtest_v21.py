
# TMCFI 2.1 - Cross Stock Backtest

import pandas as pd
import numpy as np
import statistics_v215 as stats

VERSION = "2.1.5"

DEFAULT_PARAMS = {
    "before": 20,
    "after": 20,
    "fall": 10,
    "rise": 8,
    "threshold": 60,
    "lag": 5,
    "cooldown": 20,
    "cost": 0.6,
}


def build_events(
    daily,
    before=20,
    after=20,
    fall=10,
    rise=8,
    cooldown=20,
    cost=0.6,
    start="2020-01-01",
):

    if min(before, after) < 1:
        raise ValueError("Invalid window")

    if not 0 < fall < 100 or rise <= 0:
        raise ValueError("Invalid return target")

    if cooldown < 0 or not 0 <= cost < 100:
        raise ValueError("Invalid parameters")

    if daily.empty:
        return pd.DataFrame()

    d = daily.copy()

    d["date"] = pd.to_datetime(
        d["date"],
        errors="raise",
    )

    if d["date"].isna().any():
        raise ValueError("Invalid dates")

    if d.duplicated(
        ["stock_id", "date"]
    ).any():
        raise ValueError("Duplicate stock dates")

    frames = []

    for stock, g in d.groupby("stock_id"):

        g = g.sort_values("date")
        g = g.reset_index(drop=True)

        c = pd.to_numeric(
            g["adj_close"],
            errors="coerce",
        )

        if (
            c.isna().any()
            or (c <= 0).any()
            or not np.isfinite(c).all()
        ):
            raise ValueError(
                f"Invalid prices: {stock}"
            )

        past = c / c.shift(before) - 1

        future = (
            c.shift(-after) / c - 1
        )

        # Next session close entry proxy

        entry = c.shift(-1)

        exit_price = c.shift(
            -(after + 1)
        )

        trade_return = (
            exit_price / entry
        ) * (1 - cost / 100) - 1

        eligible = (
            (past <= -fall / 100)
            & (
                g["date"]
                >= pd.Timestamp(start)
            )
        )

        selected = []
        last = -1000000

        gap = max(
            cooldown,
            after + 1,
        )

        for i in np.flatnonzero(
            eligible.to_numpy()
        ):

            if i - last >= gap:

                selected.append(i)
                last = i

        if not selected:
            continue

        e = g.iloc[selected].copy()

        e["past_return"] = (
            past.loc[selected]
        )

        e["future_return"] = (
            future.loc[selected]
        )

        e["trade_return"] = (
            trade_return.loc[selected]
        )

        e["entry_date"] = (
            g["date"].shift(-1)
            .loc[selected]
        )

        e["outcome_date"] = (
            g["date"].shift(-after)
            .loc[selected]
        )

        e["exit_date"] = (
            g["date"].shift(-(after + 1))
            .loc[selected]
        )

        e["success"] = (
            e["future_return"] >= rise / 100
        ).where(
            e["future_return"].notna()
        )

        e["status"] = np.select(
            [
                e["future_return"].isna(),
                e["future_return"] >= rise / 100,
            ],
            [
                "pending",
                "success",
            ],
            default="failure",
        )

        e["event_id"] = (
            e["stock_id"].astype(str)
            + "_"
            + e["date"].dt.strftime("%Y%m%d")
        )

        # Store historical CRI for each lag

        for lag in range(21):

            e[f"cri_lag_{lag}"] = (
                g["cri"].shift(lag)
                .loc[selected]
            )

            e[f"signal_date_{lag}"] = (
                g["date"].shift(lag)
                .loc[selected]
            )

        frames.append(e)

    if not frames:
        return pd.DataFrame()

    return pd.concat(
        frames,
        ignore_index=True,
    ).sort_values(
        ["date", "stock_id"]
    ).reset_index(drop=True)


def evaluate(
    events,
    threshold=60,
    lag=5,
):

    if not 0 <= lag <= 20:
        raise ValueError("Invalid lag")

    if not 0 <= threshold <= 100:
        raise ValueError("Invalid threshold")

    result = {
        "lag": lag,
        "threshold": threshold,
        "total_events": len(events),
        "samples": 0,
        "signals": 0,
        "baseline": np.nan,
        "success_rate": np.nan,
        "lift": np.nan,
        "mean_future_return": np.nan,
        "mean_trade_return": np.nan,
        "trade_win_rate": np.nan,
        "profit_factor": np.nan,
        "stock_count": 0,
        "trade_samples": 0,
        "sample_status": "Insufficient",
    }

    result.update(stats.return_statistics([]))
    result.update(dict.fromkeys(["stock_ci_low","stock_ci_high","month_ci_low","month_ci_high"], np.nan))

    if events.empty:
        return result

    col = f"cri_lag_{lag}"

    valid = events[
        events["future_return"].notna()
        & events[col].notna()
    ].copy()

    signals = valid[
        valid[col] >= threshold
    ].copy()

    result["samples"] = len(valid)
    result["signals"] = len(signals)

    if not valid.empty:

        result["baseline"] = float(
            valid["success"].mean()
        )

    if signals.empty:
        return result

    result["success_rate"] = float(
        signals["success"].mean()
    )

    result["lift"] = (
        result["success_rate"]
        - result["baseline"]
    )

    result["mean_future_return"] = (
        signals["future_return"].mean()
    )

    result["stock_count"] = (
        signals["stock_id"].nunique()
    )

    result.update(stats.return_statistics(signals["trade_return"]))
    result["trade_win_rate"] /= 100
    result["win_ci_low"] /= 100
    result["win_ci_high"] /= 100
    result["stock_ci_low"], result["stock_ci_high"] = stats.cluster_bootstrap_mean(signals["trade_return"], signals["stock_id"])
    result["month_ci_low"], result["month_ci_high"] = stats.cluster_bootstrap_mean(signals["trade_return"], pd.to_datetime(signals["date"]).dt.to_period("M"))
    returns = (
        signals["trade_return"].dropna()
    )

    result["trade_samples"] = len(returns)

    if not returns.empty:

        result["mean_trade_return"] = (
            returns.mean()
        )

        result["trade_win_rate"] = (
            (returns > 0).mean()
        )

        gains = returns[
            returns > 0
        ].sum()

        losses = -returns[
            returns < 0
        ].sum()

        if losses > 0:

            result["profit_factor"] = (
                gains / losses
            )

        elif gains > 0:

            result["profit_factor"] = np.inf

    if (
        len(signals) >= 100
        and result["stock_count"] >= 10
    ):

        result["sample_status"] = (
            "Research Ready"
        )

    elif (
        len(signals) >= 30
        and result["stock_count"] >= 5
    ):

        result["sample_status"] = (
            "Preliminary"
        )

    result["sample_status"] = stats.sample_quality(result["samples"], result["signals"], result["stock_count"], pd.to_datetime(signals["date"]).dt.to_period("M").nunique())
    return result


def evaluate_by_stock(
    events,
    threshold=60,
    lag=5,
):

    if events.empty:
        return pd.DataFrame()

    rows = []

    for stock, g in events.groupby(
        "stock_id"
    ):

        row = evaluate(
            g,
            threshold,
            lag,
        )

        row["stock_id"] = stock

        if "name" in g.columns:
            row["name"] = g["name"].iloc[0]

        if "sector" in g.columns:
            row["sector"] = g["sector"].iloc[0]

        rows.append(row)

    return pd.DataFrame(rows)


def evaluate_by_sector(
    events,
    threshold=60,
    lag=5,
):

    if events.empty:
        return pd.DataFrame()

    if "sector" not in events.columns:
        return pd.DataFrame()

    rows = []

    for sector, g in events.groupby(
        "sector"
    ):

        row = evaluate(
            g,
            threshold,
            lag,
        )

        row["sector"] = sector

        rows.append(row)

    return pd.DataFrame(rows)


def run_backtest(
    daily,
    before=20,
    after=20,
    fall=10,
    rise=8,
    threshold=60,
    lag=5,
    cooldown=20,
    cost=0.6,
    start="2020-01-01",
):

    events = build_events(
        daily,
        before=before,
        after=after,
        fall=fall,
        rise=rise,
        cooldown=cooldown,
        cost=cost,
        start=start,
    )

    summary = pd.DataFrame([
        evaluate(
            events,
            threshold,
            lag,
        )
    ])

    by_stock = evaluate_by_stock(
        events,
        threshold,
        lag,
    )

    by_sector = evaluate_by_sector(
        events,
        threshold,
        lag,
    )

    return (
        events,
        summary,
        by_stock,
        by_sector,
    )

