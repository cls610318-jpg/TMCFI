import pandas as pd
from scoring_v2 import calculate_cri

VERSION = "2.0"


def run_backtest(
    data,
    weights=None,
    before=20,
    after=20,
    fall=10,
    rise=8,
    thresholds=(50, 60, 70, 80),
    max_lag=20,
    test_start="2025-01-01",
    min_coverage=0.40,
    non_overlap=True,
):
    if before < 1 or after < 1:
        raise ValueError("交易日設定無效")

    if not 0 < fall < 100 or rise <= 0:
        raise ValueError("漲跌幅設定無效")

    if max_lag < 1:
        raise ValueError("領先日設定無效")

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

    close = pd.to_numeric(
        d["adj_close"], errors="raise"
    )

    if (
        close.isna().any()
        or (close <= 0).any()
        or close.isin(
            [float("inf"), float("-inf")]
        ).any()
    ):
        raise ValueError("股價無效")

    cri, groups, raw, normalized = (
        calculate_cri(
            d,
            weights=weights,
            min_coverage=min_coverage,
        )
    )

    past = close / close.shift(before) - 1

    future = (
        close.shift(-after) / close - 1
    )

    dates = pd.Series(
        d.index, index=d.index
    )

    outcome_date = dates.shift(-after)

    eligible = (
        (past <= -fall / 100)
        & (
            d.index
            >= pd.Timestamp("2020-01-01")
        )
    )

    events = pd.DataFrame({
        "adj_close": close,
        "past_return": past,
        "future_return": future,
        "outcome_date": outcome_date,
        "CRI": cri["CRI"],
        "coverage_pct": cri["coverage_pct"],
    })

    events["status"] = "pending"

    events.loc[
        future.notna(), "status"
    ] = "failure"

    events.loc[
        future >= rise / 100, "status"
    ] = "success"

    events = events.loc[eligible].copy()

    # Separate development and test data

    split = pd.Timestamp(test_start)

    events["period"] = "excluded"

    events.loc[
        events["outcome_date"] < split,
        "period"
    ] = "development"

    events.loc[
        events.index >= split,
        "period"
    ] = "test"

    # Reduce overlapping forward windows

    events["selected"] = True

    if non_overlap:
        events["selected"] = False

        positions = pd.Series(
            range(len(d)), index=d.index
        )

        for period in [
            "development", "test"
        ]:
            last = -after

            subset = events.loc[
                events["period"] == period
            ]

            for date in subset.index:
                pos = positions.loc[date]

                if pos - last >= after:
                    events.loc[
                        date, "selected"
                    ] = True

                    last = pos

    rows = []

    # Test CRI thresholds and leading days

    for lag in range(1, max_lag + 1):

        signal = cri["CRI"].shift(lag)

        aligned = signal.reindex(
            events.index
        )

        for period in [
            "development", "test"
        ]:

            valid = (
                events["selected"]
                & (events["period"] == period)
                & (
                    events["status"]
                    != "pending"
                )
                & aligned.notna()
            )

            base = events.loc[valid]

            baseline = (
                base["status"] == "success"
            ).mean()

            for threshold in thresholds:

                hit = (
                    valid
                    & (aligned >= threshold)
                )

                sample = events.loc[hit]

                success = (
                    sample["status"] == "success"
                )

                count = len(sample)

                rate = (
                    success.mean()
                    if count
                    else float("nan")
                )

                rows.append({
                    "period": period,
                    "lag": lag,
                    "threshold": threshold,
                    "samples": len(base),
                    "signals": count,
                    "successes": int(
                        success.sum()
                    ),
                    "baseline": baseline,
                    "success_rate": rate,
                    "lift": rate - baseline,
                    "avg_future_return": (
                        sample[
                            "future_return"
                        ].mean()
                    ),
                    "sample_warning": (
                        "樣本偏少"
                        if count < 30
                        else "仍需統計驗證"
                    ),
                })

    report = pd.DataFrame(rows)

    return events, report, cri


def compare_periods(report):
    keys = ["lag", "threshold"]

    development = report.loc[
        report["period"] == "development"
    ].drop(columns="period")

    test = report.loc[
        report["period"] == "test"
    ].drop(columns="period")

    result = development.merge(
        test,
        on=keys,
        suffixes=("_dev", "_test"),
        how="inner",
    )

    result["rate_change"] = (
        result["success_rate_test"]
        - result["success_rate_dev"]
    )

    return result.sort_values(
        "lift_dev",
        ascending=False,
        na_position="last",
  )
