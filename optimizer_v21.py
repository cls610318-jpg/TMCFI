
# TMCFI 2.1 - Parameter Optimizer

import itertools
import math
import pandas as pd
import numpy as np

from backtest_v21 import build_events, evaluate

VERSION = "2.1.5"

DEFAULT_GRID = {
    "before": [20],
    "after": [20],
    "fall": [10],
    "rise": [8],
    "threshold": list(range(40, 91, 5)),
    "lag": list(range(21)),
}

MAX_COMBINATIONS = 5000


def count_combinations(grid=None):

    grid = (
        DEFAULT_GRID
        if grid is None
        else grid
    )

    return math.prod(
        len(values)
        for values in grid.values()
    )


def wilson_lower(success_rate, samples):

    if samples <= 0:
        return np.nan

    if not np.isfinite(success_rate):
        return np.nan

    z = 1.96
    p = float(success_rate)
    n = float(samples)

    denominator = 1 + z * z / n

    center = p + z * z / (2 * n)

    margin = z * math.sqrt(
        p * (1 - p) / n
        + z * z / (4 * n * n)
    )

    return max(
        0.0,
        (center - margin) / denominator
    )


def research_score(row):

    signals = row.get("signals", 0)
    stocks = row.get("stock_count", 0)

    if (
        signals < 30
        or stocks < 5
        or row.get("sample_status") != "Research Ready"
    ):
        return np.nan

    if row.get("trade_samples", 0) < 30:
        return np.nan

    lift = row.get("lift", np.nan)

    trade_return = row.get(
        "mean_trade_return",
        np.nan,
    )

    lower = row.get(
        "wilson_lower",
        np.nan,
    )

    baseline = row.get(
        "baseline",
        np.nan,
    )

    values = [
        lift,
        trade_return,
        lower,
        baseline,
    ]

    if not np.isfinite(values).all():
        return np.nan

    sample_weight = min(
        signals / 100,
        1.0,
    )

    stock_weight = min(
        stocks / 10,
        1.0,
    )

    score = (
        0.40 * lift
        + 0.35 * trade_return
        + 0.25 * (lower - baseline)
    )

    reliability = (
        sample_weight * stock_weight
    )

    if score >= 0:
        score *= reliability
    else:
        score /= reliability

    return round(score * 100, 4)


def optimize(
    daily,
    grid=None,
    train_start="2020-01-01",
    train_end="2023-12-31",
    cooldown=20,
    cost=0.6,
    max_combinations=MAX_COMBINATIONS,
    progress=None,
):

    settings = {
        key: list(values)
        for key, values in DEFAULT_GRID.items()
    }

    if grid is not None:

        unknown = set(grid) - set(settings)

        if unknown:
            raise ValueError(
                "Unknown grid parameters"
            )

        for key, values in grid.items():

            settings[key] = list(
                dict.fromkeys(values)
            )

    if any(
        not values
        for values in settings.values()
    ):
        raise ValueError("Empty grid")

    total = count_combinations(settings)

    if total > max_combinations:
        raise ValueError(
            f"Too many combinations: {total}"
        )

    if daily.empty:
        return pd.DataFrame()

    start = pd.Timestamp(train_start)
    end = pd.Timestamp(train_end)

    if start > end:
        raise ValueError("Invalid training dates")

    d = daily.copy()

    d["date"] = pd.to_datetime(
        d["date"],
        errors="raise",
    )

    # Exclude all data after training cutoff.

    d = d[d["date"] <= end].copy()

    if d.empty:
        return pd.DataFrame()

    rows = []
    completed = 0

    event_grid = itertools.product(
        settings["before"],
        settings["after"],
        settings["fall"],
        settings["rise"],
    )

    for before, after, fall, rise in event_grid:

        events = build_events(
            d,
            before=before,
            after=after,
            fall=fall,
            rise=rise,
            cooldown=cooldown,
            cost=cost,
            start=train_start,
        )

        if not events.empty:

            # Require all outcomes and trades
            # to finish inside training period.

            events = events[
                (events["date"] >= start)
                & (events["date"] <= end)
                & (events["outcome_date"] <= end)
                & (events["exit_date"] <= end)
                & events["trade_return"].notna()
            ].copy()

        for threshold, lag in itertools.product(
            settings["threshold"],
            settings["lag"],
        ):

            row = evaluate(
                events,
                threshold=threshold,
                lag=lag,
                full=False,
            )

            row.update({
                "before": before,
                "after": after,
                "fall": fall,
                "rise": rise,
                "cooldown": cooldown,
                "cost": cost,
                "train_start": train_start,
                "train_end": train_end,
            })

            row["wilson_lower"] = wilson_lower(
                row["success_rate"],
                row["signals"],
            )

            row["research_score"] = (
                research_score(row)
            )

            row["eligible"] = bool(
                row["sample_status"] == "Research Ready"
                and row["signals"] >= 30
                and row["stock_count"] >= 5
                and row["trade_samples"] >= 30
                and np.isfinite(
                    row["research_score"]
                )
            )

            rows.append(row)

            completed += 1

            if progress is not None:
                progress(completed, total)

    result = pd.DataFrame(rows)

    if result.empty:
        return result

    result = result.sort_values(
        [
            "eligible",
            "research_score",
            "signals",
            "stock_count",
        ],
        ascending=[
            False,
            False,
            False,
            False,
        ],
        na_position="last",
    ).reset_index(drop=True)

    result["rank"] = np.nan

    mask = result["eligible"]

    result.loc[mask, "rank"] = (
        np.arange(1, mask.sum() + 1)
    )

    return result


def select_candidates(
    results,
    top_n=10,
    min_signals=30,
    min_stocks=5,
):

    if results.empty:
        return pd.DataFrame()

    candidates = results[
        results["eligible"]
        & (results["signals"] >= min_signals)
        & (results["stock_count"] >= min_stocks)
        & (results["lift"] > 0)
        & (results["mean_trade_return"] > 0)
        & (results["research_score"] > 0)
    ].copy()

    return candidates.sort_values(
        "research_score",
        ascending=False,
    ).head(top_n).reset_index(drop=True)


def parameter_heatmap(
    results,
    metric="research_score",
    before=20,
    after=20,
    fall=10,
    rise=8,
):

    if results.empty:
        return pd.DataFrame()

    d = results[
        (results["before"] == before)
        & (results["after"] == after)
        & (results["fall"] == fall)
        & (results["rise"] == rise)
    ].copy()

    if d.empty:
        return pd.DataFrame()

    if metric not in d.columns:
        raise ValueError("Unknown metric")

    return d.pivot_table(
        index="lag",
        columns="threshold",
        values=metric,
        aggfunc="first",
    ).sort_index()



def validate_candidates_full(daily, candidates):
    if candidates.empty:
        return candidates.copy()

    d = daily.copy()
    d["date"] = pd.to_datetime(d["date"], errors="raise")
    rows = []

    for _, c in candidates.iterrows():
        start = pd.Timestamp(c["train_start"])
        end = pd.Timestamp(c["train_end"])

        events = build_events(
            d[d["date"] <= end],
            before=int(c["before"]),
            after=int(c["after"]),
            fall=float(c["fall"]),
            rise=float(c["rise"]),
            cooldown=int(c["cooldown"]),
            cost=float(c["cost"]),
            start=start,
        )

        if not events.empty:
            events = events[
                (events["date"] >= start)
                & (events["date"] <= end)
                & (events["outcome_date"] <= end)
                & (events["exit_date"] <= end)
                & events["trade_return"].notna()
            ].copy()

        r = evaluate(
            events,
            threshold=float(c["threshold"]),
            lag=int(c["lag"]),
            full=True,
        )

        row = c.to_dict()
        row.update(r)
        row["statistics_mode"] = "full"
        rows.append(row)

    return pd.DataFrame(rows)


def optimize_full_pipeline(daily, top_n=10, **kwargs):
    if top_n < 1:
        raise ValueError("top_n must be positive")

    results = optimize(daily, **kwargs)

    candidates = select_candidates(
        results,
        top_n=top_n,
    )

    full_candidates = validate_candidates_full(
        daily,
        candidates,
    )

    return results, full_candidates
