
# TMCFI 2.1 - Walk Forward Validation

import pandas as pd
import numpy as np

from optimizer_v21 import (
    optimize,
    select_candidates,
)

from backtest_v21 import (
    build_events,
    evaluate,
    evaluate_by_stock,
    evaluate_by_sector,
)

VERSION = "2.1"

DEFAULT_FOLDS = [
    {
        "fold": 1,
        "train_start": "2020-01-01",
        "train_end": "2023-12-31",
        "test_start": "2024-01-01",
        "test_end": "2024-12-31",
    },
    {
        "fold": 2,
        "train_start": "2020-01-01",
        "train_end": "2024-12-31",
        "test_start": "2025-01-01",
        "test_end": "2025-12-31",
    },
    {
        "fold": 3,
        "train_start": "2020-01-01",
        "train_end": "2025-12-31",
        "test_start": "2026-01-01",
        "test_end": "2026-12-31",
    },
]


def validate_fold(fold):

    dates = [
        pd.Timestamp(fold[key])
        for key in [
            "train_start",
            "train_end",
            "test_start",
            "test_end",
        ]
    ]

    if not (
        dates[0] <= dates[1]
        < dates[2] <= dates[3]
    ):
        raise ValueError(
            "Invalid validation dates"
        )


def walk_forward(
    daily,
    grid=None,
    folds=None,
    cooldown=20,
    cost=0.6,
    progress=None,
):

    folds = (
        DEFAULT_FOLDS
        if folds is None
        else folds
    )

    if daily.empty:
        return (
            pd.DataFrame(),
            pd.DataFrame(),
            pd.DataFrame(),
        )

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
        raise ValueError(
            "Duplicate stock dates"
        )

    d = d.sort_values(
        ["stock_id", "date"]
    ).reset_index(drop=True)

    folds = sorted(
        folds,
        key=lambda f: f["test_start"],
    )

    previous_end = None

    for fold in folds:

        validate_fold(fold)

        test_start = pd.Timestamp(
            fold["test_start"]
        )

        if (
            previous_end is not None
            and test_start <= previous_end
        ):
            raise ValueError(
                "Overlapping test periods"
            )

        previous_end = pd.Timestamp(
            fold["test_end"]
        )

    reports = []
    all_events = []
    all_candidates = []

    latest_date = d["date"].max()

    for index, fold in enumerate(folds):

        report = dict(fold)

        test_start = pd.Timestamp(
            fold["test_start"]
        )

        test_end = min(
            pd.Timestamp(fold["test_end"]),
            latest_date,
        )

        report["actual_test_end"] = test_end

        report["partial_period"] = bool(
            test_end
            < pd.Timestamp(fold["test_end"])
        )

        if test_end < test_start:

            report["status"] = (
                "No Test Data"
            )

            reports.append(report)

            if progress is not None:
                progress(
                    index + 1,
                    len(folds),
                )

            continue

        # Training data only

        train = d[
            d["date"]
            <= pd.Timestamp(
                fold["train_end"]
            )
        ].copy()

        results = optimize(
            train,
            grid=grid,
            train_start=fold["train_start"],
            train_end=fold["train_end"],
            cooldown=cooldown,
            cost=cost,
        )

        candidates = select_candidates(
            results,
            top_n=1,
        )

        if candidates.empty:

            report["status"] = (
                "No Qualified Candidate"
            )

            reports.append(report)

            if progress is not None:
                progress(
                    index + 1,
                    len(folds),
                )

            continue

        best = candidates.iloc[0]

        selected = candidates.copy()

        selected["fold"] = fold["fold"]

        all_candidates.append(selected)

        params = {
            "before": int(best["before"]),
            "after": int(best["after"]),
            "fall": float(best["fall"]),
            "rise": float(best["rise"]),
            "threshold": float(
                best["threshold"]
            ),
            "lag": int(best["lag"]),
        }

        report.update(params)

        for key in [
            "signals",
            "samples",
            "baseline",
            "success_rate",
            "lift",
            "mean_trade_return",
            "research_score",
            "stock_count",
        ]:

            report["train_" + key] = (
                best.get(key, np.nan)
            )

        # Freeze selected parameters.
        # Never optimize on test results.

        test_data = d[
            d["date"] <= test_end
        ].copy()

        events = build_events(
            test_data,
            before=params["before"],
            after=params["after"],
            fall=params["fall"],
            rise=params["rise"],
            cooldown=cooldown,
            cost=cost,
            start=fold["test_start"],
        )

        if not events.empty:

            events = events[
                (events["date"] >= test_start)
                & (events["date"] <= test_end)
                & (
                    events["outcome_date"]
                    <= test_end
                )
                & (
                    events["exit_date"]
                    <= test_end
                )
                & events["trade_return"].notna()
            ].copy()

        metrics = evaluate(
            events,
            threshold=params["threshold"],
            lag=params["lag"],
        )

        for key, value in metrics.items():

            report["test_" + key] = value

        report["status"] = "Evaluated"

        report["lift_retention"] = np.nan

        if (
            pd.notna(report["train_lift"])
            and report["train_lift"] > 0
            and pd.notna(metrics["lift"])
        ):

            report["lift_retention"] = (
                metrics["lift"]
                / report["train_lift"]
            )

        enough_samples = (
            metrics["signals"] >= 30
            and metrics["stock_count"] >= 5
            and metrics["trade_samples"] >= 30
        )

        if not enough_samples:

            report["verdict"] = (
                "Insufficient Samples"
            )

        elif (
            metrics["lift"] > 0
            and metrics["mean_trade_return"] > 0
        ):

            report["verdict"] = (
                "Positive OOS"
            )

        else:

            report["verdict"] = (
                "Failed OOS"
            )

        if not events.empty:

            col = (
                f"cri_lag_{params['lag']}"
            )

            events["fold"] = fold["fold"]

            events["selected_lag"] = (
                params["lag"]
            )

            events["selected_threshold"] = (
                params["threshold"]
            )

            events["valid_signal_data"] = (
                events[col].notna()
            )

            events["signal"] = (
                events[col].notna()
                & (
                    events[col]
                    >= params["threshold"]
                )
            )

            all_events.append(events)

        reports.append(report)

        if progress is not None:

            progress(
                index + 1,
                len(folds),
            )

    report_df = pd.DataFrame(reports)

    event_df = (
        pd.concat(
            all_events,
            ignore_index=True,
        )
        if all_events
        else pd.DataFrame()
    )

    candidate_df = (
        pd.concat(
            all_candidates,
            ignore_index=True,
        )
        if all_candidates
        else pd.DataFrame()
    )

    return (
        report_df,
        event_df,
        candidate_df,
    )


def summarize_validation(
    reports,
    events,
):

    summary = {
        "total_folds": len(reports),
        "evaluated_folds": 0,
        "positive_folds": 0,
        "failed_folds": 0,
        "insufficient_folds": 0,
        "unavailable_folds": 0,
        "signals": 0,
        "stock_count": 0,
        "baseline": np.nan,
        "success_rate": np.nan,
        "lift": np.nan,
        "mean_trade_return": np.nan,
        "trade_win_rate": np.nan,
        "profit_factor": np.nan,
        "verdict": "Insufficient Evidence",
    }

    if reports.empty:
        return pd.DataFrame([summary])

    summary["evaluated_folds"] = int(
        reports["status"]
        .eq("Evaluated").sum()
    )

    summary["unavailable_folds"] = (
        len(reports)
        - summary["evaluated_folds"]
    )

    verdict = reports.get(
        "verdict",
        pd.Series(
            "",
            index=reports.index,
        ),
    )

    summary["positive_folds"] = int(
        verdict.eq("Positive OOS").sum()
    )

    summary["failed_folds"] = int(
        verdict.eq("Failed OOS").sum()
    )

    summary["insufficient_folds"] = int(
        verdict.eq(
            "Insufficient Samples"
        ).sum()
    )

    if events.empty:
        return pd.DataFrame([summary])

    valid = events[
        events["valid_signal_data"]
        & events["future_return"].notna()
    ].copy()

    signals = valid[
        valid["signal"]
    ].copy()

    if not valid.empty:

        summary["baseline"] = (
            valid["success"].mean()
        )

    if signals.empty:
        return pd.DataFrame([summary])

    summary["signals"] = len(signals)

    summary["stock_count"] = (
        signals["stock_id"].nunique()
    )

    summary["success_rate"] = (
        signals["success"].mean()
    )

    summary["lift"] = (
        summary["success_rate"]
        - summary["baseline"]
    )

    returns = (
        signals["trade_return"].dropna()
    )

    if not returns.empty:

        summary["mean_trade_return"] = (
            returns.mean()
        )

        summary["trade_win_rate"] = (
            (returns > 0).mean()
        )

        gains = returns[
            returns > 0
        ].sum()

        losses = -returns[
            returns < 0
        ].sum()

        if losses > 0:

            summary["profit_factor"] = (
                gains / losses
            )

        elif gains > 0:

            summary["profit_factor"] = (
                np.inf
            )

    if (
        summary["positive_folds"] >= 2
        and summary["failed_folds"] == 0
        and summary["signals"] >= 100
        and summary["stock_count"] >= 10
        and summary["lift"] > 0
        and summary["mean_trade_return"] > 0
    ):

        summary["verdict"] = (
            "Promising OOS Evidence"
        )

    elif summary["failed_folds"] > 0:

        summary["verdict"] = (
            "Unstable Model"
        )

    return pd.DataFrame([summary])


def run_validation(
    daily,
    grid=None,
    folds=None,
    cooldown=20,
    cost=0.6,
    progress=None,
):

    reports, events, candidates = (
        walk_forward(
            daily,
            grid=grid,
            folds=folds,
            cooldown=cooldown,
            cost=cost,
            progress=progress,
        )
    )

    summary = summarize_validation(
        reports,
        events,
    )

    return (
        reports,
        events,
        candidates,
        summary,
    )

