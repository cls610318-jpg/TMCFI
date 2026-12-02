
# TMCFI 2.1.5 - Statistical Research Engine

import numpy as np
import pandas as pd

VERSION = "2.1.5"

BOOTSTRAP_ITERATIONS = 2000
RANDOM_SEED = 42


def clean_values(values):

    x = pd.to_numeric(
        pd.Series(values),
        errors="coerce",
    ).to_numpy(dtype=float)

    return x[np.isfinite(x)]


def wilson_interval(successes, total):

    if total == 0:
        return np.nan, np.nan

    if not 0 <= successes <= total:
        raise ValueError("Invalid success count")

    z = 1.959963984540054

    p = successes / total

    denominator = 1 + z ** 2 / total

    center = (
        p + z ** 2 / (2 * total)
    ) / denominator

    margin = (
        z * np.sqrt(
            p * (1 - p) / total
            + z ** 2 / (4 * total ** 2)
        )
    ) / denominator

    return (
        max(0.0, center - margin),
        min(1.0, center + margin),
    )


def bootstrap_mean(
    values,
    iterations=BOOTSTRAP_ITERATIONS,
    seed=RANDOM_SEED,
):

    x = clean_values(values)

    if len(x) < 2:
        return np.nan, np.nan

    if iterations < 100:
        raise ValueError("Insufficient iterations")

    rng = np.random.default_rng(seed)

    estimates = np.empty(iterations)

    for i in range(iterations):

        sample = rng.choice(
            x,
            size=len(x),
            replace=True,
        )

        estimates[i] = sample.mean()

    return tuple(
        np.quantile(
            estimates,
            [0.025, 0.975],
        )
    )


def cluster_bootstrap_mean(
    data,
    value_col,
    cluster_col="stock_id",
    iterations=BOOTSTRAP_ITERATIONS,
    seed=RANDOM_SEED,
):

    required = {
        value_col,
        cluster_col,
    }

    if not required.issubset(data.columns):
        return np.nan, np.nan

    if iterations < 100:
        raise ValueError("Insufficient iterations")

    d = data[
        [value_col, cluster_col]
    ].copy()

    d[value_col] = pd.to_numeric(
        d[value_col],
        errors="coerce",
    ).replace(
        [np.inf, -np.inf],
        np.nan,
    )

    d = d.dropna()

    groups = d.groupby(
        cluster_col
    )[value_col].agg(
        ["sum", "count"]
    )

    if len(groups) < 5:
        return np.nan, np.nan

    sums = groups["sum"].to_numpy()
    counts = groups["count"].to_numpy()

    rng = np.random.default_rng(seed)

    n = len(groups)

    estimates = np.empty(iterations)

    for i in range(iterations):

        indexes = rng.integers(
            0, n, size=n
        )

        estimates[i] = (
            sums[indexes].sum()
            / counts[indexes].sum()
        )

    return tuple(
        np.quantile(
            estimates,
            [0.025, 0.975],
        )
    )


def return_statistics(values):

    x = clean_values(values)

    result = {
        "trade_samples": len(x),
        "mean_trade_return": np.nan,
        "median_trade_return": np.nan,
        "trade_win_rate": np.nan,
        "mean_win": np.nan,
        "mean_loss": np.nan,
        "payoff_ratio": np.nan,
        "profit_factor": np.nan,
        "return_std": np.nan,
        "best_return": np.nan,
        "worst_return": np.nan,
        "return_p05": np.nan,
        "return_p95": np.nan,
    }

    if len(x) == 0:
        return result

    wins = x[x > 0]
    losses = x[x < 0]

    result.update({
        "mean_trade_return": x.mean(),
        "median_trade_return": np.median(x),
        "trade_win_rate": (x > 0).mean(),
        "best_return": x.max(),
        "worst_return": x.min(),
        "return_p05": np.quantile(x, 0.05),
        "return_p95": np.quantile(x, 0.95),
    })

    if len(x) > 1:

        result["return_std"] = x.std(
            ddof=1
        )

    if len(wins):

        result["mean_win"] = wins.mean()

    if len(losses):

        result["mean_loss"] = losses.mean()

        result["profit_factor"] = (
            wins.sum()
            / abs(losses.sum())
        )

        if len(wins):

            result["payoff_ratio"] = (
                wins.mean()
                / abs(losses.mean())
            )

    elif len(wins):

        result["profit_factor"] = np.inf

    return result


def sample_quality(
    samples,
    stock_count,
    month_count=0,
):

    if (
        samples >= 300
        and stock_count >= 20
        and month_count >= 24
    ):
        return "Large Sample"

    if (
        samples >= 100
        and stock_count >= 10
        and month_count >= 12
    ):
        return "Research Ready"

    if (
        samples >= 30
        and stock_count >= 5
    ):
        return "Preliminary"

    return "Insufficient"


def evaluate_statistics(
    signals,
    bootstrap=True,
):

    result = {
        "success_ci_low": np.nan,
        "success_ci_high": np.nan,
        "return_ci_low": np.nan,
        "return_ci_high": np.nan,
        "stock_cluster_ci_low": np.nan,
        "stock_cluster_ci_high": np.nan,
        "month_cluster_ci_low": np.nan,
        "month_cluster_ci_high": np.nan,
        "stock_count": 0,
        "month_count": 0,
        "statistical_status": "Insufficient",
    }

    if signals.empty:

        result.update(
            return_statistics([])
        )

        return result

    d = signals.copy()

    if "success" in d.columns:

        success = d["success"].dropna()

        low, high = wilson_interval(
            int(success.sum()),
            len(success),
        )

        result["success_ci_low"] = low
        result["success_ci_high"] = high

    if "stock_id" in d.columns:

        result["stock_count"] = (
            d["stock_id"].nunique()
        )

    if "date" in d.columns:

        d["event_month"] = (
            pd.to_datetime(
                d["date"],
                errors="coerce",
            ).dt.to_period("M")
        )

        result["month_count"] = (
            d["event_month"].nunique()
        )

    returns = d.get(
        "trade_return",
        pd.Series(dtype=float),
    )

    result.update(
        return_statistics(returns)
    )

    if bootstrap:

        low, high = bootstrap_mean(
            returns
        )

        result["return_ci_low"] = low
        result["return_ci_high"] = high

        low, high = cluster_bootstrap_mean(
            d,
            "trade_return",
            "stock_id",
        )

        result["stock_cluster_ci_low"] = low
        result["stock_cluster_ci_high"] = high

        low, high = cluster_bootstrap_mean(
            d,
            "trade_return",
            "event_month",
        )

        result["month_cluster_ci_low"] = low
        result["month_cluster_ci_high"] = high

    result["statistical_status"] = (
        sample_quality(
            len(d),
            result["stock_count"],
            result["month_count"],
        )
    )

    return result


# END OF TMCFI STATISTICS V2.1.5

