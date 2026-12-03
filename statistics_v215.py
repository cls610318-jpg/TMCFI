
# TMCFI 2.1.5 - Statistics Engine

import numpy as np
import pandas as pd

VERSION = "2.1.5"
BOOTSTRAP_ITERATIONS = 2000
RANDOM_SEED = 42


def clean_values(values):
    s = pd.to_numeric(
        pd.Series(values), errors="coerce"
    )
    return s.replace(
        [np.inf, -np.inf], np.nan
    ).dropna().to_numpy(dtype=float)


def wilson_interval(successes, n, z=1.96):
    if n <= 0:
        return np.nan, np.nan

    if not 0 <= successes <= n:
        raise ValueError("Invalid successes")

    p = successes / n
    d = 1 + z**2 / n
    center = (p + z**2 / (2*n)) / d
    margin = z * np.sqrt(
        p*(1-p)/n + z**2/(4*n**2)
    ) / d

    return (
        max(0.0, center-margin),
        min(1.0, center+margin)
    )


def bootstrap_mean(
    values,
    iterations=BOOTSTRAP_ITERATIONS,
    seed=RANDOM_SEED
):
    x = clean_values(values)

    if len(x) < 2:
        return np.nan, np.nan

    rng = np.random.default_rng(seed)

    means = [
        rng.choice(
            x, size=len(x), replace=True
        ).mean()
        for _ in range(iterations)
    ]

    return tuple(
        np.percentile(means, [2.5, 97.5])
    )


def cluster_bootstrap_mean(
    values,
    clusters,
    iterations=BOOTSTRAP_ITERATIONS,
    seed=RANDOM_SEED
):
    df = pd.DataFrame({
        "value": pd.to_numeric(
            pd.Series(values).reset_index(drop=True),
            errors="coerce"
        ),
        "cluster": pd.Series(
            clusters
        ).reset_index(drop=True)
    })

    df = df.replace(
        [np.inf, -np.inf], np.nan
    ).dropna()

    groups = [
        g["value"].to_numpy()
        for _, g in df.groupby("cluster")
    ]

    n = len(groups)

    if n < 2:
        return np.nan, np.nan

    rng = np.random.default_rng(seed)
    sums = np.array([g.sum() for g in groups])
    counts = np.array([len(g) for g in groups])
    means = []

    for _ in range(iterations):
        ids = rng.integers(0, n, size=n)
        means.append(
            sums[ids].sum() / counts[ids].sum()
        )

    return tuple(
        np.percentile(means, [2.5, 97.5])
    )


def return_statistics(values, full=True):
    x = clean_values(values)
    n = len(x)

    result = {
        "trade_samples": n,
        "mean_trade_return": np.nan,
        "median_trade_return": np.nan,
        "trade_win_rate": np.nan,
        "mean_win": np.nan,
        "mean_loss": np.nan,
        "payoff_ratio": np.nan,
        "profit_factor": np.nan,
        "expectancy": np.nan,
        "return_std": np.nan,
        "best_return": np.nan,
        "worst_return": np.nan,
        "return_p05": np.nan,
        "return_p95": np.nan,
        "return_ci_low": np.nan,
        "return_ci_high": np.nan,
        "win_ci_low": np.nan,
        "win_ci_high": np.nan
    }

    if n == 0:
        return result

    wins = x[x > 0]
    losses = x[x < 0]

    avg_win = (
        wins.mean() if len(wins) else np.nan
    )
    avg_loss = (
        losses.mean() if len(losses) else np.nan
    )

    gross_profit = wins.sum()
    gross_loss = abs(losses.sum())

    low, high = bootstrap_mean(x) if full else (np.nan, np.nan)
    wlow, whigh = wilson_interval(
        len(wins), n
    )

    result.update({
        "mean_trade_return": x.mean(),
        "median_trade_return": np.median(x),
        "trade_win_rate": len(wins)/n,
        "mean_win": avg_win,
        "mean_loss": avg_loss,
        "payoff_ratio": (
            avg_win / abs(avg_loss)
            if len(wins) and len(losses)
            else np.nan
        ),
        "profit_factor": (
            gross_profit / gross_loss
            if gross_loss > 0
            else np.inf if gross_profit > 0
            else np.nan
        ),
        "expectancy": x.mean(),
        "return_std": (
            x.std(ddof=1)
            if n > 1 else np.nan
        ),
        "best_return": x.max(),
        "worst_return": x.min(),
        "return_p05": np.percentile(x, 5),
        "return_p95": np.percentile(x, 95),
        "return_ci_low": low,
        "return_ci_high": high,
        "win_ci_low": wlow,
        "win_ci_high": whigh
    })

    return result


def sample_quality(
    samples,
    signals,
    stock_count=0,
    month_count=0
):
    if samples < 30 or signals < 10:
        return "Insufficient"

    if (
        samples < 100
        or signals < 30
        or stock_count < 5
        or month_count < 6
    ):
        return "Preliminary"

    return "Research Ready"


if __name__ == "__main__":
    result = return_statistics(
        [5, -3, 8, -2, 4]
    )

    assert result["trade_samples"] == 5
    assert result["trade_win_rate"] == 0.6
    assert np.isclose(
        result["mean_trade_return"], 2.4
    )
    assert np.isclose(
        result["profit_factor"], 3.4
    )

    print("TMCFI Statistics Version:", VERSION)
    print("PASS: Statistics basic tests")
