import pandas as pd
import numpy as np

VERSION = "2.1.5"

FACTOR_COLUMNS = [
    "volume",
    "foreign_net",
    "trust_net",
    "dealer_net",
    "margin_balance",
    "short_balance",
]


def numeric(data, column):
    return pd.to_numeric(
        data.get(
            column,
            pd.Series(np.nan, index=data.index)
        ),
        errors="coerce"
    ).replace([np.inf, -np.inf], np.nan)


def coverage(data, column):
    if data.empty:
        return 0.0
    return round(
        numeric(data, column).notna().mean() * 100,
        2
    )


def prepare(data):
    d = data.copy()
    d["date"] = pd.to_datetime(
        d["date"], errors="coerce"
    )
    return d.dropna(
        subset=["date"]
    ).sort_values("date")


def make_diagnostics(daily):
    results = []

    if daily.empty:
        return pd.DataFrame()

    for stock, data in daily.groupby("stock_id"):
        d = prepare(data)

        if d.empty:
            continue

        price = d[numeric(d, "adj_close") > 0]
        valid = d[numeric(d, "cri").notna()]

        latest_price = price["date"].max()
        latest_cri = valid["date"].max()

        delay = (
            int(price["date"].gt(latest_cri).sum())
            if pd.notna(latest_cri)
            else None
        )

        ma5 = coverage(d, "cri_5ma")
        ma20 = coverage(d, "cri_20ma")

        if valid.empty:
            status = "INSUFFICIENT_CRI"
        elif delay and delay > 0:
            status = "STALE_CRI"
        elif pd.isna(
            numeric(d, "cri_20ma").iloc[-1]
        ):
            status = "MA_NOT_READY"
        else:
            status = "BASIC_CHECK_OK"

        row = {
            "stock_id": stock,
            "first_date": d["date"].min(),
            "latest_price_date": latest_price,
            "latest_valid_cri_date": latest_cri,
            "price_rows": len(price),
            "valid_cri_rows": len(valid),
            "delay_trading_rows": delay,
            "cri_coverage": coverage(d, "cri"),
            "cri_5ma_coverage": ma5,
            "cri_20ma_coverage": ma20,
            "status": status,
        }

        for factor in FACTOR_COLUMNS:
            row[factor + "_coverage"] = coverage(
                d, factor
            )

        results.append(row)

    return pd.DataFrame(results)


def annual_gate(
    daily,
    years=(2024, 2025, 2026),
    min_rows=60,
    min_price=95,
    min_cri=70
):
    results = []

    if daily.empty:
        return pd.DataFrame()

    for stock, data in daily.groupby("stock_id"):
        d = prepare(data)

        for year in years:
            y = d[d["date"].dt.year == year]

            rows = len(y)

            price_pct = (
                round(
                    (numeric(y, "adj_close") > 0)
                    .mean() * 100, 2
                )
                if rows else 0.0
            )

            cri_pct = coverage(y, "cri")

            passed = (
                rows >= min_rows
                and price_pct >= min_price
                and cri_pct >= min_cri
                and not y["date"].duplicated().any()
            )

            results.append({
                "stock_id": stock,
                "year": year,
                "rows": rows,
                "price_coverage": price_pct,
                "cri_coverage": cri_pct,
                "gate_pass": passed,
                "gate_status": (
                    "PASS" if passed else "FAIL"
                ),
            })

    return pd.DataFrame(results)


make_cri_diagnostics = make_diagnostics


def merge_diagnostic_data(history, daily):
    keys = ["stock_id", "date"]
    r = history.copy()
    c = daily.copy()

    for d in (r, c):
        d["stock_id"] = d["stock_id"].astype("string").str.strip()
        d["date"] = pd.to_datetime(
            d["date"], errors="coerce"
        ).dt.normalize()

        if d[keys].isna().any().any():
            raise ValueError("Invalid merge keys")

        if d["stock_id"].eq("").any():
            raise ValueError("Empty stock ID")

        if d.duplicated(keys).any():
            raise ValueError("Duplicate merge keys")

    m = c.drop(
        columns=FACTOR_COLUMNS,
        errors="ignore"
    ).merge(
        r[keys + FACTOR_COLUMNS],
        on=keys,
        how="left",
        validate="one_to_one",
        indicator=True
    )

    if m["_merge"].ne("both").any():
        raise ValueError("Unmatched CRI rows")

    return m.drop(columns="_merge")


def make_full_diagnostics(history, daily):
    merged = merge_diagnostic_data(history, daily)
    return make_diagnostics(merged)
