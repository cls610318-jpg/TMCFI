
# TMCFI 2.1.5 - Data Diagnostics Engine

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


def longest_missing(series):

    longest = 0
    current = 0

    for missing in series.isna():

        if missing:
            current += 1
            longest = max(longest, current)
        else:
            current = 0

    return longest


def diagnose(
    history,
    daily=None,
    selected=None,
    start=None,
    end=None,
    reference_dates=None,
):

    h = history.copy()

    h["stock_id"] = h["stock_id"].astype(str)

    h["date"] = pd.to_datetime(
        h["date"], errors="coerce"
    ).dt.normalize()

    h = h.dropna(subset=["date"])

    if start is not None:
        h = h[h["date"] >= pd.Timestamp(start)]

    if end is not None:
        h = h[h["date"] <= pd.Timestamp(end)]

    if h.duplicated(["stock_id", "date"]).any():
        raise ValueError("歷史資料存在重複日期")

    for col in ["adj_close"] + FACTOR_COLUMNS:

        if col not in h.columns:
            h[col] = np.nan

        h[col] = pd.to_numeric(
            h[col], errors="coerce"
        ).replace([np.inf, -np.inf], np.nan)

    h.loc[h["adj_close"] <= 0, "adj_close"] = np.nan

    for col in [
        "volume",
        "margin_balance",
        "short_balance",
    ]:
        h.loc[h[col] < 0, col] = np.nan

    h = h.sort_values(["stock_id", "date"])

    codes = (
        list(dict.fromkeys(map(str, selected)))
        if selected is not None
        else sorted(h["stock_id"].unique())
    )

    h = h[h["stock_id"].isin(codes)]

    if reference_dates is None:

        calendar = pd.DatetimeIndex(
            h.loc[
                h["adj_close"].notna(), "date"
            ].unique()
        ).sort_values()

        calendar_source = "observed_union"

    else:

        calendar = pd.DatetimeIndex(
            pd.to_datetime(
                reference_dates, errors="coerce"
            )
        ).dropna().normalize().unique().sort_values()

        calendar_source = "provided_calendar"

    if start is not None:
        calendar = calendar[
            calendar >= pd.Timestamp(start)
        ]

    if end is not None:
        calendar = calendar[
            calendar <= pd.Timestamp(end)
        ]

    cri_available = (
        daily is not None
        and {"stock_id", "date", "cri"}
        .issubset(daily.columns)
    )

    if cri_available:

        d = daily[
            ["stock_id", "date", "cri"]
        ].copy()

        d["stock_id"] = d["stock_id"].astype(str)

        d["date"] = pd.to_datetime(
            d["date"], errors="coerce"
        ).dt.normalize()

        d["cri"] = pd.to_numeric(
            d["cri"], errors="coerce"
        ).replace([np.inf, -np.inf], np.nan)

        d = d.dropna(subset=["date"])

        if d.duplicated(["stock_id", "date"]).any():
            raise ValueError("CRI資料存在重複日期")

    else:

        d = pd.DataFrame(
            columns=["stock_id", "date", "cri"]
        )

    rows = []
    annual = []

    def pct(n, total):

        return round(n / total * 100, 2) if total else np.nan

    def summarize(g, dates, code):

        g = g.set_index("date").reindex(dates)

        price = g["adj_close"].notna()

        factor_valid = g[FACTOR_COLUMNS].notna()

        complete = factor_valid.all(axis=1) & price

        cri = d[d["stock_id"] == code]

        cri = cri.set_index("date")["cri"].reindex(dates)

        valid_cri = cri.notna() & price

        total = len(dates)
        price_rows = int(price.sum())

        row = {
            "stock_id": code,
            "calendar_source": calendar_source,
            "reference_days": total,
            "price_rows": price_rows,
            "missing_price_days": total - price_rows,
            "price_coverage": pct(price_rows, total),
            "complete_factor_rows": int(complete.sum()),
            "six_factor_coverage": pct(
                int(complete.sum()), total
            ),
            "six_factor_on_price_coverage": pct(
                int(complete.sum()), price_rows
            ),
            "valid_cri_rows": (
                int(valid_cri.sum())
                if cri_available else np.nan
            ),
            "cri_coverage": (
                pct(int(valid_cri.sum()), total)
                if cri_available else np.nan
            ),
            "longest_price_gap": longest_missing(
                g["adj_close"]
            ),
        }

        for col in FACTOR_COLUMNS:

            valid = factor_valid[col] & price

            row[col + "_valid_rows"] = int(valid.sum())

            row[col + "_coverage"] = pct(
                int(valid.sum()), total
            )

            row[col + "_on_price_coverage"] = pct(
                int(valid.sum()), price_rows
            )

            row[col + "_longest_gap"] = longest_missing(
                g[col].where(price)
            )

        if total == 0:
            row["status"] = "NO_REFERENCE"

        elif price_rows == 0:
            row["status"] = "FAILED"

        elif not factor_valid[
            FACTOR_COLUMNS[1:]
        ].loc[price].any().any():

            row["status"] = "PRICE_ONLY"

        elif (
            row["price_coverage"] >= 95
            and row["six_factor_coverage"] >= 90
        ):

            row["status"] = "COVERAGE_OK"

        else:
            row["status"] = "PARTIAL"

        return row

    if start is not None and end is not None:

        years = range(
            pd.Timestamp(start).year,
            pd.Timestamp(end).year + 1,
        )

    else:

        years = sorted(set(calendar.year))

    for code in codes:

        g = h[h["stock_id"] == code].copy()

        row = summarize(g, calendar, code)

        row["first_price_date"] = (
            g.loc[g["adj_close"].notna(), "date"].min()
        )

        row["last_price_date"] = (
            g.loc[g["adj_close"].notna(), "date"].max()
        )

        rows.append(row)

        for year in years:

            year_dates = calendar[calendar.year == year]

            item = summarize(g, year_dates, code)

            item["year"] = int(year)

            annual.append(item)

    stock_report = pd.DataFrame(rows)

    annual_report = pd.DataFrame(annual)

    return stock_report, annual_report


def research_summary(stock_report):

    if stock_report.empty:
        return pd.DataFrame()

    s = stock_report

    total = len(s)

    obtained = int((s["price_rows"] > 0).sum())

    reference = int(s["reference_days"].sum())

    prices = int(s["price_rows"].sum())

    complete = int(s["complete_factor_rows"].sum())

    cri = s["valid_cri_rows"].sum(min_count=1)

    return pd.DataFrame([{
        "version": VERSION,
        "requested_stocks": total,
        "obtained_stocks": obtained,
        "missing_stocks": total - obtained,
        "reference_stock_days": reference,
        "price_rows": prices,
        "complete_factor_rows": complete,
        "valid_cri_rows": cri,
        "price_coverage": (
            round(prices / reference * 100, 2)
            if reference else np.nan
        ),
        "six_factor_coverage": (
            round(complete / reference * 100, 2)
            if reference else np.nan
        ),
        "coverage_ok_stocks": int(
            (s["status"] == "COVERAGE_OK").sum()
        ),
        "partial_stocks": int(
            (s["status"] == "PARTIAL").sum()
        ),
        "price_only_stocks": int(
            (s["status"] == "PRICE_ONLY").sum()
        ),
        "failed_stocks": int(
            (s["status"] == "FAILED").sum()
        ),
        "calendar_source": s[
            "calendar_source"
        ].iloc[0],
    }])


# END OF TMCFI DIAGNOSTICS V2.1.5
