
# TMCFI 2.1.4 - Data Collector

import time
import requests
import pandas as pd
import yfinance as yf

from datetime import datetime
from zoneinfo import ZoneInfo
from universe import STOCK_GROUPS


VERSION = "2.1.4"

START_DATE = "2019-10-01"

OTC_STOCKS = {"6121", "3163"}

API_URL = "https://api.finmindtrade.com/api/v4/data"

MAX_RETRIES = 3

FACTOR_COLUMNS = [
    "foreign_net",
    "trust_net",
    "dealer_net",
    "margin_balance",
    "short_balance",
]


def today_tw():

    return datetime.now(
        ZoneInfo("Asia/Taipei")
    ).date().isoformat()


def normalize_date(value):

    return pd.Timestamp(value).strftime(
        "%Y-%m-%d"
    )


def date_chunks(start, end):

    current = pd.Timestamp(start)
    last = pd.Timestamp(end)

    while current <= last:

        stop = min(
            current + pd.DateOffset(years=1)
            - pd.Timedelta(days=1),
            last,
        )

        yield (
            normalize_date(current),
            normalize_date(stop),
        )

        current = stop + pd.Timedelta(days=1)


def fetch_stock(
    info,
    token="",
    start=START_DATE,
    end=None,
):

    warnings = []

    token = (token or "").strip()

    start = normalize_date(start)

    end = normalize_date(
        end or today_tw()
    )

    if start > end:

        raise ValueError(
            "開始日期不可晚於結束日期"
        )

    if end > today_tw():

        raise ValueError(
            "結束日期不可晚於今日"
        )

    warnings.append(
        f"Collector version: {VERSION}"
    )

    warnings.append(
        f"Requested period: {start} ~ {end}"
    )

    warnings.append(
        "FinMind token: "
        + ("provided" if token else "missing")
    )

    if isinstance(info, dict):

        stock = str(info["stock_id"])

        name = info.get("name", stock)

        sector = info.get("sector", "")

    else:

        stock = str(info)

        name = stock

        sector = ""

        for group, members in STOCK_GROUPS.items():

            if stock in members:

                name = members[stock]

                sector = group

                break

    def get_chunk(dataset, date_start, date_end):

        params = {
            "dataset": dataset,
            "data_id": stock,
            "start_date": date_start,
            "end_date": date_end,
        }

        if token:

            params["token"] = token

        for attempt in range(MAX_RETRIES):

            try:

                r = requests.get(
                    API_URL,
                    params=params,
                    timeout=45,
                )

            except requests.RequestException:

                if attempt + 1 < MAX_RETRIES:

                    time.sleep(2 ** attempt)

                    continue

                raise ValueError(
                    f"{dataset}: connection failed"
                ) from None

            warnings.append(
                f"{dataset}: HTTP {r.status_code}"
            )

            if r.status_code in (402, 429):

                raise ValueError(
                    f"{dataset}: HTTP {r.status_code}"
                )

            if r.status_code >= 500:

                if attempt + 1 < MAX_RETRIES:

                    time.sleep(2 ** attempt)

                    continue

            if r.status_code != 200:

                raise ValueError(
                    f"{dataset}: HTTP {r.status_code}"
                )

            try:

                result = r.json()

            except ValueError:

                raise ValueError(
                    f"{dataset}: invalid JSON"
                ) from None

            status = str(
                result.get("status")
            )

            safe_status = (
                status
                if status.isdigit()
                and len(status) <= 3
                else "unknown"
            )

            if safe_status != "200":

                raise ValueError(
                    f"{dataset}: API status "
                    f"{safe_status}"
                )

            a = pd.DataFrame(
                result.get("data") or []
            )

            warnings.append(
                f"{dataset}: "
                f"{date_start} ~ {date_end}; "
                f"{len(a)} rows"
            )

            return a

        raise ValueError(
            f"{dataset}: retry failed"
        )

    def get(dataset):

        frames = []

        for date_start, date_end in date_chunks(
            start, end
        ):

            a = get_chunk(
                dataset,
                date_start,
                date_end,
            )

            if not a.empty:

                frames.append(a)

        if not frames:

            raise ValueError(
                f"{dataset}: no data"
            )

        a = pd.concat(
            frames,
            ignore_index=True,
        ).drop_duplicates()

        warnings.append(
            f"{dataset}: total {len(a)} rows"
        )

        return a

    def dates(a):

        a = a.copy()

        a["date"] = pd.to_datetime(
            a["date"],
            errors="coerce",
        ).dt.strftime("%Y-%m-%d")

        a = a.dropna(
            subset=["date"]
        )

        a = a[
            (a["date"] >= start)
            & (a["date"] <= end)
        ]

        return a

    def require(a, cols):

        missing = [
            c for c in cols
            if c not in a.columns
        ]

        if missing:

            raise ValueError(
                "Missing columns: "
                + ", ".join(missing)
            )

    def note_error(label, e):

        msg = (
            str(e)
            if type(e) is ValueError
            else ""
        )

        allowed = (
            "Missing columns:",
            "TaiwanStock",
            "No valid price data",
        )

        safe_message = (
            msg
            if msg.startswith(allowed)
            else type(e).__name__
        )

        warnings.append(
            f"{label}: {safe_message}"
        )

    def clean_price(a):

        require(
            a,
            ["date", "adj_close", "volume"],
        )

        a = dates(
            a[["date", "adj_close", "volume"]]
        )

        for c in ["adj_close", "volume"]:

            a[c] = pd.to_numeric(
                a[c],
                errors="coerce",
            )

        a = a.dropna(
            subset=["adj_close"]
        )

        a = a[
            a["adj_close"] > 0
        ]

        a = a.drop_duplicates(
            "date"
        ).sort_values("date")

        if a.empty:

            raise ValueError(
                "No valid price data"
            )

        return a

    # =========================
    # Price and volume
    # =========================

    try:

        d = clean_price(
            get("TaiwanStockPriceAdj").rename(
                columns={
                    "close": "adj_close",
                    "Trading_Volume": "volume",
                }
            )
        )

        source = "FinMind"

    except Exception as e:

        note_error(
            "FinMind price failed",
            e,
        )

        d = None

        suffixes = (
            [".TWO", ".TW"]
            if stock in OTC_STOCKS
            else [".TW", ".TWO"]
        )

        yahoo_end = normalize_date(
            pd.Timestamp(end)
            + pd.Timedelta(days=1)
        )

        for suffix in suffixes:

            try:

                y = yf.Ticker(
                    stock + suffix
                ).history(
                    start=start,
                    end=yahoo_end,
                    auto_adjust=True,
                )

                if y.empty:

                    continue

                d = clean_price(
                    y.reset_index().rename(
                        columns={
                            "Date": "date",
                            "Close": "adj_close",
                            "Volume": "volume",
                        }
                    )
                )

                source = "Yahoo Finance"

                break

            except Exception:

                continue

        if d is None:

            raise ValueError(
                "FinMind and Yahoo price "
                "download failed"
            ) from None

    warnings.append(
        f"Price source: {source}; "
        f"{len(d)} rows"
    )

    def merge_factor(d, x, cols):

        x = x.drop_duplicates("date")

        d = d.merge(
            x[["date"] + cols],
            on="date",
            how="left",
            validate="one_to_one",
        )

        for c in cols:

            count = d[c].notna().sum()

            ratio = count / len(d)

            latest = (
                "available"
                if pd.notna(d[c].iloc[-1])
                else "missing"
            )

            warnings.append(
                f"{c}: matched "
                f"{count}/{len(d)}; "
                f"coverage={ratio:.1%}; "
                f"latest={latest}"
            )

        return d

    # =========================
    # Institutional investors
    # =========================

    try:

        a = dates(
            get(
                "TaiwanStockInstitutional"
                "InvestorsBuySell"
            )
        )

        require(
            a,
            ["name", "buy", "sell"],
        )

        a["net"] = (
            pd.to_numeric(
                a["buy"],
                errors="coerce",
            )
            -
            pd.to_numeric(
                a["sell"],
                errors="coerce",
            )
        )

        groups = {
            "foreign_net": [
                "Foreign_Investor"
            ],
            "trust_net": [
                "Investment_Trust"
            ],
            "dealer_net": [
                "Dealer_self",
                "Dealer_Hedging",
            ],
        }

        for col, names in groups.items():

            part = a[
                a["name"].isin(names)
            ]

            warnings.append(
                f"{col}: "
                f"{len(part)} source rows"
            )

            if part.empty:

                continue

            x = (
                part.groupby("date")["net"]
                .sum(min_count=1)
                .rename(col)
                .reset_index()
            )

            d = merge_factor(
                d,
                x,
                [col],
            )

    except Exception as e:

        note_error(
            "Institutional data",
            e,
        )

    # =========================
    # Margin and short sale
    # =========================

    try:

        a = dates(
            get(
                "TaiwanStockMargin"
                "PurchaseShortSale"
            )
        )

        a = a.rename(
            columns={
                "MarginPurchaseTodayBalance":
                    "margin_balance",
                "ShortSaleTodayBalance":
                    "short_balance",
            }
        )

        for c in [
            "margin_balance",
            "short_balance",
        ]:

            if c not in a.columns:

                warnings.append(
                    f"Missing columns: {c}"
                )

                continue

            a[c] = pd.to_numeric(
                a[c],
                errors="coerce",
            )

            d = merge_factor(
                d,
                a,
                [c],
            )

    except Exception as e:

        note_error(
            "Margin data",
            e,
        )

    # =========================
    # Data quality diagnostics
    # =========================

    for col in FACTOR_COLUMNS:

        if col not in d.columns:

            d[col] = float("nan")

        d[col] = pd.to_numeric(
            d[col],
            errors="coerce",
        )

        valid = d.loc[
            d[col].notna(),
            "date",
        ]

        if valid.empty:

            warnings.append(
                f"{col}: unavailable"
            )

        else:

            warnings.append(
                f"{col}: "
                f"first={valid.min()}; "
                f"last={valid.max()}; "
                f"valid={len(valid)}"
            )

    d["stock_id"] = stock

    d["name"] = name

    d["sector"] = sector

    d["market"] = "TW"

    d["price_source"] = source

    d = d.sort_values(
        "date"
    ).reset_index(drop=True)

    warnings.append(
        f"Actual period: "
        f"{d['date'].min()} ~ "
        f"{d['date'].max()}"
    )

    warnings.append(
        f"Trading rows: {len(d)}"
    )

    for col in [
        "volume"
    ] + FACTOR_COLUMNS:

        ratio = d[col].notna().mean()

        warnings.append(
            f"Final coverage {col}: "
            f"{ratio:.1%}"
        )

    return d, warnings


def fetch(
    stock,
    token="",
    start=START_DATE,
    end=None,
):

    return fetch_stock(
        stock,
        token=token,
        start=start,
        end=end,
    )


# END OF TMCFI COLLECTOR V2.1.4
