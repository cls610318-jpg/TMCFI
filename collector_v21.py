
# TMCFI 2.1 - Data Collector

import requests
import pandas as pd
import yfinance as yf

from universe import STOCK_GROUPS

VERSION = "2.1.1"
START_DATE = "2019-10-01"

OTC_STOCKS = {"6121", "3163"}


def fetch_stock(info, token="", start=START_DATE):

    warnings = []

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

    def get(dataset):

        params = {
            "dataset": dataset,
            "data_id": stock,
            "start_date": start,
        }

        if token:
            params["token"] = token.strip()

        try:
            response = requests.get(
                "https://api.finmindtrade.com/api/v4/data",
                params=params,
                timeout=45,
            )
        except requests.RequestException:
            raise ValueError(
                f"{dataset}: connection failed"
            ) from None

        if response.status_code != 200:
            raise ValueError(
                f"{dataset}: HTTP {response.status_code}"
            )

        result = response.json()

        if result.get("status") != 200:
            raise ValueError(
                f"{dataset}: API rejected request"
            )

        if not result.get("data"):
            raise ValueError(
                f"{dataset}: no data"
            )

        return pd.DataFrame(result["data"])

    def dates(data):

        data = data.copy()

        data["date"] = pd.to_datetime(
            data["date"]
        ).dt.strftime("%Y-%m-%d")

        return data

    try:

        d = get("TaiwanStockPriceAdj")

        d = d.rename(columns={
            "close": "adj_close",
            "Trading_Volume": "volume",
        })

        d = d[["date", "adj_close", "volume"]]

        source = "FinMind"

    except Exception as e:

        warnings.append(
            f"FinMind price failed: {type(e).__name__}"
        )

        suffixes = (
            [".TWO", ".TW"]
            if stock in OTC_STOCKS
            else [".TW", ".TWO"]
        )

        d = None

        for suffix in suffixes:

            try:

                y = yf.Ticker(
                    stock + suffix
                ).history(
                    start=start,
                    auto_adjust=True,
                )

                if y.empty:
                    continue

                y = y.reset_index()

                y = y.rename(columns={
                    "Date": "date",
                    "Close": "adj_close",
                    "Volume": "volume",
                })

                d = y[
                    ["date", "adj_close", "volume"]
                ]

                source = "Yahoo Finance"

                break

            except Exception:
                continue

        if d is None:
            raise ValueError(
                "FinMind and Yahoo price download failed"
            ) from None

    d = dates(d)

    for col in ["adj_close", "volume"]:

        d[col] = pd.to_numeric(
            d[col], errors="coerce"
        )

    d = d.dropna(
        subset=["date", "adj_close"]
    )

    d = d[d["adj_close"] > 0]

    d = d.drop_duplicates("date")
    d = d.sort_values("date")

    if d.empty:
        raise ValueError("No valid price data")

    try:

        a = get(
            "TaiwanStockInstitutionalInvestorsBuySell"
        )

        a = dates(a)

        a["net"] = (
            pd.to_numeric(a["buy"], errors="coerce")
            - pd.to_numeric(a["sell"], errors="coerce")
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
                "Dealer_Hedging"
            ],
        }

        for col, names in groups.items():

            part = a[a["name"].isin(names)]

            if part.empty:

                warnings.append(
                    f"{col}: no data"
                )

                continue

            x = (
                part.groupby("date")["net"]
                .sum(min_count=1)
                .rename(col)
            )

            d = d.merge(
                x, on="date", how="left"
            )

    except Exception as e:

        warnings.append(
            f"Institutional data: {type(e).__name__}"
        )

    try:

        a = get(
            "TaiwanStockMarginPurchaseShortSale"
        )

        a = dates(a)

        a = a.rename(columns={
            "MarginPurchaseTodayBalance":
                "margin_balance",
            "ShortSaleTodayBalance":
                "short_balance",
        })

        a = a.drop_duplicates("date")

        cols = [
            c for c in [
                "margin_balance",
                "short_balance",
            ]
            if c in a.columns
        ]

        if cols:

            d = d.merge(
                a[["date"] + cols],
                on="date",
                how="left",
            )

    except Exception as e:

        warnings.append(
            f"Margin data: {type(e).__name__}"
        )

    optional = [
        "foreign_net",
        "trust_net",
        "dealer_net",
        "margin_balance",
        "short_balance",
    ]

    for col in optional:

        if col not in d.columns:
            d[col] = float("nan")

        d[col] = pd.to_numeric(
            d[col], errors="coerce"
        )

        if d[col].isna().all():
            warnings.append(
                f"{col}: unavailable"
            )

    d["stock_id"] = stock
    d["name"] = name
    d["sector"] = sector
    d["market"] = "TW"
    d["price_source"] = source

    return d.reset_index(drop=True), warnings


def fetch(stock, token="", start=START_DATE):

    return fetch_stock(
        stock,
        token=token,
        start=start,
    )


# END OF TMCFI COLLECTOR V2.1.1

