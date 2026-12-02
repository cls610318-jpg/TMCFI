import pandas as pd
import requests
from collector import fetch as fetch_v1

VERSION = "2.0"

API_URL = "https://api.finmindtrade.com/api/v4/data"

START_DATE = "2019-10-01"

FIELDS = [
    "adj_close",
    "volume",
    "foreign_net",
    "trust_net",
    "dealer_net",
    "margin_balance",
    "short_balance",
    "short_borrow_balance",
    "large_holder_pct",
    "broker_net",
    "active_buy",
    "active_sell",
]


def get_data(dataset, stock, token=""):
    params = {
        "dataset": dataset,
        "data_id": stock,
        "start_date": START_DATE,
    }

    if token:
        params["token"] = token.strip()

    response = requests.get(
        API_URL,
        params=params,
        timeout=45,
    )

    if response.status_code != 200:
        raise ValueError(
            f"HTTP {response.status_code}"
        )

    result = response.json()

    if result.get("status") != 200:
        raise ValueError("API request failed")

    data = pd.DataFrame(
        result.get("data", [])
    )

    if data.empty:
        raise ValueError("No data")

    return data


def normalize_date(data):
    data = data.copy()

    data["date"] = pd.to_datetime(
        data["date"],
        errors="coerce",
    ).dt.strftime("%Y-%m-%d")

    return data.dropna(subset=["date"])


def merge_columns(data, extra, columns):
    extra = normalize_date(extra)

    extra = extra[
        ["date"] + columns
    ].drop_duplicates("date")

    data = data.drop(
        columns=columns,
        errors="ignore",
    )

    return data.merge(
        extra,
        on="date",
        how="left",
        validate="one_to_one",
    )


def fetch(stock, token=""):
    stock = str(stock).strip()

    data, warnings = fetch_v1(
        stock,
        token,
    )

    warnings = list(warnings)

    data = normalize_date(data)

    data = data.drop_duplicates(
        "date"
    ).sort_values("date")

    # Institutional investors

    try:
        inst = get_data(
            "TaiwanStockInstitutionalInvestorsBuySell",
            stock,
            token,
        )

        inst = normalize_date(inst)

        inst["net"] = (
            pd.to_numeric(
                inst["buy"],
                errors="coerce",
            )
            -
            pd.to_numeric(
                inst["sell"],
                errors="coerce",
            )
        )

        dealer = inst[
            inst["name"].isin([
                "Dealer_self",
                "Dealer_Hedging",
            ])
        ]

        if not dealer.empty:
            dealer = (
                dealer.groupby("date")["net"]
                .sum(min_count=1)
                .rename("dealer_net")
                .reset_index()
            )

            data = merge_columns(
                data,
                dealer,
                ["dealer_net"],
            )
        else:
            warnings.append(
                "自營商分類資料尚未取得"
            )

    except Exception:
        warnings.append(
            "自營商資料取得失敗"
        )

    # Margin and short selling

    try:
        margin = get_data(
            "TaiwanStockMarginPurchaseShortSale",
            stock,
            token,
        )

        margin = margin.rename(
            columns={
                "MarginPurchaseTodayBalance":
                    "margin_balance",
                "ShortSaleTodayBalance":
                    "short_balance",
            }
        )

        cols = [
            c for c in [
                "margin_balance",
                "short_balance",
            ]
            if c in margin.columns
        ]

        if cols:
            data = merge_columns(
                data,
                margin,
                cols,
            )

        if "short_balance" not in cols:
            warnings.append(
                "缺少融券餘額欄位"
            )

    except Exception:
        warnings.append(
            "融資融券擴充資料取得失敗"
        )

    # Data quality checks

    for col in FIELDS:
        if col not in data.columns:
            data[col] = float("nan")

        data[col] = pd.to_numeric(
            data[col],
            errors="coerce",
        )

        data[col] = data[col].replace(
            [float("inf"), float("-inf")],
            float("nan"),
        )

    for col in [
        "volume",
        "margin_balance",
        "short_balance",
        "short_borrow_balance",
        "active_buy",
        "active_sell",
    ]:
        data.loc[
            data[col] < 0,
            col
        ] = float("nan")

    data = data[
        data["adj_close"] > 0
    ].copy()

    if data.empty:
        raise ValueError(
            "沒有有效歷史股價"
        )

    for col in FIELDS:
        if data[col].notna().sum() == 0:
            warnings.append(
                f"{col}: 尚無有效資料"
            )

    data = data.sort_values(
        "date"
    ).reset_index(drop=True)

    return data, list(
        dict.fromkeys(warnings)
    )


def data_quality(data):
    rows = []

    total = len(data)

    for col in FIELDS:
        if col in data.columns:
            valid = int(
                data[col].notna().sum()
            )
        else:
            valid = 0

        coverage = (
            valid / total
            if total else 0
        )

        rows.append({
            "factor": col,
            "total": total,
            "valid": valid,
            "missing": total - valid,
            "coverage_pct": round(
                coverage * 100,
                2,
            ),
        })

    return pd.DataFrame(rows)
