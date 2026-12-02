
# TMCFI 2.1.5 - Data Collector

import time
import hashlib

from datetime import datetime
from zoneinfo import ZoneInfo
from collections import OrderedDict
from threading import RLock

import requests
import pandas as pd
import numpy as np
import yfinance as yf

from universe import STOCK_GROUPS, OTC_STOCKS


VERSION = "2.1.5"

START_DATE = "2019-10-01"

API_URL = "https://api.finmindtrade.com/api/v4/data"

MAX_RETRIES = 3

CACHE_LIMIT = 512
CACHE_TTL = 86400

OTC_STOCKS = {"6121", "3163"}

FACTOR_COLUMNS = [
    "foreign_net",
    "trust_net",
    "dealer_net",
    "margin_balance",
    "short_balance",
]

_CACHE = OrderedDict()
_LOCK = RLock()
_BLOCKED = {}


class QuotaError(Exception):
    pass


def today_tw():

    return datetime.now(
        ZoneInfo("Asia/Taipei")
    ).date()


def normalize_date(value):

    return pd.Timestamp(value).strftime(
        "%Y-%m-%d"
    )


def date_chunks(start, end):

    current = pd.Timestamp(start).normalize()
    finish = pd.Timestamp(end).normalize()

    while current <= finish:

        boundary = pd.Timestamp(
            year=current.year,
            month=12,
            day=31,
        )

        last = min(boundary, finish)

        yield (
            normalize_date(current),
            normalize_date(last),
        )

        current = last + pd.Timedelta(days=1)


def token_key(token):

    return hashlib.sha256(
        str(token or "").encode()
    ).hexdigest()


def cache_get(key):

    with _LOCK:

        item = _CACHE.get(key)

        if item is None:
            return None

        created, data = item

        if time.monotonic() - created > CACHE_TTL:

            _CACHE.pop(key, None)

            return None

        _CACHE.move_to_end(key)

        return data.copy()


def cache_set(key, data):

    if data.empty:
        return

    with _LOCK:

        _CACHE[key] = (
            time.monotonic(),
            data.copy(),
        )

        _CACHE.move_to_end(key)

        while len(_CACHE) > CACHE_LIMIT:

            _CACHE.popitem(last=False)


def stock_info(info):

    if isinstance(info, dict):

        code = str(info["stock_id"])

        return (
            code,
            info.get("name", code),
            info.get("sector", ""),
        )

    code = str(info)

    for sector, members in STOCK_GROUPS.items():

        for key, name in members.items():

            if str(key) == code:

                return code, name, sector

    return code, code, ""


def fetch_stock(
    info,
    token="",
    start=START_DATE,
    end=None,
):

    code, name, sector = stock_info(info)

    start = normalize_date(start)

    end = normalize_date(
        end or today_tw()
    )

    if start > end:

        raise ValueError("開始日期晚於結束日期")

    warnings = []

    account = token_key(token)

    def note(message):

        warnings.append(str(message))

    def get_chunk(dataset, a, b):

        key = (
            account,
            dataset,
            code,
            a,
            b,
        )

        cached = cache_get(key)

        if cached is not None:

            note(
                f"{dataset} {a}~{b}: "
                f"CACHE {len(cached)} rows"
            )

            return cached

        with _LOCK:

            blocked_until = _BLOCKED.get(
                account, 0
            )

        if time.monotonic() < blocked_until:

            raise QuotaError(
                "API quota cooldown"
            )

        params = {
            "dataset": dataset,
            "data_id": code,
            "start_date": a,
            "end_date": b,
        }

        if token:

            params["token"] = token

        for attempt in range(MAX_RETRIES):

            try:

                response = requests.get(
                    API_URL,
                    params=params,
                    timeout=45,
                )

            except requests.RequestException:

                if attempt + 1 == MAX_RETRIES:

                    raise RuntimeError(
                        "API connection failed"
                    )

                time.sleep(2 ** attempt)

                continue

            if response.status_code in (402, 429):

                with _LOCK:

                    _BLOCKED[account] = (
                        time.monotonic() + 3600
                    )

                raise QuotaError(
                    f"HTTP {response.status_code}"
                )

            if response.status_code >= 500:

                if attempt + 1 == MAX_RETRIES:

                    raise RuntimeError(
                        f"HTTP {response.status_code}"
                    )

                time.sleep(2 ** attempt)

                continue

            if response.status_code != 200:

                raise RuntimeError(
                    f"HTTP {response.status_code}"
                )

            try:

                payload = response.json()

            except ValueError:

                raise RuntimeError(
                    "Invalid API response"
                )

            status = str(
                payload.get("status", "")
            )

            if status in ("402", "429"):

                with _LOCK:

                    _BLOCKED[account] = (
                        time.monotonic() + 3600
                    )

                raise QuotaError(
                    f"API status {status}"
                )

            if status != "200":

                raise RuntimeError(
                    f"API status {status}"
                )

            data = pd.DataFrame(
                payload.get("data", [])
            )

            if b < str(today_tw()):

                cache_set(key, data)

            note(
                f"{dataset} {a}~{b}: "
                f"{len(data)} rows"
            )

            return data

        raise RuntimeError(
            "API retries exhausted"
        )

    def get(dataset):

        frames = []

        for a, b in date_chunks(start, end):

            try:

                part = get_chunk(
                    dataset, a, b
                )

                if not part.empty:

                    frames.append(part)

            except QuotaError:

                note(
                    f"{dataset} {a}~{b}: "
                    "QUOTA_LIMIT; remaining "
                    "chunks skipped"
                )

                break

            except Exception as error:

                note(
                    f"{dataset} {a}~{b}: "
                    f"FAILED {type(error).__name__}"
                )

                continue

        if not frames:

            return pd.DataFrame()

        return pd.concat(
            frames,
            ignore_index=True,
        )

    def dates(data):

        if data.empty or "date" not in data:

            return pd.DataFrame()

        data = data.copy()

        data["date"] = pd.to_datetime(
            data["date"],
            errors="coerce",
        ).dt.strftime("%Y-%m-%d")

        data = data.dropna(
            subset=["date"]
        )

        return data[
            (data["date"] >= start)
            & (data["date"] <= end)
        ].copy()

    def numeric(series):

        return pd.to_numeric(
            series,
            errors="coerce",
        ).replace(
            [np.inf, -np.inf],
            np.nan,
        )

    def clean_price(data):

        required = {
            "date",
            "adj_close",
            "volume",
        }

        if not required.issubset(data.columns):

            return pd.DataFrame()

        data = dates(
            data[
                ["date", "adj_close", "volume"]
            ]
        )

        if data.empty:

            return data

        data["adj_close"] = numeric(
            data["adj_close"]
        )

        data["volume"] = numeric(
            data["volume"]
        )

        data.loc[
            data["volume"] < 0,
            "volume",
        ] = np.nan

        data = data[
            data["adj_close"] > 0
        ]

        if data["date"].duplicated().any():

            note("PRICE_DUPLICATE_DATES")

            data = data.drop_duplicates(
                "date",
                keep=False,
            )

        return data.sort_values(
            "date"
        ).reset_index(drop=True)

    def yahoo_price():

        suffixes = (
            [".TWO", ".TW"]
            if code in OTC_STOCKS
            else [".TW", ".TWO"]
        )

        for suffix in suffixes:

            try:

                ticker = yf.Ticker(
                    code + suffix
                )

                data = ticker.history(
                    start=start,
                    end=normalize_date(
                        pd.Timestamp(end)
                        + pd.Timedelta(days=1)
                    ),
                    auto_adjust=True,
                    actions=False,
                )

                if data.empty:

                    continue

                data = data.reset_index()

                data = data.rename(
                    columns={
                        "Date": "date",
                        "Close": "adj_close",
                        "Volume": "volume",
                    }
                )

                if "date" in data:

                    data["date"] = (
                        pd.to_datetime(data["date"])
                        .dt.strftime("%Y-%m-%d")
                    )

                data = clean_price(data)

                if not data.empty:

                    return data

            except Exception as error:

                note(
                    "YAHOO_FAILED "
                    + type(error).__name__
                )

        return pd.DataFrame()

    price_raw = get(
        "TaiwanStockPriceAdj"
    )

    price = clean_price(
        price_raw.rename(
            columns={
                "close": "adj_close",
                "Trading_Volume": "volume",
            }
        )
    )

    source = "FinMind"

    if price.empty:

        price = yahoo_price()

        source = "Yahoo"

    elif any(
        "TaiwanStockPriceAdj" in w
        and (
            "FAILED" in w
            or "QUOTA_LIMIT" in w
        )
        for w in warnings
    ):

        alternative = yahoo_price()

        if len(alternative) > len(price):

            price = alternative

            source = "Yahoo"

            note(
                "PRICE_SOURCE_REPLACED: "
                "Yahoo has more valid rows"
            )

    if price.empty:

        note("NO_VALID_PRICE")

        return pd.DataFrame(), warnings

    d = price.copy()

    def merge_factor(frame, columns):

        nonlocal d

        if frame.empty:

            note(
                "NO_FACTOR_DATA "
                + ",".join(columns)
            )

            return

        frame = dates(frame)

        if frame.empty:

            return

        if frame["date"].duplicated().any():

            note(
                "FACTOR_DUPLICATE_DATES "
                + ",".join(columns)
            )

            frame = frame.drop_duplicates(
                "date",
                keep=False,
            )

        available = [
            c for c in columns
            if c in frame.columns
        ]

        if not available:

            return

        d = d.merge(
            frame[["date"] + available],
            on="date",
            how="left",
            validate="one_to_one",
        )

    institutional = dates(
        get(
            "TaiwanStockInstitutionalInvestorsBuySell"
        )
    )

    required = {
        "date",
        "name",
        "buy",
        "sell",
    }

    if required.issubset(
        institutional.columns
    ):

        institutional["buy"] = numeric(
            institutional["buy"]
        )

        institutional["sell"] = numeric(
            institutional["sell"]
        )

        institutional["net"] = (
            institutional["buy"]
            - institutional["sell"]
        )

        institutional = institutional.drop_duplicates()

        duplicate = institutional.duplicated(
            ["date", "name"],
            keep=False,
        )

        if duplicate.any():

            note(
                "INSTITUTIONAL_DUPLICATE_KEYS"
            )

            institutional = institutional[
                ~duplicate
            ]

        pivot = institutional.pivot(
            index="date",
            columns="name",
            values="net",
        )

        factors = pd.DataFrame(
            index=pivot.index
        )

        mapping = {
            "Foreign_Investor": "foreign_net",
            "Investment_Trust": "trust_net",
        }

        for original, target in mapping.items():

            if original in pivot.columns:

                factors[target] = pivot[
                    original
                ]

            else:

                note(
                    "MISSING_CATEGORY "
                    + original
                )

        dealer_columns = [
            "Dealer_self",
            "Dealer_Hedging",
        ]

        if all(
            c in pivot.columns
            for c in dealer_columns
        ):

            factors["dealer_net"] = (
                pivot[dealer_columns].sum(
                    axis=1,
                    min_count=2,
                )
            )

        else:

            note(
                "DEALER_COMPONENT_MISSING"
            )

        merge_factor(
            factors.reset_index(),
            [
                "foreign_net",
                "trust_net",
                "dealer_net",
            ],
        )

    else:

        note(
            "INSTITUTIONAL_DATA_UNAVAILABLE"
        )

    margin = dates(
        get(
            "TaiwanStockMarginPurchaseShortSale"
        )
    )

    if not margin.empty:

        margin = margin.rename(
            columns={
                "MarginPurchaseTodayBalance":
                    "margin_balance",
                "ShortSaleTodayBalance":
                    "short_balance",
            }
        )

        columns = [
            "margin_balance",
            "short_balance",
        ]

        for col in columns:

            if col in margin.columns:

                margin[col] = numeric(
                    margin[col]
                )

                margin.loc[
                    margin[col] < 0,
                    col,
                ] = np.nan

        merge_factor(
            margin,
            columns,
        )

    else:

        note("MARGIN_DATA_UNAVAILABLE")

    for col in FACTOR_COLUMNS:

        if col not in d.columns:

            d[col] = np.nan

    d["stock_id"] = code
    d["name"] = name
    d["sector"] = sector
    d["market"] = "TW"
    d["price_source"] = source

    d = d.sort_values(
        "date"
    ).reset_index(drop=True)

    for col in ["volume"] + FACTOR_COLUMNS:

        valid = d[col].notna()

        count = int(valid.sum())

        coverage = (
            round(valid.mean() * 100, 2)
            if len(d) else 0
        )

        first = (
            d.loc[valid, "date"].min()
            if count else None
        )

        last = (
            d.loc[valid, "date"].max()
            if count else None
        )

        note(
            f"{col}: "
            f"{count}/{len(d)} rows; "
            f"coverage={coverage}%; "
            f"first={first}; last={last}"
        )

    complete = d[
        ["volume"] + FACTOR_COLUMNS
    ].notna().all(axis=1)

    note(
        "SIX_FACTOR_COMPLETE="
        + str(
            round(complete.mean() * 100, 2)
        )
        + "%"
    )

    note(
        f"PRICE_SOURCE={source}; "
        f"PRICE_ROWS={len(d)}"
    )

    return d, warnings


def fetch(
    info,
    token="",
    start=START_DATE,
    end=None,
):

    return fetch_stock(
        info,
        token=token,
        start=start,
        end=end,
    )


# END OF TMCFI COLLECTOR V2.1.5
