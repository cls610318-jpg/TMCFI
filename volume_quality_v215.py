import requests
import pandas as pd

VERSION = "2.1.5"

TWSE_URL = (
    "https://www.twse.com.tw"
    "/rwd/zh/afterTrading/STOCK_DAY"
)


def fetch_twse_volume(stock, month):
    r = requests.get(
        TWSE_URL,
        params={
            "date": month + "01",
            "stockNo": str(stock),
            "response": "json",
        },
        timeout=20,
    )
    r.raise_for_status()
    j = r.json()

    if j.get("stat") != "OK":
        raise ValueError(str(j.get("stat")))

    result = {}

    for row in j["data"]:
        y, m, d = row[0].split("/")
        day = pd.Timestamp(
            int(y) + 1911, int(m), int(d)
        ).strftime("%Y-%m-%d")

        volume = int(row[1].replace(",", ""))

        if volume < 0:
            raise ValueError("Invalid volume")

        result[day] = volume

    if not result:
        raise ValueError("No TWSE volume data")

    return result


def fetch_tpex_volume(stock, month):
    import requests
    from datetime import date
    from decimal import Decimal

    month = str(month)
    url = "https://www.tpex.org.tw/www/zh-tw/afterTrading/tradingStock"

    r = requests.get(url, params={
        "code": str(stock),
        "date": f"{month[:4]}/{month[4:6]}/01",
        "response": "json"
    }, timeout=30)

    r.raise_for_status()
    j = r.json()

    if str(j.get("stat")).lower() != "ok":
        raise ValueError("TPEx API failed")

    result = {}

    for t in j.get("tables", []):
        fields = [str(f).replace(" ", "") for f in t.get("fields", [])]

        if "成交張數" not in fields or "日期" not in fields:
            continue

        di = fields.index("日期")
        vi = fields.index("成交張數")

        for row in t.get("data", []):
            y, m, d = map(int, row[di].split("/"))
            day = date(y + 1911, m, d).isoformat()

            if day[:7].replace("-", "") != month:
                raise ValueError("Unexpected month")

            volume = Decimal(str(row[vi]).replace(",", "")) * 1000

            if volume < 0 or volume != int(volume):
                raise ValueError("Invalid volume")

            if day in result:
                raise ValueError("Duplicate date")

            result[day] = int(volume)

    if not result:
        raise ValueError("No TPEx volume data")

    return result


def fetch_official_volume(stock, month):
    from universe import OTC_STOCKS

    stock = str(stock).strip()

    if stock in OTC_STOCKS:
        return fetch_tpex_volume(stock, month)

    return fetch_twse_volume(stock, month)
