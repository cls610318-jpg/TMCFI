"""Load the exchange's FMTQIK OpenAPI market report."""

from datetime import date
import re

import pandas as pd
import requests

from market_v22 import market_context


FMTQIK = "https://openapi.twse.com.tw/v1/exchangeReport/FMTQIK"


def parse_fmtqik(payload):
    if not isinstance(payload, list) or not payload:
        raise ValueError("證交所行情沒有有效交易日")

    rows = []
    for item in payload:
        if not isinstance(item, dict) or not {"Date", "TAIEX", "TradeVolume"} <= item.keys():
            raise ValueError("證交所行情缺少日期、加權指數或成交股數")
        raw = str(item["Date"])
        if not re.fullmatch(r"[0-9]{7}", raw):
            raise ValueError("證交所日期不是預期的民國年月日格式")
        session = date(int(raw[:3]) + 1911, int(raw[3:5]), int(raw[5:]))
        rows.append({"date": session.isoformat(),
                     "index_close": str(item["TAIEX"]).replace(",", ""),
                     "market_volume": str(item["TradeVolume"]).replace(",", "")})
    core = ["date", "index_close", "market_volume"]
    return market_context(pd.DataFrame(rows))[core]


def fetch_fmtqik():
    response = requests.get(FMTQIK, timeout=(4, 10))
    response.raise_for_status()
    return parse_fmtqik(response.json())
