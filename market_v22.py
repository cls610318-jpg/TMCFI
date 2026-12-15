"""Indicators calculated from completed market and stock daily rows."""

import numpy as np
import pandas as pd

from universe import get_stock_info


def market_context(data):
    columns = ["date", "index_close", "market_volume"]
    if not set(columns).issubset(data.columns):
        raise ValueError("大盤資料需要 date、index_close、market_volume")

    market = data[columns].copy()
    market["date"] = pd.to_datetime(market["date"], format="%Y-%m-%d", errors="raise")
    if market["date"].isna().any() or market["date"].duplicated().any():
        raise ValueError("大盤交易日期須有效且不可重複")
    market = market.sort_values("date").reset_index(drop=True)
    measures = ["index_close", "market_volume"]
    market[measures] = market[measures].apply(pd.to_numeric, errors="raise")
    if not (np.isfinite(market[measures]) & market[measures].gt(0)).all().all():
        raise ValueError("大盤指數與股數必須為有限正數，只納入實際交易日")

    market["index_20ma"] = market["index_close"].rolling(20, min_periods=20).mean()
    market["volume_20ma"] = market["market_volume"].rolling(20, min_periods=20).mean()
    market["volume_vs_20ma"] = market["market_volume"] / market["volume_20ma"]
    slope = market["index_20ma"].diff()
    up = market["index_close"].gt(market["index_20ma"]) & slope.gt(0)
    down = market["index_close"].lt(market["index_20ma"]) & slope.lt(0)
    market["market_regime"] = np.select(
        [slope.isna(), up, down], ["資料不足", "偏多", "偏空"], default="盤整"
    )
    return market


def sector_rotation(daily):
    columns = ["date", "stock_id", "sector", "cri"]
    if not set(columns).issubset(daily.columns):
        raise ValueError("日線資料需要 date、stock_id、sector、cri")
    stocks = daily[columns].copy()
    stocks["date"] = pd.to_datetime(stocks["date"], format="%Y-%m-%d", errors="raise")
    if stocks[["date", "stock_id", "sector"]].isna().any().any() or stocks.duplicated(["stock_id", "date"]).any():
        raise ValueError("股票、日期、產業須完整，且同一股票的日期不可重複")
    stocks["cri"] = pd.to_numeric(stocks["cri"], errors="raise")
    if not stocks["cri"].dropna().between(0, 100).all():
        raise ValueError("CRI 必須在 0 與 100 之間")

    old_group = stocks["stock_id"].astype(str).eq("2355") & stocks["sector"].eq("光通訊與網通")
    stocks.loc[old_group, "sector"] = get_stock_info("2355")["sector"]

    stocks = stocks.sort_values(["stock_id", "date"])
    stocks["change_5"] = stocks.groupby("stock_id")["cri"].diff(5)
    return stocks.groupby(["date", "sector"], as_index=False).agg(
        stock_count=("stock_id", "size"),
        valid_cri_count=("cri", "count"),
        equal_weight_cri=("cri", "mean"),
        valid_change_count=("change_5", "count"),
        mean_cri_change_5=("change_5", "mean"),
    )
