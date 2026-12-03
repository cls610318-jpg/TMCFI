# TMCFI 2.1 - Data Collector
import requests
import pandas as pd
import yfinance as yf
from universe import STOCK_GROUPS

VERSION = "2.1.2"
START_DATE = "2019-10-01"
OTC_STOCKS = {"6121", "3163"}


def fetch_stock(info, token="", start=START_DATE):
    warnings = []
    token = (token or "").strip()
    warnings.append("FinMind token: " + ("provided" if token else "missing"))
    if isinstance(info, dict):
        stock = str(info["stock_id"])
        name = info.get("name", stock)
        sector = info.get("sector", "")
    else:
        stock = str(info)
        name, sector = stock, ""
        for group, members in STOCK_GROUPS.items():
            if stock in members:
                name, sector = members[stock], group
                break

    def get(dataset):
        params = {"dataset": dataset, "data_id": stock, "start_date": start}
        if token:
            params["token"] = token
        try:
            r = requests.get("https://api.finmindtrade.com/api/v4/data", params=params, timeout=45)
        except requests.RequestException as e:
            raise ValueError(f"{dataset}: connection {type(e).__name__}") from None
        warnings.append(f"{dataset}: HTTP {r.status_code}")
        if r.status_code != 200:
            raise ValueError(f"{dataset}: HTTP {r.status_code}")
        try:
            result = r.json()
        except ValueError:
            raise ValueError(f"{dataset}: invalid JSON") from None
        status = str(result.get("status"))
        safe_status = status if status.isdigit() and len(status) <= 3 else "unknown"
        if safe_status != "200":
            raise ValueError(f"{dataset}: API status {safe_status}")
        a = pd.DataFrame(result.get("data") or [])
        warnings.append(f"{dataset}: {len(a)} rows")
        if a.empty:
            raise ValueError(f"{dataset}: no data")
        return a

    def dates(a):
        a = a.copy()
        a["date"] = pd.to_datetime(a["date"], errors="coerce").dt.strftime("%Y-%m-%d")
        return a.dropna(subset=["date"])

    def require(a, cols):
        missing = [c for c in cols if c not in a.columns]
        if missing:
            raise ValueError("Missing columns: " + ", ".join(missing))

    def note_error(label, e):
        # Only display controlled messages, never request URLs or raw API bodies.
        msg = str(e) if type(e) is ValueError else ""
        allowed = ("Missing columns:", "TaiwanStock", "No valid price data")
        warnings.append(f"{label}: {msg if msg.startswith(allowed) else type(e).__name__}")

    def clean_price(a):
        require(a, ["date", "adj_close", "volume"])
        a = dates(a[["date", "adj_close", "volume"]])
        for c in ["adj_close", "volume"]:
            a[c] = pd.to_numeric(a[c], errors="coerce")
        a = a.dropna(subset=["adj_close"])
        a = a[a.adj_close > 0].drop_duplicates("date").sort_values("date")
        if a.empty:
            raise ValueError("No valid price data")
        return a

    try:
        d = clean_price(get("TaiwanStockPriceAdj").rename(columns={"close": "adj_close", "Trading_Volume": "volume"}))
        source = "FinMind"
    except Exception as e:
        note_error("FinMind price failed", e)
        d = None
        suffixes = [".TWO", ".TW"] if stock in OTC_STOCKS else [".TW", ".TWO"]
        for suffix in suffixes:
            try:
                y = yf.Ticker(stock + suffix).history(start=start, auto_adjust=True)
                if y.empty:
                    continue
                d = clean_price(y.reset_index().rename(columns={"Date": "date", "Close": "adj_close", "Volume": "volume"}))
                source = "Yahoo Finance"
                break
            except Exception:
                continue
        if d is None:
            raise ValueError("FinMind and Yahoo price download failed") from None
    warnings.append(f"Price source: {source}; {len(d)} rows")

    def merge_factor(d, x, cols):
        x = x.drop_duplicates("date")
        d = d.merge(x[["date"] + cols], on="date", how="left", validate="one_to_one")
        for c in cols:
            warnings.append(f"{c}: matched {d[c].notna().sum()}/{len(d)}; latest={'available' if pd.notna(d[c].iloc[-1]) else 'missing'}")
        return d

    try:
        a = dates(get("TaiwanStockInstitutionalInvestorsBuySell"))
        require(a, ["name", "buy", "sell"])
        a["net"] = pd.to_numeric(a["buy"], errors="coerce") - pd.to_numeric(a["sell"], errors="coerce")
        groups = {"foreign_net": ["Foreign_Investor"], "trust_net": ["Investment_Trust"], "dealer_net": ["Dealer_self", "Dealer_Hedging"]}
        for col, names in groups.items():
            part = a[a["name"].isin(names)]
            warnings.append(f"{col}: {len(part)} source rows")
            if part.empty:
                continue
            x = part.groupby("date")["net"].sum(min_count=1).rename(col).reset_index()
            d = merge_factor(d, x, [col])
    except Exception as e:
        note_error("Institutional data", e)

    try:
        a = dates(get("TaiwanStockMarginPurchaseShortSale"))
        a = a.rename(columns={"MarginPurchaseTodayBalance": "margin_balance", "ShortSaleTodayBalance": "short_balance"})
        for c in ["margin_balance", "short_balance"]:
            if c not in a.columns:
                warnings.append(f"Missing columns: {c}")
                continue
            a[c] = pd.to_numeric(a[c], errors="coerce")
            d = merge_factor(d, a, [c])
    except Exception as e:
        note_error("Margin data", e)

    for col in ["foreign_net", "trust_net", "dealer_net", "margin_balance", "short_balance"]:
        if col not in d.columns:
            d[col] = float("nan")
        d[col] = pd.to_numeric(d[col], errors="coerce")
        if d[col].isna().all():
            warnings.append(f"{col}: unavailable")
    d["stock_id"] = stock
    d["name"] = name
    d["sector"] = sector
    d["market"] = "TW"
    d["price_source"] = source
    # V2.1.5 data quality guard
    cols = ["foreign_net", "trust_net", "dealer_net",
            "margin_balance", "short_balance"]
    from volume_repair_v215 import repair_volume
    d = repair_volume(d, stock, warnings)
    bad = d["volume"].eq(0) & d[cols].isna().all(axis=1)
    if bad.any():
        warnings.append(f"Excluded {int(bad.sum())} suspect zero-volume rows")
        d = d.loc[~bad].copy()
    return d.reset_index(drop=True), warnings


def fetch(stock, token="", start=START_DATE):
    return fetch_stock(stock, token=token, start=start)

# END OF TMCFI COLLECTOR V2.1.2
