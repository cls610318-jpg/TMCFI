import requests
import pandas as pd

def repair_volume(d, stock, warnings):
    d = d.copy()
    cache = {}
    for i in d.index[d["volume"].eq(0)]:
        day = pd.Timestamp(d.at[i, "date"])
        month = day.strftime("%Y%m")
        roc = f"{day.year-1911}/{day:%m/%d}"
        try:
            if month not in cache:
                r = requests.get(
                    "https://www.twse.com.tw/rwd/zh/afterTrading/STOCK_DAY",
                    params={
                        "date": month + "01",
                        "stockNo": stock,
                        "response": "json"
                    },
                    timeout=20
                )
                r.raise_for_status()
                cache[month] = r.json().get("data", [])
            for row in cache[month]:
                if row[0] == roc:
                    vol = int(row[1].replace(",", ""))
                    if vol > 0:
                        d.at[i, "volume"] = vol
                        warnings.append(f"TWSE repaired {stock} {day.date()}: {vol}")
                    break
            if d.at[i, "volume"] == 0:
                warnings.append(f"Unresolved volume: {stock} {day.date()}")
        except Exception as e:
            warnings.append(f"Volume repair failed: {stock} {day.date()}: {e}")
    return d
