import pandas as pd
import time

from volume_quality_v215 import fetch_official_volume


def repair_volume(d, stock, warnings):
    d = d.copy()
    cache = {}
    changed = 0
    missing = 0

    if "volume_original" not in d.columns:
           d["volume_original"] = d["volume"].copy()

  d["volume_source"] = "UNVERIFIED"     
    d["volume_source"] = "UNVERIFIED"

    for i in d.index:
        day = pd.Timestamp(d.at[i, "date"])
        month = day.strftime("%Y%m")
        key = day.strftime("%Y-%m-%d")

        if month not in cache:
            try:
                cache[month] = fetch_official_volume(
                    stock, month
                )
            except Exception as e:
                cache[month] = {}
                warnings.append(
                    f"Official volume failed: {stock} {month}: {e}"
                )
            time.sleep(3)

        value = cache[month].get(key)

        if value is None or value < 0:
            missing += 1
            continue

        old = d.at[i, "volume"]

        from universe import OTC_STOCKS
        source = str(d.at[i, "price_source"]) if "price_source" in d.columns else ""

        if (
            str(stock).strip() in OTC_STOCKS
            and source == "FinMind"
            and pd.notna(old)
            and old > 0
            and abs(old - value) <= 500
        ):
            d.at[i, "volume_source"] = "FINMIND_VERIFIED"
            continue

        if pd.isna(old) or old != value:
            changed += 1

        d.at[i, "volume"] = value
        d.at[i, "volume_source"] = "OFFICIAL"

    warnings.append(
        f"Volume audit {stock}: changed={changed}, missing={missing}"
    )

    return d
