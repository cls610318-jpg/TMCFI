
# TMCFI 2.1 - Stock Universe

VERSION = "2.1"

STOCK_GROUPS = {
    "AI電源": {
        "2308": "台達電",
        "2301": "光寶科",
        "3665": "貿聯-KY",
        "6282": "康舒",
        "6121": "新普",
    },
    "重電設備": {
        "1519": "華城",
        "1513": "中興電",
        "1503": "士電",
        "1514": "亞力",
        "1504": "東元",
    },
    "AI伺服器": {
        "2382": "廣達",
        "3231": "緯創",
        "6669": "緯穎",
        "2317": "鴻海",
        "2356": "英業達",
    },
    "半導體": {
        "2330": "台積電",
        "2454": "聯發科",
        "2303": "聯電",
        "3711": "日月光投控",
        "2379": "瑞昱",
    },
    "機器人與自動化": {
        "2049": "上銀",
        "4583": "台灣精銳",
        "2233": "宇隆",
        "4540": "全球傳動",
        "1597": "直得",
    },
    "光通訊與網通": {
        "3450": "聯鈞",
        "3163": "波若威",
        "6442": "光聖",
        "5388": "中磊",
        "2355": "敬鵬",
    },
}

OTC_STOCKS = {"6121", "3163"}

MARKETS = {
    "TW": {
        "name": "台灣",
        "enabled": True,
    },
    "VN": {
        "name": "越南",
        "enabled": False,
    },
}


def get_universe(sector=None):
    result = []

    for group, stocks in STOCK_GROUPS.items():
        if sector is not None and sector != group:
            continue

        for code, name in stocks.items():
            suffix = ".TWO" if code in OTC_STOCKS else ".TW"

            result.append({
                "stock_id": code,
                "name": name,
                "sector": group,
                "market": "TW",
                "symbol": code + suffix,
            })

    return result


def get_stock_ids(sector=None):
    return [
        stock["stock_id"]
        for stock in get_universe(sector)
    ]


def get_sectors():
    return list(STOCK_GROUPS.keys())


def get_stock_count():
    return len(get_universe())


if __name__ == "__main__":
    stocks = get_universe()

    print("TMCFI Version:", VERSION)
    print("Total stocks:", len(stocks))

    for stock in stocks:
        print(
            stock["stock_id"],
            stock["name"],
            stock["sector"],
            stock["symbol"],
        )
