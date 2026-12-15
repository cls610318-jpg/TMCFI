
# TMCFI 2.1.5 - Stock Universe
# Taiwan Multi-Factor Capital Flow Index
# Research Universe: 100 Stocks

VERSION = "2.1.5"

STOCK_GROUPS = {

    "AI電源": {
        "2308": "台達電",
        "2301": "光寶科",
        "3665": "貿聯-KY",
        "6282": "康舒",
        "6121": "新普",
        "6412": "群電",
        "6409": "旭隼",
        "3015": "全漢",
        "2420": "新巨",
        "3023": "信邦",
    },

    "重電設備": {
        "1519": "華城",
        "1513": "中興電",
        "1503": "士電",
        "1514": "亞力",
        "1504": "東元",
        "1605": "華新",
        "1609": "大亞",
        "1612": "宏泰",
        "1618": "合機",
        "1608": "華榮",
    },

    "AI伺服器": {
        "2382": "廣達",
        "3231": "緯創",
        "6669": "緯穎",
        "2317": "鴻海",
        "2356": "英業達",
        "2376": "技嘉",
        "2357": "華碩",
        "3706": "神達",
        "8210": "勤誠",
        "3013": "晟銘電",
    },

    "半導體": {
        "2330": "台積電",
        "2454": "聯發科",
        "2303": "聯電",
        "3711": "日月光投控",
        "2379": "瑞昱",
        "3034": "聯詠",
        "3443": "創意",
        "3661": "世芯-KY",
        "3529": "力旺",
        "5274": "信驊",
    },

    "機器人與自動化": {
        "2049": "上銀",
        "4583": "台灣精銳",
        "2233": "宇隆",
        "4540": "全球傳動",
        "1597": "直得",
        "1536": "和大",
        "4576": "大銀微系統",
        "4585": "達明",
        "2359": "所羅門",
        "6166": "凌華",
    },

    "光通訊與網通": {
        "3450": "聯鈞",
        "3163": "波若威",
        "6442": "光聖",
        "5388": "中磊",
        "2345": "智邦",
        "6285": "啟碁",
        "2419": "仲琦",
        "3596": "智易",
        "4906": "正文",
    },

    "矽光子與CPO": {
        "3363": "上詮",
        "3234": "光環",
        "4979": "華星光",
        "3081": "聯亞",
        "4991": "環宇-KY",
        "4977": "眾達-KY",
        "6451": "訊芯-KY",
        "4908": "前鼎",
        "6426": "統新",
        "3169": "亞信",
    },

    "PCB與散熱": {
        "2355": "敬鵬",
        "3017": "奇鋐",
        "3324": "雙鴻",
        "3653": "健策",
        "2421": "建準",
        "3037": "欣興",
        "8046": "南電",
        "3189": "景碩",
        "2368": "金像電",
        "2383": "台光電",
        "6274": "台燿",
    },

    "金融產業": {
        "2881": "富邦金",
        "2882": "國泰金",
        "2886": "兆豐金",
        "2891": "中信金",
        "2884": "玉山金",
        "2892": "第一金",
        "2880": "華南金",
        "2885": "元大金",
        "2887": "台新新光金",
        "5880": "合庫金",
    },

    "傳統產業": {
        "1101": "台泥",
        "1102": "亞泥",
        "1216": "統一",
        "1301": "台塑",
        "1303": "南亞",
        "1326": "台化",
        "2002": "中鋼",
        "2603": "長榮",
        "2609": "陽明",
        "2615": "萬海",
    },
}


# Taipei Exchange stocks
# Yahoo Finance suffix: .TWO

OTC_STOCKS = {
    "6121",
    "3529",
    "5274",
    "3163",
    "3363",
    "3234",
    "4979",
    "3081",
    "4991",
    "4908",
    "3169",
    "3324",
    "6274",
}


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


# Market benchmark symbols

MARKET_BENCHMARKS = {
    "TW": "^TWII",
    "VN": "^VNINDEX",
}


def get_universe(sector=None):

    result = []

    for group, stocks in STOCK_GROUPS.items():

        if sector is not None and sector != group:
            continue

        for code, name in stocks.items():

            suffix = (
                ".TWO"
                if code in OTC_STOCKS
                else ".TW"
            )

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


def get_sector_counts():

    return {
        sector: len(stocks)
        for sector, stocks in STOCK_GROUPS.items()
    }


def get_stock_info(stock_id):

    stock_id = str(stock_id)

    for stock in get_universe():

        if stock["stock_id"] == stock_id:

            return stock

    return None


def get_symbol(stock_id):

    stock = get_stock_info(stock_id)

    if stock is None:
        return None

    return stock["symbol"]


def get_benchmark(market="TW"):

    return MARKET_BENCHMARKS.get(market)


def validate_universe():

    stocks = get_universe()

    codes = [
        stock["stock_id"]
        for stock in stocks
    ]

    duplicates = sorted({
        code
        for code in codes
        if codes.count(code) > 1
    })

    unknown_otc = sorted(
        OTC_STOCKS - set(codes)
    )

    invalid_codes = [
        code
        for code in codes
        if len(code) != 4 or not code.isdigit()
    ]

    counts = get_sector_counts()
    corrected_sector_counts = {"光通訊與網通": 9, "PCB與散熱": 11}

    invalid_sectors = [
        sector
        for sector, count in counts.items()
        if count != corrected_sector_counts.get(sector, 10)
    ]

    valid = (
        len(codes) == 100
        and len(counts) == 10
        and not duplicates
        and not unknown_otc
        and not invalid_codes
        and not invalid_sectors
    )

    return {
        "version": VERSION,
        "total_stocks": len(codes),
        "unique_stocks": len(set(codes)),
        "total_sectors": len(counts),
        "listed_stocks": sum(
            code not in OTC_STOCKS
            for code in codes
        ),
        "otc_stocks": sum(
            code in OTC_STOCKS
            for code in codes
        ),
        "duplicates": duplicates,
        "unknown_otc": unknown_otc,
        "invalid_codes": invalid_codes,
        "invalid_sectors": invalid_sectors,
        "sector_counts": counts,
        "valid": valid,
    }


if __name__ == "__main__":

    report = validate_universe()

    print("=" * 50)
    print("TMCFI Version:", VERSION)
    print("Total stocks:", report["total_stocks"])
    print("Unique stocks:", report["unique_stocks"])
    print("Total sectors:", report["total_sectors"])
    print("Listed stocks:", report["listed_stocks"])
    print("OTC stocks:", report["otc_stocks"])
    print("Duplicates:", report["duplicates"])
    print("Universe valid:", report["valid"])
    print("=" * 50)

    for sector, count in get_sector_counts().items():

        print(sector, count)

    print("=" * 50)

    for stock in get_universe():

        print(
            stock["stock_id"],
            stock["name"],
            stock["sector"],
            stock["symbol"],
        )

    if not report["valid"]:

        raise ValueError(
            "Stock universe validation failed"
        )


# END OF TMCFI UNIVERSE V2.1.5
