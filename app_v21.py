
# TMCFI 2.1.4 - Research Dashboard

import inspect
from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd
import numpy as np
import streamlit as st

from universe import STOCK_GROUPS
import collector_v21 as collector
from factors_v21 import calculate_all

from cri_v21 import (
    calculate_cri,
    calculate_weekly,
    latest_ranking,
    DEFAULT_WEIGHTS,
    DEFAULT_DIRECTIONS,
)

from backtest_v21 import run_backtest

from optimizer_v21 import (
    optimize,
    select_candidates,
    parameter_heatmap,
)

from validation_v21 import run_validation


VERSION = "2.1.4"

TODAY = datetime.now(
    ZoneInfo("Asia/Taipei")
).date()

WARMUP_DAYS = 180

FACTOR_COLUMNS = [
    "volume",
    "foreign_net",
    "trust_net",
    "dealer_net",
    "margin_balance",
    "short_balance",
]

LABELS = {
    "foreign": "外資",
    "trust": "投信",
    "dealer": "自營商",
    "volume": "成交量",
    "margin": "融資",
    "short": "融券",
}

st.set_page_config(
    page_title="TMCFI " + VERSION,
    page_icon="📊",
    layout="wide",
)

st.title("TMCFI " + VERSION)

st.caption(
    "台股跨股票多因子資金動能研究系統"
)

st.info(
    "本平台提供歷史資料研究，"
    "CRI尚未證實具備穩定預測能力。"
)

stocks = {}
sectors = {}

for sector, members in STOCK_GROUPS.items():
    for code, name in members.items():
        stocks[str(code)] = name
        sectors[str(code)] = sector


def show_table(data):
    if data is None or data.empty:
        st.info("目前沒有可顯示資料")
        return

    st.dataframe(
        data,
        use_container_width=True,
    )


def download(data, filename):
    if data is None or data.empty:
        return

    st.download_button(
        label="下載 " + filename,
        data=data.to_csv(
            index=False
        ).encode("utf-8-sig"),
        file_name=filename,
        mime="text/csv",
        key="download_" + filename,
    )


def clear_results():
    for key in [
        "raw",
        "normalized",
        "quality",
        "daily",
        "weekly",
        "ranking",
        "diagnostics",
        "backtest",
        "optimization",
        "validation",
        "cri_settings",
        "research_signature",
        "backtest_signature",
        "optimization_signature",
        "validation_signature",
    ]:
        st.session_state.pop(key, None)


def prepare_history(data):
    data = data.copy()

    required = {
        "stock_id",
        "date",
        "adj_close",
        "volume",
    }

    if not required.issubset(data.columns):
        raise ValueError(
            "歷史資料缺少必要欄位"
        )

    data["stock_id"] = (
        data["stock_id"].astype(str)
    )

    data["date"] = pd.to_datetime(
        data["date"],
        errors="coerce",
    ).dt.strftime("%Y-%m-%d")

    data = data.dropna(
        subset=["date"]
    )

    for col in [
        "adj_close"
    ] + FACTOR_COLUMNS:

        if col not in data.columns:
            data[col] = np.nan

        data[col] = pd.to_numeric(
            data[col],
            errors="coerce",
        )

        data[col] = data[col].replace(
            [np.inf, -np.inf],
            np.nan,
        )

    data = data[
        data["adj_close"] > 0
    ]

    if data.duplicated(
        ["stock_id", "date"]
    ).any():
        raise ValueError(
            "歷史資料存在重複股票日期"
        )

    data["name"] = (
        data["stock_id"]
        .map(stocks)
        .fillna(data["stock_id"])
    )

    data["sector"] = (
        data["stock_id"]
        .map(sectors)
        .fillna("")
    )

    data["market"] = "TW"

    return data.sort_values(
        ["stock_id", "date"]
    ).reset_index(drop=True)


def date_filter(data, start, end):
    if data is None or data.empty:
        return pd.DataFrame()

    dates = pd.to_datetime(
        data["date"],
        errors="coerce",
    )

    return data.loc[
        (dates >= pd.Timestamp(start))
        & (dates <= pd.Timestamp(end))
    ].copy()


def collect_single(code, token, start, end):

    fn = None

    for name in ["fetch_stock", "fetch"]:

        candidate = getattr(
            collector, name, None
        )

        if callable(candidate):
            fn = candidate
            break

    if fn is None:
        raise ValueError(
            "找不到資料下載函式"
        )

    signature = inspect.signature(fn)

    kwargs = {}

    if "token" in signature.parameters:
        kwargs["token"] = token

    if "start" in signature.parameters:
        kwargs["start"] = str(start)

    elif "start_date" in signature.parameters:
        kwargs["start_date"] = str(start)

    if "end" in signature.parameters:
        kwargs["end"] = str(end)

    elif "end_date" in signature.parameters:
        kwargs["end_date"] = str(end)

    result = fn(code, **kwargs)

    warnings = []

    if isinstance(result, tuple):
        data = result[0]

        if len(result) > 1:
            warnings = result[1]

    else:
        data = result

    if not isinstance(data, pd.DataFrame):
        raise ValueError(
            "下載結果不是DataFrame"
        )

    if data.empty:
        raise ValueError("沒有歷史資料")

    data = data.copy()

    data["stock_id"] = str(code)

    data = prepare_history(data)

    data = date_filter(
        data, start, end
    )

    if data.empty:
        raise ValueError(
            "指定期間沒有有效股價資料"
        )

    return data, warnings


def make_diagnostics(history, daily):

    rows = []

    for code, h in history.groupby(
        "stock_id"
    ):

        h = h.sort_values("date")

        g = daily[
            daily["stock_id"].astype(str)
            == str(code)
        ].sort_values("date")

        valid = g.dropna(
            subset=["cri"]
        )

        latest_price = str(
            h["date"].max()
        )[:10]

        latest_cri = (
            str(valid["date"].max())[:10]
            if not valid.empty
            else None
        )

        delay = None

        if latest_cri is not None:

            delay = int(
                (
                    pd.to_datetime(h["date"])
                    > pd.Timestamp(latest_cri)
                ).sum()
            )

        row = {
            "stock_id": code,
            "name": stocks.get(code, code),
            "first_date": str(
                h["date"].min()
            )[:10],
            "latest_price_date": latest_price,
            "price_rows": len(h),
            "valid_cri_rows": len(valid),
            "latest_valid_cri_date": latest_cri,
            "delay_trading_rows": delay,
        }

        for col in FACTOR_COLUMNS:

            row[col + "_coverage"] = (
                round(
                    h[col].notna().mean() * 100,
                    2,
                )
                if col in h.columns
                else 0.0
            )

        for col in [
            "cri_5ma",
            "cri_20ma",
            "cri_change_5",
            "cri_change_10",
            "cri_change_20",
        ]:

            row[col + "_valid_rows"] = (
                int(g[col].notna().sum())
                if col in g.columns
                else 0
            )

            row[col + "_latest_valid"] = (
                bool(
                    pd.notna(
                        valid.iloc[-1][col]
                    )
                )
                if (
                    not valid.empty
                    and col in valid.columns
                )
                else False
            )

        if len(valid) < 20:

            row["status"] = (
                "有效CRI不足20筆"
            )

        elif not row[
            "cri_20ma_latest_valid"
        ]:

            row["status"] = (
                "需檢查CRI連續性或均線計算"
            )

        elif delay and delay > 0:

            row["status"] = (
                "最新CRI落後股價"
            )

        else:

            row["status"] = (
                "基本檢查正常"
            )

        rows.append(row)

    return pd.DataFrame(rows)


with st.sidebar:

    st.header("研究設定")

    token = st.text_input(
        "FinMind Token",
        type="password",
    )

    if not token:
        try:
            token = st.secrets.get(
                "FINMIND_TOKEN", ""
            )
        except Exception:
            token = ""

    st.subheader("歷史資料研究期間")

    period = st.selectbox(
        "快速選擇期間",
        [
            "自訂研究期間",
            "最近3個月",
            "最近6個月",
            "最近1年",
            "最近3年",
            "完整歷史2020年至今",
        ],
    )

    offsets = {
        "最近3個月": 3,
        "最近6個月": 6,
        "最近1年": 12,
        "最近3年": 36,
    }

    if period == "自訂研究期間":

        start_date = st.date_input(
            "研究開始日期",
            value=pd.Timestamp(
                "2025-01-01"
            ).date(),
            max_value=TODAY,
        )

        end_date = st.date_input(
            "研究結束日期",
            value=TODAY,
            max_value=TODAY,
        )

    elif period in offsets:

        start_date = (
            pd.Timestamp(TODAY)
            - pd.DateOffset(
                months=offsets[period]
            )
        ).date()

        end_date = TODAY

    else:

        start_date = pd.Timestamp(
            "2020-01-01"
        ).date()

        end_date = TODAY

    valid_period = (
        start_date <= end_date
    )

    if not valid_period:

        st.error(
            "開始日期不可晚於結束日期"
        )

    warmup_start = (
        pd.Timestamp(start_date)
        - pd.Timedelta(
            days=WARMUP_DAYS
        )
    ).date()

    st.write(
        "研究期間：",
        str(start_date),
        "～",
        str(end_date),
    )

    st.caption(
        "前置計算資料開始日："
        + str(warmup_start)
    )

    st.divider()

    mode = st.radio(
        "股票研究範圍",
        [
            "三檔功能測試",
            "全部股票",
            "自選股票",
        ],
    )

    if mode == "三檔功能測試":

        selected = [
            code for code in
            ["2308", "2301", "2355"]
            if code in stocks
        ]

    elif mode == "全部股票":

        selected = list(stocks)

    else:

        selected = st.multiselect(
            "選擇研究股票",
            options=list(stocks),
            default=[
                c for c in ["2308"]
                if c in stocks
            ],
            format_func=lambda x:
                x + " " + stocks[x],
        )

    st.write(
        "研究股票數量：",
        len(selected),
    )

    st.divider()

    st.subheader("CRI 權重")

    weights = {}

    for key, value in DEFAULT_WEIGHTS.items():

        weights[key] = st.slider(
            LABELS.get(key, key),
            0, 100, int(value), 5,
            key="weight_" + key,
        )

    total_weight = sum(
        weights.values()
    )

    st.write(
        "權重合計：",
        total_weight,
        "%",
    )

    if total_weight != 100:

        st.warning(
            "權重合計必須等於100%"
        )

    directions = {}

    with st.expander("因子方向"):

        for key, value in (
            DEFAULT_DIRECTIONS.items()
        ):

            directions[key] = st.selectbox(
                LABELS.get(key, key),
                options=[1, -1],
                index=0 if value == 1 else 1,
                key="direction_" + key,
            )

    coverage = st.slider(
        "最低CRI資料完整度",
        50, 100, 70, 5,
    ) / 100

    st.divider()

    st.subheader("回測參數")

    before = st.number_input(
        "前期交易日",
        5, 120, 20, 5,
    )

    fall = st.number_input(
        "前期跌幅%",
        1, 50, 10,
    )

    after = st.number_input(
        "後期交易日",
        5, 120, 20, 5,
    )

    rise = st.number_input(
        "後期漲幅%",
        1, 50, 8,
    )

    threshold = st.slider(
        "CRI門檻",
        0, 100, 60,
    )

    lag = st.slider(
        "Lag延遲交易日",
        0, 20, 5,
    )

    cooldown = st.number_input(
        "事件最小間隔",
        0, 240, 20,
    )

    cost = st.number_input(
        "模擬交易成本%",
        0.0, 5.0, 0.6, 0.1,
    )


current_settings = {
    "weights": dict(weights),
    "directions": dict(directions),
    "coverage": coverage,
}

research_signature = (
    tuple(sorted(selected)),
    str(start_date),
    str(end_date),
)

backtest_signature = (
    int(before),
    int(after),
    float(fall),
    float(rise),
    float(threshold),
    int(lag),
    int(cooldown),
    float(cost),
)

optimization_signature = (
    int(before),
    int(after),
    float(fall),
    float(rise),
    int(cooldown),
    float(cost),
)


tabs = st.tabs([
    "資料管理",
    "CRI趨勢",
    "股票排名",
    "歷史回測",
    "參數最佳化",
    "樣本外驗證",
    "資料下載",
])


with tabs[0]:

    st.header("歷史資料管理")

    st.caption(
        "Collector版本："
        + str(
            getattr(
                collector,
                "VERSION",
                "unknown",
            )
        )
    )

    st.write(
        "正式研究期間：",
        str(start_date),
        "～",
        str(end_date),
    )

    st.write(
        "含前置資料下載期間：",
        str(warmup_start),
        "～",
        str(end_date),
    )

    uploaded = st.file_uploader(
        "或上傳歷史CSV",
        type=["csv"],
    )

    if st.button(
        "開始下載股票資料",
        type="primary",
        disabled=(
            not bool(selected)
            or not valid_period
        ),
    ):

        frames = []
        reports = []

        clear_results()

        st.session_state.pop(
            "history", None
        )

        st.session_state.pop(
            "history_signature", None
        )

        bar = st.progress(0)
        status = st.empty()

        for i, code in enumerate(selected):

            status.text(
                "正在下載 "
                + code + " "
                + stocks[code]
            )

            try:

                d, warnings = collect_single(
                    code,
                    token,
                    warmup_start,
                    end_date,
                )

                frames.append(d)

                reports.append({
                    "stock_id": code,
                    "name": stocks[code],
                    "rows": len(d),
                    "first_date": d["date"].min(),
                    "last_date": d["date"].max(),
                    "status": "OK",
                    "warnings": str(warnings),
                })

            except Exception as error:

                reports.append({
                    "stock_id": code,
                    "name": stocks[code],
                    "status": "FAILED",
                    "warnings":
                        type(error).__name__,
                })

            bar.progress(
                (i + 1) / len(selected)
            )

        st.session_state[
            "collection_report"
        ] = pd.DataFrame(reports)

        if frames:

            st.session_state["history"] = (
                pd.concat(
                    frames,
                    ignore_index=True,
                )
            )

            st.session_state[
                "history_signature"
            ] = research_signature

            if len(frames) < len(selected):

                status.warning(
                    "部分股票下載失敗，"
                    "排名僅包含成功股票"
                )

            else:

                status.success(
                    "下載程序完成"
                )

        else:

            status.error(
                "全部股票下載失敗"
            )

    if uploaded is not None:

        if st.button(
            "讀取上傳CSV",
            disabled=not valid_period,
        ):

            try:

                h = pd.read_csv(
                    uploaded,
                    dtype={
                        "stock_id": str
                    },
                )

                h = prepare_history(h)

                h = h[
                    h["stock_id"].isin(
                        selected
                    )
                ]

                h = date_filter(
                    h,
                    warmup_start,
                    end_date,
                )

                if h.empty:

                    raise ValueError(
                        "CSV沒有符合研究設定的資料"
                    )

                clear_results()

                st.session_state.pop(
                    "collection_report", None
                )

                st.session_state[
                    "history"
                ] = h

                st.session_state[
                    "history_signature"
                ] = research_signature

                st.success(
                    "CSV讀取完成"
                )

            except Exception as error:

                st.error(str(error))

    show_table(
        st.session_state.get(
            "collection_report"
        )
    )

    history = st.session_state.get(
        "history"
    )

    history_match = (
        st.session_state.get(
            "history_signature"
        )
        == research_signature
    )

    if history is not None:

        if not history_match:

            st.warning(
                "股票或研究期間已變更，"
                "請重新下載或讀取CSV"
            )

        h_research = date_filter(
            history,
            start_date,
            end_date,
        )

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "含前置資料筆數",
            len(history),
        )

        c2.metric(
            "正式研究資料筆數",
            len(h_research),
        )

        c3.metric(
            "取得股票數",
            h_research[
                "stock_id"
            ].nunique(),
        )

        st.write(
            "實際資料範圍：",
            str(history["date"].min()),
            "～",
            str(history["date"].max()),
        )

        show_table(
            h_research.tail(20)
        )

        if st.button(
            "計算多因子及CRI",
            disabled=(
                total_weight != 100
                or not history_match
                or not valid_period
                or h_research.empty
            ),
        ):

            clear_results()

            try:

                with st.spinner(
                    "計算多因子及資金動能..."
                ):

                    raw, normalized, quality = (
                        calculate_all(history)
                    )

                    daily_full = calculate_cri(
                        normalized,
                        weights=weights,
                        directions=directions,
                        min_coverage=coverage,
                    )

                    weekly_full = calculate_weekly(
                        daily_full
                    )

                    daily = date_filter(
                        daily_full,
                        start_date,
                        end_date,
                    )

                    weekly = date_filter(
                        weekly_full,
                        start_date,
                        end_date,
                    )

                    ranking = latest_ranking(
                        daily
                    )

                    diagnostics = make_diagnostics(
                        h_research,
                        daily,
                    )

                    st.session_state.update({
                        "raw": raw,
                        "normalized": normalized,
                        "quality": quality,
                        "daily": daily,
                        "weekly": weekly,
                        "ranking": ranking,
                        "diagnostics": diagnostics,
                        "cri_settings":
                            current_settings,
                        "research_signature":
                            research_signature,
                    })

                if (
                    daily.empty
                    or daily["cri"].notna().sum()
                    == 0
                ):

                    st.warning(
                        "沒有有效CRI資料"
                    )

                else:

                    st.success(
                        "CRI計算程序完成"
                    )

            except Exception as error:

                st.error(str(error))

    st.subheader("因子資料品質")

    show_table(
        st.session_state.get("quality")
    )

    st.subheader("歷史資料及CRI診斷")

    diagnostics = st.session_state.get(
        "diagnostics"
    )

    show_table(diagnostics)

    if (
        diagnostics is not None
        and not diagnostics.empty
    ):

        for _, row in diagnostics.iterrows():

            if not row[
                "cri_20ma_latest_valid"
            ]:

                st.warning(
                    str(row["stock_id"])
                    + " "
                    + str(row["name"])
                    + "：20日CRI均線尚無有效最新值"
                )

    download(
        diagnostics,
        "diagnostics_v214.csv",
    )


daily = st.session_state.get(
    "daily",
    pd.DataFrame(),
)

weekly = st.session_state.get(
    "weekly",
    pd.DataFrame(),
)

settings_match = (
    current_settings
    == st.session_state.get(
        "cri_settings"
    )
    and research_signature
    == st.session_state.get(
        "research_signature"
    )
    and valid_period
)

if not daily.empty and not settings_match:

    st.warning(
        "研究設定已變更，"
        "目前顯示的是舊研究結果。"
        "請回資料管理重新計算。"
    )

    daily = pd.DataFrame()
    weekly = pd.DataFrame()

ready = (
    not daily.empty
    and settings_match
    and "cri" in daily.columns
    and daily["cri"].notna().any()
)


with tabs[1]:

    st.header("CRI資金動能趨勢")

    if ready:

        codes = sorted(
            daily["stock_id"]
            .astype(str).unique()
        )

        code = st.selectbox(
            "研究股票",
            codes,
            format_func=lambda x:
                x + " " + stocks.get(x, ""),
        )

        g = daily[
            daily["stock_id"].astype(str)
            == code
        ].sort_values("date")

        valid = g.dropna(
            subset=["cri"]
        )

        c1, c2, c3 = st.columns(3)

        if valid.empty:

            c1.metric(
                "最新有效CRI",
                "資料不足",
            )

        else:

            latest = valid.iloc[-1]

            c1.metric(
                "最新有效CRI",
                f"{latest['cri']:.2f}",
            )

            c2.metric(
                "資料完整度",
                f"{latest['cri_coverage']:.1%}",
            )

            st.write(
                "最新有效CRI日期：",
                str(latest["date"])[:10],
            )

            delay = (
                pd.to_datetime(g["date"])
                > pd.Timestamp(latest["date"])
            ).sum()

            if delay > 0:

                st.warning(
                    f"CRI落後股價資料"
                    f"{delay}筆交易日"
                )

        c3.metric(
            "有效CRI筆數",
            len(valid),
        )

        st.write(
            "最新股價日期：",
            str(g["date"].max())[:10],
        )

        st.subheader("股價走勢")

        st.line_chart(
            g.set_index("date")[
                ["adj_close"]
            ]
        )

        st.subheader("每日資金動能")

        cols = [
            c for c in [
                "cri",
                "cri_5ma",
                "cri_20ma",
            ]
            if c in g.columns
        ]

        st.line_chart(
            g.set_index("date")[cols]
        )

        if not weekly.empty:

            w = weekly[
                weekly["stock_id"]
                .astype(str) == code
            ]

            cols = [
                c for c in [
                    "cri_weekly",
                    "cri_weekly_4ma",
                ]
                if c in w.columns
            ]

            if not w.empty and cols:

                st.subheader(
                    "每週資金動能"
                )

                st.line_chart(
                    w.set_index("date")[cols]
                )

                st.caption(
                    "最近一週可能尚未結束"
                )

    else:

        st.info(
            "請先下載並計算有效CRI"
        )


with tabs[2]:

    st.header("跨股票CRI排名")

    ranking = st.session_state.get(
        "ranking",
        pd.DataFrame(),
    )

    if ready and not ranking.empty:

        columns = [
            "rank",
            "stock_id",
            "name",
            "sector",
            "date",
            "cri",
            "cri_change_5",
            "cri_change_20",
            "cri_coverage",
            "stale_data",
            "cri_status",
        ]

        show_table(
            ranking.reindex(
                columns=columns
            )
        )

        download(
            ranking,
            "ranking_v21.csv",
        )

    else:

        st.info("請先計算CRI")


with tabs[3]:

    st.header("跨股票歷史事件回測")

    if st.button(
        "執行歷史回測",
        disabled=not ready,
    ):

        st.session_state.pop(
            "backtest", None
        )

        try:

            with st.spinner(
                "回測計算中..."
            ):

                result = run_backtest(
                    daily,
                    before=int(before),
                    after=int(after),
                    fall=float(fall),
                    rise=float(rise),
                    threshold=float(threshold),
                    lag=int(lag),
                    cooldown=int(cooldown),
                    cost=float(cost),
                )

                st.session_state[
                    "backtest"
                ] = result

                st.session_state[
                    "backtest_signature"
                ] = backtest_signature

        except Exception as error:

            st.error(str(error))

    if (
        ready
        and "backtest" in st.session_state
        and st.session_state.get(
            "backtest_signature"
        ) == backtest_signature
    ):

        events, summary, by_stock, by_sector = (
            st.session_state["backtest"]
        )

        st.subheader("整體回測")
        show_table(summary)

        st.subheader("個別股票")
        show_table(by_stock)

        st.subheader("產業比較")
        show_table(by_sector)

        st.subheader("事件明細")
        show_table(events)

    elif "backtest" in st.session_state:

        st.info(
            "請依目前參數重新執行回測"
        )


grid = {
    "before": [int(before)],
    "after": [int(after)],
    "fall": [float(fall)],
    "rise": [float(rise)],
    "threshold": list(range(40, 91, 5)),
    "lag": list(range(21)),
}


training_ready = False

if ready:

    dates = pd.to_datetime(
        daily["date"],
        errors="coerce",
    )

    training = daily.loc[
        (dates >= "2020-01-01")
        & (dates <= "2023-12-31")
    ].dropna(subset=["cri"])

    years = set(
        pd.to_datetime(
            training["date"]
        ).dt.year
    )

    training_ready = (
        start_date
        <= pd.Timestamp(
            "2020-01-01"
        ).date()
        and end_date
        >= pd.Timestamp(
            "2023-12-31"
        ).date()
        and {2020, 2021, 2022, 2023}
        .issubset(years)
    )


with tabs[4]:

    st.header("參數最佳化")

    st.caption(
        "固定事件定義，"
        "搜尋231組CRI門檻與Lag參數。"
        "使用2020至2023年訓練資料。"
    )

    if not training_ready:

        st.warning(
            "缺少2020至2023年訓練期間資料。"
            "請選擇完整歷史後重新計算。"
        )

    if st.button(
        "執行參數最佳化",
        disabled=not training_ready,
    ):

        st.session_state.pop(
            "optimization", None
        )

        bar = st.progress(0)

        def update_progress(done, total):

            if total > 0:

                bar.progress(
                    min(1.0, done / total)
                )

        try:

            results = optimize(
                daily,
                grid=grid,
                cooldown=int(cooldown),
                cost=float(cost),
                progress=update_progress,
            )

            candidates = select_candidates(
                results
            )

            heatmap = parameter_heatmap(
                results,
                before=int(before),
                after=int(after),
                fall=float(fall),
                rise=float(rise),
            )

            st.session_state[
                "optimization"
            ] = (
                results,
                candidates,
                heatmap,
            )

            st.session_state[
                "optimization_signature"
            ] = optimization_signature

            bar.progress(1.0)

            st.success(
                "參數搜尋完成"
            )

        except Exception as error:

            st.error(str(error))

    if (
        training_ready
        and "optimization" in st.session_state
        and st.session_state.get(
            "optimization_signature"
        ) == optimization_signature
    ):

        results, candidates, heatmap = (
            st.session_state["optimization"]
        )

        st.subheader("候選研究參數")
        show_table(candidates)

        if candidates.empty:

            st.warning(
                "沒有符合樣本及績效條件"
                "的候選參數"
            )

        st.subheader("參數評分矩陣")

        if not heatmap.empty:

            st.dataframe(
                heatmap,
                use_container_width=True,
            )

        st.subheader("全部參數結果")
        show_table(results)


validation_ready = False

if training_ready:

    valid_dates = pd.to_datetime(
        daily.loc[
            daily["cri"].notna(),
            "date",
        ]
    )

    validation_ready = (
        {2024, 2025, 2026}.issubset(
            set(valid_dates.dt.year)
        )
    )


with tabs[5]:

    st.header("樣本外驗證")

    st.caption(
        "2024、2025及2026年度"
        "逐期向前驗證。"
    )

    if not validation_ready:

        st.warning(
            "請先下載2020年至2026年"
            "研究資料並計算CRI"
        )

    if st.button(
        "執行樣本外驗證",
        disabled=not validation_ready,
    ):

        st.session_state.pop(
            "validation", None
        )

        bar = st.progress(0)

        def validation_progress(done, total):

            if total > 0:

                bar.progress(
                    min(1.0, done / total)
                )

        try:

            with st.spinner(
                "逐期訓練及驗證..."
            ):

                result = run_validation(
                    daily,
                    grid=grid,
                    cooldown=int(cooldown),
                    cost=float(cost),
                    progress=validation_progress,
                )

                st.session_state[
                    "validation"
                ] = result

                st.session_state[
                    "validation_signature"
                ] = optimization_signature

            bar.progress(1.0)

            st.success(
                "驗證程序完成"
            )

        except Exception as error:

            st.error(str(error))

    if (
        validation_ready
        and "validation" in st.session_state
        and st.session_state.get(
            "validation_signature"
        ) == optimization_signature
    ):

        reports, events, candidates, summary = (
            st.session_state["validation"]
        )

        st.subheader("整體驗證摘要")
        show_table(summary)

        st.subheader("各年度驗證結果")
        show_table(reports)

        st.subheader("各輪選定參數")
        show_table(candidates)

        st.subheader("樣本外事件")
        show_table(events)


with tabs[6]:

    st.header("研究資料下載")

    if history_match:

        st.caption(
            "history及因子原始檔包含前置資料；"
            "daily及weekly為正式研究期間。"
        )

        download(
            st.session_state.get("history"),
            "history_v21.csv",
        )

        download(
            st.session_state.get(
                "collection_report"
            ),
            "collection_report_v21.csv",
        )

    if settings_match:

        files = {
            "raw": "factors_v21.csv",
            "normalized":
                "normalized_factors_v21.csv",
            "quality": "quality_v21.csv",
            "daily": "cri_daily_v21.csv",
            "weekly": "cri_weekly_v21.csv",
        }

        for key, filename in files.items():

            download(
                st.session_state.get(key),
                filename,
            )

        cfg = st.session_state.get(
            "cri_settings"
        )

        if cfg:

            config = pd.DataFrame([
                {
                    "group": key,
                    "weight": value,
                    "direction":
                        cfg["directions"][key],
                    "min_coverage":
                        cfg["coverage"],
                    "start_date":
                        str(start_date),
                    "end_date":
                        str(end_date),
                    "warmup_start":
                        str(warmup_start),
                }
                for key, value in
                cfg["weights"].items()
            ])

            download(
                config,
                "cri_settings_v21.csv",
            )

        groups = {
            "backtest": [
                "events_v21.csv",
                "backtest_v21.csv",
                "stock_results_v21.csv",
                "sector_results_v21.csv",
            ],
            "optimization": [
                "optimization_v21.csv",
                "candidates_v21.csv",
                "heatmap_v21.csv",
            ],
            "validation": [
                "validation_v21.csv",
                "oos_events_v21.csv",
                "oos_candidates_v21.csv",
                "validation_summary_v21.csv",
            ],
        }

        for key, filenames in groups.items():

            if key not in st.session_state:
                continue

            expected = (
                backtest_signature
                if key == "backtest"
                else optimization_signature
            )

            if st.session_state.get(
                key + "_signature"
            ) != expected:
                continue

            for data, filename in zip(
                st.session_state[key],
                filenames,
            ):

                if filename == "heatmap_v21.csv":

                    data = data.reset_index()

                download(
                    data,
                    filename,
                )

    else:

        st.info(
            "請先依目前研究設定計算CRI"
        )


st.divider()

st.caption(
    "TMCFI " + VERSION
    + " | Taiwan Multi-Factor "
    "Capital Flow Index | Research Edition"
)

# END OF TMCFI DASHBOARD V2.1.4
