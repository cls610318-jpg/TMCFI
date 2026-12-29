
# TMCFI 2.1.5 - Research Dashboard

import inspect
from math import isclose

import altair as alt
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

from diagnostics_v215 import (
    diagnose,
    research_summary,
)

VERSION = "2.1.5"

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
    "本平台提供歷史資料研究。"
    "CRI尚未證實具備穩定預測能力。"
)

stocks = {}
sectors = {}

for sector, members in STOCK_GROUPS.items():

    for code, name in members.items():

        stocks[str(code)] = name
        sectors[str(code)] = sector


BLUE = "#185abd"
ORANGE = "#a85314"
TEAL = "#d9edea"
SLATE = "#566779"
GREEN = "#137f6e"


def cri_crossovers(daily):
    spread = daily.get("cri_5ma", pd.Series(index=daily.index, dtype=float)) - daily.get(
        "cri_20ma", pd.Series(index=daily.index, dtype=float))
    previous = spread.shift()
    signal = pd.Series(None, index=daily.index, dtype="object")
    signal.loc[spread.gt(0) & previous.le(0)] = "向上交叉"
    signal.loc[spread.lt(0) & previous.ge(0)] = "向下交叉"
    return signal.where(daily["cri"].notna())


def crossover_marks(frame, x):
    points = frame.dropna(subset=["交叉"])
    return alt.Chart(points).mark_point(filled=True, size=100).encode(
        x=x, y="cri:Q",
        shape=alt.Shape("交叉:N", scale=alt.Scale(domain=["向上交叉", "向下交叉"],
                                                 range=["triangle-up", "triangle-down"])),
        color=alt.Color("交叉:N", scale=alt.Scale(domain=["向上交叉", "向下交叉"],
                                                 range=["#a83230", "#086739"]), legend=None),
        tooltip=[alt.Tooltip("date:T", title="日期", format="%Y-%m-%d"), "交叉:N",
                 alt.Tooltip("cri:Q", title="當日 CRI", format=".2f")],
    )


def event_window(daily, event, *, before, after, lag):
    event_date = pd.Timestamp(event["date"])
    study = daily.loc[daily["stock_id"].astype(str).eq(str(event["stock_id"]))].copy()
    study["date"] = pd.to_datetime(study["date"])
    study = study.sort_values("date").reset_index(drop=True)
    matches = study.index[study["date"].eq(event_date)]
    if len(matches) != 1 or study["date"].duplicated().any():
        raise ValueError("日線與回測事件的股票日期不一致。")
    center = matches.item()
    initial_price = float(study.loc[center, "adj_close"])
    start, stop = max(0, center - max(before, lag)), min(len(study), center + after + 1)
    window = study.iloc[start:stop][["date", "adj_close", "cri"]].copy()
    window["交叉"] = cri_crossovers(study).loc[window.index]
    window["price_return"] = window["adj_close"] / initial_price - 1
    for column in ("cri_5ma", "cri_20ma"):
        if column in study:
            window[column] = study.loc[window.index, column]
    target = event.get("outcome_date")
    end_return = event.get("future_return")
    mature = center + after < len(study)
    if mature != bool(pd.notna(target) and pd.notna(end_return)):
        raise ValueError("日線觀察期與回測輸出不一致。")
    if mature and (
        pd.Timestamp(target) != window["date"].iloc[-1]
        or not isclose(float(end_return), window["price_return"].iloc[-1], abs_tol=1e-10)
    ):
        raise ValueError("期末股價與回測輸出不一致。")
    return window.reset_index(drop=True)


def turning_points(window, event):
    """Compare a contemporaneous crossover with the retrospective price low."""

    center = pd.Timestamp(event["date"])
    cross = low = None
    if {"cri_5ma", "cri_20ma"} <= set(window):
        spread = window["cri_5ma"] - window["cri_20ma"]
        crosses = (spread.gt(0) & spread.shift().le(0)) & window["date"].le(center)
        positions = window.index[crosses]
        if len(positions):
            cross = positions[-1]
    if pd.notna(event["outcome_date"]):
        low = window.loc[window["date"].ge(center), "adj_close"].idxmin()
    return cross, low


def reversal_figure(window, event, *, lag, threshold, rise):
    event_date = pd.Timestamp(event["date"])
    observed = event.get(f"signal_date_{lag}")
    cri_sample = event.get(f"cri_lag_{lag}")
    outcome = event.get("outcome_date")
    has_signal = pd.notna(cri_sample) and cri_sample >= threshold

    markers = [{"date": event_date, "marker": "股價事件日", "color": SLATE}]
    if pd.notna(observed):
        markers.append({"date": observed, "marker": "CRI 觀測日", "color": BLUE})
    if pd.notna(outcome):
        markers.append({"date": outcome, "marker": "期末驗證日", "color": ORANGE})
    cross, price_low = turning_points(window, event)

    domain = [window["date"].iat[0].to_pydatetime(), window["date"].iat[-1].to_pydatetime()]
    x = alt.X("date:T", scale=alt.Scale(domain=domain), title=None,
              axis=alt.Axis(format="%m/%d", tickCount=6, labelOverlap=True))
    rules = alt.Chart(pd.DataFrame(markers)).mark_rule(strokeDash=[3, 4], opacity=.8).encode(
        x=x, color=alt.Color("color:N", scale=None, legend=None),
        tooltip=[alt.Tooltip("marker:N", title="標記"), alt.Tooltip("date:T", title="日期", format="%Y-%m-%d")],
    )
    layers = [rules]
    if has_signal and pd.notna(observed) and observed < event_date:
        span = pd.DataFrame([{"date": observed, "end": event_date}])
        layers.insert(0, alt.Chart(span).mark_rect(color=TEAL, opacity=.65).encode(x=x, x2="end:T"))

    series = window.rename(columns={"cri": "日線 CRI", "cri_5ma": "CRI 5 日均線", "cri_20ma": "CRI 20 日均線"})
    columns = [name for name in ("日線 CRI", "CRI 5 日均線", "CRI 20 日均線") if name in series]
    curves = series.melt(id_vars="date", value_vars=columns, var_name="series", value_name="value")
    # Split at missing values so the research view does not bridge data gaps.
    curves["segment"] = curves.groupby("series")["value"].transform(lambda col: col.isna().cumsum())
    cri_line = alt.Chart(curves.dropna(subset=["value"])).mark_line(strokeWidth=2.4).encode(
        x=x, y=alt.Y("value:Q", title="CRI", scale=alt.Scale(domain=[0, 100])),
        color=alt.Color("series:N", scale=alt.Scale(domain=columns, range=[{"日線 CRI": BLUE, "CRI 5 日均線": ORANGE, "CRI 20 日均線": SLATE}[name] for name in columns]),
                        legend=alt.Legend(title=None, orient="top")),
        detail="segment:N",
        tooltip=[alt.Tooltip("date:T", title="日期", format="%Y-%m-%d"),
                 alt.Tooltip("series:N", title="指標"), alt.Tooltip("value:Q", title="點數", format=".2f")],
    )
    cri_limit = alt.Chart(pd.DataFrame([{"level": threshold}])).mark_rule(
        strokeDash=[6, 4], color=BLUE, opacity=.45,
    ).encode(y="level:Q")

    price = alt.Chart(window).mark_line(color=ORANGE, strokeWidth=2.6).encode(
        x=x, y=alt.Y("price_return:Q", title="相對事件日股價", axis=alt.Axis(format=".0%")),
        tooltip=[alt.Tooltip("date:T", title="日期", format="%Y-%m-%d"),
                 alt.Tooltip("adj_close:Q", title="還原收盤", format=".2f"),
                 alt.Tooltip("price_return:Q", title="相對事件日漲跌", format=".2%")],
    )
    price_limit = alt.Chart(pd.DataFrame([{"level": rise / 100}])).mark_rule(
        strokeDash=[6, 4], color=ORANGE, opacity=.65,
    ).encode(y="level:Q")

    cri_marks = [cri_line]
    if pd.notna(observed) and pd.notna(cri_sample):
        cri_marks.append(alt.Chart(pd.DataFrame([{"date": observed, "value": cri_sample}]))
                         .mark_point(color=BLUE, filled=True, size=66).encode(x=x, y="value:Q"))
    cri_marks.append(crossover_marks(window, x))
    price_marks = [price]
    if pd.notna(outcome):
        price_marks.append(alt.Chart(window.loc[window["date"].eq(outcome)])
                           .mark_point(color=ORANGE, filled=True, size=66).encode(x=x, y="price_return:Q"))
    if price_low is not None:
        low = window.loc[[price_low]].assign(marker="事後區間最低收盤")
        price_marks.append(alt.Chart(low).mark_point(filled=True, shape="diamond", size=76, color=GREEN)
                           .encode(x=x, y="price_return:Q", tooltip=["marker:N", "date:T", "adj_close:Q"]))

    return alt.vconcat(
        alt.layer(*layers, cri_limit, *cri_marks).resolve_scale(color="independent").properties(height=185),
        alt.layer(*layers, price_limit, *price_marks).properties(height=185),
        spacing=12,
    ).resolve_scale(x="shared")


def render_reversal_chart(daily, events, *, before, after, rise, threshold, lag, history=None):
    if events.empty:
        st.info("目前沒有符合跌幅條件的事件可供檢視。")
        return
    event_table = events.assign(stock_id=events["stock_id"].astype(str))
    stock = str(daily["stock_id"].iloc[0])
    options = event_table.loc[event_table["stock_id"].eq(stock)].sort_values("date", ascending=False)
    event_id = st.selectbox("反轉圖事件", options["event_id"].tolist(),
                            format_func=lambda key: pd.Timestamp(options.loc[options["event_id"].eq(key), "date"].iat[0])
                            .strftime("%Y-%m-%d"))
    event = options.loc[options["event_id"].eq(event_id)].iloc[0]
    window = event_window(daily, event, before=before, after=after, lag=lag)
    observed = event.get(f"signal_date_{lag}")
    cri_sample = event.get(f"cri_lag_{lag}")
    end_return = event["future_return"]
    if pd.isna(cri_sample):
        state = "缺少 CRI"
    else:
        state = "達門檻" if cri_sample >= threshold else "未達門檻"
    if pd.isna(end_return):
        price_status = "觀察期未滿"
    else:
        price_status = "達門檻" if end_return >= rise / 100 else "未達門檻"
    signal_col, price_col = st.columns(2)
    signal_col.metric(f"CRI 訊號 · {state}", "—" if pd.isna(cri_sample) else f"{cri_sample:.2f}")
    price_col.metric(f"股價期末 · {price_status}", "—" if pd.isna(end_return) else f"{end_return:+.2%}")

    st.caption(
        f"股價事件日 {event['date']:%Y-%m-%d}。"
        f"虛線門檻為 CRI {threshold:g} 與股價期末 +{rise:g}%。"
    )
    if pd.notna(observed):
        st.caption(f"藍色標記為 CRI 觀測日 {observed:%Y-%m-%d}。Lag {lag} 是回測固定設定。")
    if pd.notna(event["outcome_date"]):
        st.caption(f"橘色標記為第 {after} 個交易日的期末驗證，{event['outcome_date']:%Y-%m-%d}。")
    cross, low = turning_points(window, event)
    if cross is not None:
        st.caption(f"綠色三角為圖中事件前最近一次 5MA 上穿 20MA（{window.at[cross, 'date']:%m/%d}）。")
    if low is not None:
        st.caption(f"綠色菱形為事後區間最低收盤（{window.at[low, 'date']:%m/%d}）。")
    if cross is not None and low is not None:
        st.caption(
            f"上穿與事後低點相隔 {low - cross} 個交易日，供個案回顧。"
        )
    if history is not None and "price_source" in history:
        prices = history.loc[history["stock_id"].astype(str).eq(stock)].copy()
        dates = pd.to_datetime(prices["date"])
        sources = prices.loc[dates.between(window["date"].min(), window["date"].max()), "price_source"]
        if not sources.dropna().empty:
            st.caption("還原股價來源：" + "、".join(sorted(sources.dropna().astype(str).unique())))

    st.altair_chart(reversal_figure(window, event, lag=lag, threshold=threshold, rise=rise),
                    use_container_width=True)
    st.download_button("下載反轉圖資料", window.to_csv(index=False).encode("utf-8-sig"),
                       file_name=f"reversal_{event_id}.csv", mime="text/csv")


def show_table(data):

    if data is None or data.empty:

        st.info("目前沒有可顯示資料")

        return

    st.dataframe(
        data,
        use_container_width=True,
    )


def download(data, filename):

    if data is None:
        return

    data = data.copy()

    if data.empty:

        st.caption(
            filename + "：目前結果為空表"
        )

        if len(data.columns) == 0:

            data = pd.DataFrame(
                columns=["result_status"]
            )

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

    data = data.dropna(
        subset=["stock_id"]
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

    for col in ["adj_close"] + FACTOR_COLUMNS:

        if col not in data.columns:

            data[col] = np.nan

        data[col] = pd.to_numeric(
            data[col],
            errors="coerce",
        ).replace(
            [np.inf, -np.inf],
            np.nan,
        )

    for col in [
        "volume",
        "margin_balance",
        "short_balance",
    ]:

        data.loc[
            data[col] < 0, col
        ] = np.nan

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

        return pd.DataFrame(
            columns=(
                data.columns
                if data is not None
                else []
            )
        )

    dates = pd.to_datetime(
        data["date"],
        errors="coerce",
    )

    return data.loc[
        (dates >= pd.Timestamp(start))
        & (dates <= pd.Timestamp(end))
    ].copy()


def collect_single(code, token, start, end):

    data, warnings = collector.fetch_stock(
        code,
        token=token,
        start=str(start),
        end=str(end),
    )

    if not isinstance(data, pd.DataFrame):

        raise ValueError(
            "下載結果不是DataFrame"
        )

    if data.empty:

        return data, warnings

    data = data.copy()

    data["stock_id"] = str(code)

    data = prepare_history(data)

    data = date_filter(
        data, start, end
    )

    return data, warnings


def make_cri_diagnostics(history, daily):

    rows = []

    for code, h in history.groupby("stock_id"):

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
            "latest_valid_cri_date": latest_cri,
            "price_rows": len(h),
            "valid_cri_rows": len(valid),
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

            row["status"] = "INSUFFICIENT_CRI"

        elif not row["cri_20ma_latest_valid"]:

            row["status"] = "MA_NOT_READY"

        elif delay and delay > 0:

            row["status"] = "STALE_CRI"

        else:

            row["status"] = "BASIC_CHECK_OK"

        rows.append(row)

    return pd.DataFrame(rows)


def annual_gate(
    annual,
    years,
    min_rows=60,
    min_price=95,
    min_cri=70,
):

    if annual is None or annual.empty:

        return False, pd.DataFrame()

    subset = annual[
        annual["year"].isin(years)
    ].copy()

    if subset.empty:

        return False, subset

    subset["gate_pass"] = (
        (subset["reference_days"] >= min_rows)
        & (subset["price_coverage"] >= min_price)
        & (subset["cri_coverage"] >= min_cri)
    )

    counts = subset.groupby(
        "stock_id"
    )["year"].nunique()

    complete_years = (
        not counts.empty
        and counts.eq(len(years)).all()
    )

    passed = bool(
        complete_years
        and subset["gate_pass"].all()
    )

    return passed, subset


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

    period = st.selectbox(
        "歷史研究期間",
        [
            "完整歷史2020年至今",
            "最近3個月",
            "最近6個月",
            "最近1年",
            "最近3年",
            "自訂研究期間",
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

    valid_period = start_date <= end_date

    if not valid_period:

        st.error(
            "開始日期不可晚於結束日期"
        )

    warmup_start = (
        pd.Timestamp(start_date)
        - pd.Timedelta(days=WARMUP_DAYS)
    ).date()

    st.write(
        "研究期間：",
        str(start_date),
        "～",
        str(end_date),
    )

    st.caption(
        "前置資料：" + str(warmup_start)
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

        st.warning(
            "三檔模式僅供功能測試，"
            "不代表完整市場研究。"
        )

    elif mode == "全部股票":

        selected = list(stocks)

        st.caption(
            "完整歷史下載可能消耗大量API額度"
        )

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

    st.subheader("CRI權重")

    weights = {}

    for key, value in DEFAULT_WEIGHTS.items():

        weights[key] = st.slider(
            LABELS.get(key, key),
            0, 100, int(value), 5,
            key="weight_" + key,
        )

    total_weight = sum(weights.values())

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
    "資料診斷中心",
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
        "下載期間：",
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

        bar = st.progress(0)
        status = st.empty()

        for i, code in enumerate(selected):

            status.text(
                f"正在下載 {i + 1}/{len(selected)} "
                + code + " " + stocks[code]
            )

            try:

                d, warnings = collect_single(
                    code,
                    token,
                    warmup_start,
                    end_date,
                )

                if d.empty:

                    reports.append({
                        "stock_id": code,
                        "name": stocks[code],
                        "rows": 0,
                        "status": "FAILED",
                        "warnings": str(warnings),
                    })

                else:

                    frames.append(d)

                    complete = d[
                        FACTOR_COLUMNS
                    ].notna().all(axis=1)

                    rate = round(
                        complete.mean() * 100,
                        2,
                    )

                    has_chips = d[
                        FACTOR_COLUMNS[1:]
                    ].notna().any().any()

                    if not has_chips:

                        result_status = "PRICE_ONLY"

                    elif (
                        rate >= 90
                        and not any(
                            "FAILED" in str(w)
                            or "QUOTA_LIMIT" in str(w)
                            for w in warnings
                        )
                    ):

                        result_status = (
                            "FACTOR_COVERAGE_OK"
                        )

                    else:

                        result_status = "PARTIAL"

                    reports.append({
                        "stock_id": code,
                        "name": stocks[code],
                        "rows": len(d),
                        "first_date": d["date"].min(),
                        "last_date": d["date"].max(),
                        "six_factor_coverage": rate,
                        "status": result_status,
                        "warnings": str(warnings),
                    })

            except Exception as error:

                reports.append({
                    "stock_id": code,
                    "name": stocks[code],
                    "rows": 0,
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

            clear_results()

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
                    "部分股票下載失敗。"
                    "請檢查資料診斷中心。"
                )

            else:

                status.success(
                    "下載程序完成，"
                    "仍需確認資料完整性。"
                )

        else:

            status.error(
                "全部股票下載失敗。"
                "原有歷史資料未被刪除。"
            )

    if uploaded is not None:

        if st.button(
            "讀取上傳CSV",
            disabled=(
                not valid_period
                or not bool(selected)
            ),
        ):

            try:

                h = pd.read_csv(
                    uploaded,
                    dtype={"stock_id": str},
                )

                h = prepare_history(h)

                h = h[
                    h["stock_id"].isin(selected)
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

                st.session_state["history"] = h

                st.session_state[
                    "history_signature"
                ] = research_signature

                st.success(
                    "CSV讀取完成，"
                    "請檢查資料完整性。"
                )

            except Exception as error:

                st.error(str(error))

    history = st.session_state.get(
        "history"
    )

    history_match = (
        st.session_state.get(
            "history_signature"
        ) == research_signature
        and valid_period
    )

    if history_match:

        show_table(
            st.session_state.get(
                "collection_report"
            )
        )

    if history is not None:

        if not history_match:

            st.warning(
                "研究範圍已變更，"
                "請重新下載或讀取CSV。"
            )

        h_research = date_filter(
            history,
            start_date,
            end_date,
        )

        if history_match:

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

                    diagnostics = (
                        make_cri_diagnostics(
                            h_research,
                            daily,
                        )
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
                    or daily["cri"].notna().sum() == 0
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


daily = st.session_state.get(
    "daily", pd.DataFrame()
)

weekly = st.session_state.get(
    "weekly", pd.DataFrame()
)

settings_match = (
    current_settings
    == st.session_state.get("cri_settings")
    and research_signature
    == st.session_state.get("research_signature")
    and history_match
)

if not settings_match:

    daily = pd.DataFrame()
    weekly = pd.DataFrame()

ready = (
    settings_match
    and not daily.empty
    and "cri" in daily.columns
    and daily["cri"].notna().any()
)

stock_quality = pd.DataFrame()
annual_quality = pd.DataFrame()
summary_quality = pd.DataFrame()

diagnosis_error = None

if history is not None and history_match:

    try:

        stock_quality, annual_quality = diagnose(
            history,
            daily=(
                daily
                if settings_match
                else None
            ),
            selected=selected,
            start=start_date,
            end=end_date,
        )

        summary_quality = research_summary(
            stock_quality
        )

        for frame in [
            stock_quality,
            annual_quality,
        ]:

            if not frame.empty:

                frame["name"] = (
                    frame["stock_id"].map(stocks)
                )

                frame["sector"] = (
                    frame["stock_id"].map(sectors)
                )

    except Exception as error:

        diagnosis_error = str(error)


with tabs[1]:

    st.header("資料診斷中心")

    st.caption(
        "TMCFI V2.1.5 Data Quality"
    )

    st.warning(
        "目前使用已取得股票交易日期聯集"
        "作為參考日曆，"
        "並非官方完整交易日曆。"
    )

    if diagnosis_error:

        st.error(diagnosis_error)

    if not summary_quality.empty:

        s = summary_quality.iloc[0]

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "預定研究股票",
            int(s["requested_stocks"]),
        )

        c2.metric(
            "實際取得股票",
            int(s["obtained_stocks"]),
        )

        c3.metric(
            "缺失股票",
            int(s["missing_stocks"]),
        )

        c4, c5, c6 = st.columns(3)

        c4.metric(
            "股價覆蓋率",
            f"{s['price_coverage']:.2f}%"
            if pd.notna(s["price_coverage"])
            else "N/A",
        )

        c5.metric(
            "六因子完整率",
            f"{s['six_factor_coverage']:.2f}%"
            if pd.notna(s["six_factor_coverage"])
            else "N/A",
        )

        c6.metric(
            "有效CRI筆數",
            int(s["valid_cri_rows"])
            if pd.notna(s["valid_cri_rows"])
            else "尚未計算",
        )

        if s["missing_stocks"] > 0:

            st.warning(
                "部分研究股票未取得有效股價。"
            )

        if len(selected) <= 3:

            st.warning(
                "研究股票數量偏少，"
                "僅適合初步功能驗證。"
            )

        st.subheader("整體研究品質")

        show_table(summary_quality)

        st.subheader("個股資料品質")

        show_table(stock_quality)

        st.subheader("年度資料完整性")

        show_table(annual_quality)

        if not annual_quality.empty:

            metric = st.selectbox(
                "年度矩陣顯示指標",
                [
                    "price_coverage",
                    "six_factor_coverage",
                    "cri_coverage",
                    "foreign_net_coverage",
                    "trust_net_coverage",
                    "dealer_net_coverage",
                    "margin_balance_coverage",
                    "short_balance_coverage",
                    "volume_coverage",
                ],
            )

            matrix = annual_quality.pivot(
                index="stock_id",
                columns="year",
                values=metric,
            )

            st.dataframe(
                matrix,
                use_container_width=True,
            )

        if settings_match:

            st.subheader("CRI連續性診斷")

            show_table(
                st.session_state.get(
                    "diagnostics"
                )
            )

            st.subheader("因子資料品質")

            show_table(
                st.session_state.get("quality")
            )

    else:

        st.info(
            "請先下載或上傳歷史資料"
        )


with tabs[2]:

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

        daily_by_date = g.set_index(pd.to_datetime(g["date"]).dt.date)
        selected_day = st.selectbox(
            "查詢交易日", daily_by_date.index[::-1].tolist(),
            format_func=lambda day: day.isoformat(), key=f"cri_day_{code}",
        )
        day_row = daily_by_date.loc[selected_day]
        readings = []
        for label, field in (("CRI", "cri"), ("5 日均線", "cri_5ma"), ("20 日均線", "cri_20ma")):
            value = day_row.get(field)
            display = f"{value:.2f}" if pd.notna(value) else "資料不足"
            readings.append(f"**{label}**　{display}")
        st.markdown("  \n".join(readings))

        if st.checkbox("查看反轉圖", key="show_reversal_chart"):
            st.subheader(f"{code} {stocks.get(code, '')} · CRI 與股價反轉圖")
            reversal_events, _, _, _ = run_backtest(
                g, before=int(before), after=int(after), fall=float(fall),
                rise=float(rise), threshold=float(threshold), lag=int(lag),
                cooldown=int(cooldown), cost=float(cost),
            )
            render_reversal_chart(
                g, reversal_events, before=int(before), after=int(after),
                rise=float(rise), threshold=float(threshold), lag=int(lag),
            )

        valid = g.dropna(
            subset=["cri"]
        )

        c1, c2, c3, c4 = st.columns(4)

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
                    f"CRI落後股價{delay}筆"
                )

        c3.metric(
            "有效CRI筆數",
            len(valid),
        )

        st.write(
            "最新股價日期：",
            str(g["date"].max())[:10],
        )

        latest_date = str(g["date"].iloc[-1])[:10]
        if "cri_20ma" not in g:
            c4.metric("CRI 20 日均線", "尚未計算")
            c4.caption("請重新計算多因子及 CRI")
        else:
            ma20 = g["cri_20ma"]
            latest_ma20 = ma20.iloc[-1]
            if pd.notna(latest_ma20):
                previous_ma20 = ma20.iloc[-2] if len(ma20) > 1 else np.nan
                c4.metric(
                    "CRI 20 日均線",
                    f"{latest_ma20:.2f}",
                    delta=(
                        f"{latest_ma20 - previous_ma20:+.2f}"
                        if pd.notna(previous_ma20)
                        else None
                    ),
                )
                c4.caption(f"{latest_date} 收盤資料")
            else:
                valid_days = int(g["cri"].tail(20).notna().sum())
                c4.metric("CRI 20 日均線", "資料不足")
                c4.caption(
                    f"{latest_date}：最近 20 個交易日有 "
                    f"{valid_days}/20 筆有效 CRI"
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

        chart_data = g.sort_values("date").copy()
        chart_data["交叉"] = cri_crossovers(chart_data)
        x = alt.X("date:T", title="日期")
        curves = alt.Chart(chart_data).transform_fold(cols, as_=["指標", "數值"]).mark_line().encode(
            x=x, y=alt.Y("數值:Q", title="CRI"), color="指標:N")
        st.altair_chart(alt.layer(curves, crossover_marks(chart_data, x)).resolve_scale(color="independent"),
                        use_container_width=True)
        st.caption("紅 ▲ 5 日線上穿 20 日線；綠 ▼ 下穿。標記位於當日 CRI，代表候選訊號。")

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

                st.subheader("每週資金動能")

                st.line_chart(
                    w.set_index("date")[cols]
                )

                st.caption(
                    "最近一週可能尚未結束"
                )

    else:

        st.info(
            "請先依目前設定計算有效CRI"
        )


with tabs[3]:

    st.header("跨股票CRI排名")

    ranking = st.session_state.get(
        "ranking", pd.DataFrame()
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


with tabs[4]:

    st.header("跨股票歷史事件回測")

    st.caption(
        "研究結果須搭配資料品質判讀，"
        "不能直接視為投資績效。"
    )

    if len(selected) <= 3:

        st.warning(
            "目前屬小樣本功能測試。"
        )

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

        st.metric(
            "回測事件明細筆數",
            len(events),
        )

        if events.empty:

            st.warning(
                "沒有符合條件的事件"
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

training_gate = pd.DataFrame()

if ready:

    training_ready, training_gate = annual_gate(
        annual_quality,
        [2020, 2021, 2022, 2023],
    )

    training_ready = (
        training_ready
        and start_date <= pd.Timestamp(
            "2020-01-01"
        ).date()
        and end_date >= pd.Timestamp(
            "2023-12-31"
        ).date()
    )


with tabs[5]:

    st.header("參數最佳化")

    st.caption(
        "固定事件定義，搜尋231組"
        "CRI門檻與Lag參數。"
        "訓練期間2020至2023年。"
    )

    if not training_ready:

        st.warning(
            "訓練資料尚未通過"
            "年度覆蓋率檢查。"
        )

    with st.expander(
        "訓練資料品質檢查"
    ):

        st.caption(
            "每檔股票每年參考日數至少60，"
            "股價覆蓋率至少95%，"
            "有效CRI覆蓋率至少70%。"
        )

        show_table(training_gate)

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

            training_daily = date_filter(
                daily,
                "2020-01-01",
                "2023-12-31",
            )

            results = optimize(
                training_daily,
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

            if candidates.empty:

                st.warning(
                    "搜尋完成，"
                    "但沒有合格候選參數。"
                )

            else:

                st.success(
                    "參數搜尋完成，"
                    "候選參數仍須樣本外驗證。"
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

        c1, c2 = st.columns(2)

        c1.metric(
            "參數結果筆數",
            len(results),
        )

        c2.metric(
            "合格候選參數",
            len(candidates),
        )

        st.subheader("候選研究參數")

        show_table(candidates)

        if candidates.empty:

            st.warning(
                "沒有符合樣本及績效條件"
                "的候選參數。"
            )

        st.subheader("參數評分矩陣")

        show_table(heatmap)

        st.subheader("全部參數結果")

        show_table(results)


validation_ready = False

validation_gate = pd.DataFrame()

if training_ready:

    validation_ready, validation_gate = (
        annual_gate(
            annual_quality,
            [2024, 2025, 2026],
        )
    )


with tabs[6]:

    st.header("樣本外驗證")

    st.caption(
        "2024、2025及2026年度"
        "逐期向前驗證。"
        "2026年度可能尚未完整。"
    )

    if not validation_ready:

        st.warning(
            "樣本外資料尚未通過"
            "年度覆蓋率檢查。"
        )

    with st.expander(
        "樣本外資料品質檢查"
    ):

        show_table(validation_gate)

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

            reports, events, candidates, summary = (
                result
            )

            if candidates.empty or events.empty:

                st.warning(
                    "驗證程序完成，"
                    "但沒有候選參數或有效事件，"
                    "不能判定模型通過驗證。"
                )

            else:

                st.info(
                    "驗證程序完成。"
                    "請依各輪績效及樣本數"
                    "判斷模型可靠性。"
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


with tabs[7]:

    st.header("研究資料下載")

    st.caption(
        "已執行但沒有結果的空表"
        "也可以下載。"
    )

    if history_match:

        st.subheader("歷史資料及診斷")

        download(
            history,
            "history_v21.csv",
        )

        download(
            st.session_state.get(
                "collection_report"
            ),
            "collection_report_v21.csv",
        )

        download(
            stock_quality,
            "stock_quality_v215.csv",
        )

        download(
            annual_quality,
            "annual_quality_v215.csv",
        )

        download(
            summary_quality,
            "research_summary_v215.csv",
        )

    if settings_match:

        st.subheader("因子及CRI資料")

        files = {
            "raw": "factors_v21.csv",
            "normalized":
                "normalized_factors_v21.csv",
            "quality": "quality_v21.csv",
            "daily": "cri_daily_v21.csv",
            "weekly": "cri_weekly_v21.csv",
            "diagnostics":
                "diagnostics_v215.csv",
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
                    "version": VERSION,
                }
                for key, value
                in cfg["weights"].items()
            ])

            download(
                config,
                "cri_settings_v21.csv",
            )

        download(
            training_gate,
            "training_gate_v215.csv",
        )

        download(
            validation_gate,
            "validation_gate_v215.csv",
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

        st.subheader("回測及驗證資料")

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

                if (
                    filename == "heatmap_v21.csv"
                    and data is not None
                ):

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

# END OF TMCFI DASHBOARD V2.1.5
