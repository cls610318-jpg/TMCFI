import pandas as pd
import streamlit as st

from collector_v2 import fetch, data_quality
from factors_v2 import factor_coverage
from scoring_v2 import (
    calculate_cri,
    weekly_summary,
    DEFAULT_WEIGHTS,
)
from backtest_v2 import (
    run_backtest,
    compare_periods,
)

st.set_page_config(
    page_title="TMCFI 2.0",
    layout="wide",
)

st.title("TMCFI 2.0")
st.subheader("多因子資金動能研究系統")

st.caption(
    "研究測試版｜非即時交易訊號｜"
    "權重及預測能力尚待驗證"
)

STOCKS = [
    "2308 台達電",
    "2301 光寶科",
    "3665 貿聯-KY",
    "1519 華城",
    "1513 中興電",
]

GROUP_NAMES = {
    "volume": "成交量動能",
    "active": "主動買賣力量",
    "institutional": "法人資金動能",
    "leverage": "融資融券動能",
    "holders": "大戶持股",
    "broker": "主力券商",
    "divergence": "價格資金背離",
}


def download_csv(label, data, filename):
    st.download_button(
        label,
        data.to_csv().encode("utf-8-sig"),
        filename,
        mime="text/csv",
    )


with st.sidebar:

    st.header("研究參數")

    stock = st.selectbox(
        "研究股票",
        STOCKS,
    )

    token = st.text_input(
        "FinMind Token",
        type="password",
    )

    uploaded = st.file_uploader(
        "上傳所選股票歷史 CSV",
        type=["csv"],
    )

    st.caption(
        "CSV 必須包含 date、adj_close，"
        "並確認股票代號及交易日完整性。"
    )

    if st.button("下載歷史資料"):

        try:
            with st.spinner("資料下載中..."):
                data, warnings = fetch(
                    stock.split()[0],
                    token,
                )

                st.session_state["v2_data"] = (
                    stock,
                    data,
                    warnings,
                )

        except Exception:
            st.session_state.pop(
                "v2_data", None
            )
            st.error(
                "下載失敗，請檢查 API 權限"
                "或網路連線。"
            )

    st.header("反轉研究參數")

    before = st.number_input(
        "反轉前交易日",
        5, 60, 20,
    )

    after = st.number_input(
        "反轉後交易日",
        5, 60, 20,
    )

    fall = st.slider(
        "最低跌幅 %",
        1, 50, 10,
    )

    rise = st.slider(
        "期末最低漲幅 %",
        1, 50, 8,
    )

    min_coverage = st.slider(
        "最低加權覆蓋率 %",
        10, 100, 40,
    ) / 100

    non_overlap = st.checkbox(
        "排除重疊的未來報酬期間",
        value=True,
    )

    test_start = st.date_input(
        "樣本外測試起始日",
        value=pd.Timestamp(
            "2025-01-01"
        ).date(),
    )

    st.header("七大因子權重")

    weights = {}

    for key, label in GROUP_NAMES.items():

        weights[key] = st.slider(
            label,
            0,
            100,
            DEFAULT_WEIGHTS[key],
            key="weight_" + key,
        )

    st.write(
        "總權重：",
        sum(weights.values()),
    )

    st.caption(
        "運算時自動按比例標準化。"
    )


if sum(weights.values()) <= 0:
    st.error("總權重必須大於零")
    st.stop()


if uploaded is not None:

    try:
        data = pd.read_csv(uploaded)
        warnings = []

        st.info(
            "資料來源：使用者上傳 CSV"
        )

    except Exception:
        st.error("CSV 讀取失敗")
        st.stop()

elif (
    "v2_data" in st.session_state
    and st.session_state["v2_data"][0]
    == stock
):

    _, data, warnings = (
        st.session_state["v2_data"]
    )

    st.info(
        "資料來源：FinMind 或 Yahoo 備援，"
        "請核對來源及警告。"
    )

else:

    st.info(
        "請先在側邊欄下載歷史資料，"
        "或上傳 CSV。"
    )

    st.stop()


for warning in warnings:
    st.warning(warning)


try:

    d = data.copy()

    d["date"] = pd.to_datetime(
        d["date"],
        errors="raise",
    )

    d = d.sort_values("date")

    if d.empty:
        raise ValueError("沒有研究資料")

    if d["date"].isna().any():
        raise ValueError("日期無效")

    if d["date"].duplicated().any():
        raise ValueError("日期重複")

    d["adj_close"] = pd.to_numeric(
        d["adj_close"],
        errors="raise",
    )

    result, groups, raw, normalized = (
        calculate_cri(
            d,
            weights=weights,
            min_coverage=min_coverage,
        )
    )

    events, report, cri = run_backtest(
        d,
        weights=weights,
        before=before,
        after=after,
        fall=fall,
        rise=rise,
        test_start=str(test_start),
        min_coverage=min_coverage,
        non_overlap=non_overlap,
    )

    comparison = compare_periods(
        report
    )

    weekly = weekly_summary(result)

except Exception as e:

    st.error(
        "研究運算失敗："
        + str(e)
    )

    st.stop()


st.header(stock)

st.write(
    "資料期間：",
    str(d["date"].min().date()),
    "至",
    str(d["date"].max().date()),
)

st.write("歷史資料筆數：", len(d))

st.caption(
    "尚未逐日核對官方交易日，"
    "缺漏日期可能影響回測。"
)


tabs = st.tabs([
    "資金總覽",
    "多因子分析",
    "每週趨勢",
    "歷史回測",
    "資料品質",
])


with tabs[0]:

    latest = result.iloc[-1]

    score = latest["CRI"]

    change = latest["CRI_change_5d"]

    c1, c2 = st.columns(2)

    c1.metric(
        "最新 CRI",
        f"{score:.1f}"
        if pd.notna(score)
        else "資料不足",
    )

    c2.metric(
        "加權資料覆蓋率",
        f'{latest["coverage_pct"]:.1f}%',
    )

    c3, c4 = st.columns(2)

    c3.metric(
        "近5日 CRI 變化",
        f"{change:+.1f}"
        if pd.notna(change)
        else "資料不足",
    )

    c4.metric(
        "資金狀態",
        latest["market_state"],
    )

    st.caption(
        "CRI 為研究評分，"
        "不是股價上漲機率。"
    )

    st.subheader("歷史還原股價")

    st.line_chart(
        d.set_index("date")["adj_close"]
    )

    st.subheader("CRI 資金動能趨勢")

    st.line_chart(
        result[
            ["CRI", "CRI_MA5", "CRI_MA20"]
        ]
    )

    st.subheader("資料覆蓋率趨勢")

    st.line_chart(
        result["coverage_pct"]
    )

    download_csv(
        "下載每日 CRI",
        result,
        "cri_daily.csv",
    )


with tabs[1]:

    st.subheader("七大因子最新評分")

    latest_groups = (
        groups.iloc[-1]
        .rename(index=GROUP_NAMES)
    )

    st.dataframe(
        latest_groups.to_frame("score")
    )


    group_chart = pd.DataFrame({
        "factor": latest_groups.index.astype(str),
        "score": pd.to_numeric(
            latest_groups, errors="coerce"
        ).to_numpy()
    }).dropna(subset=["score"])

    if not group_chart.empty:
        st.bar_chart(
            group_chart,
            x="factor",
            y="score"
        )
    else:
        st.info("目前沒有有效的因子評分")


    st.subheader("各類因子歷史趨勢")

    st.line_chart(
        groups.rename(
            columns=GROUP_NAMES
        )
    )

    st.subheader("原始因子數據")

    st.dataframe(
        raw.tail(30)
    )

    download_csv(
        "下載原始因子",
        raw,
        "factors_v2.csv",
    )

    download_csv(
        "下載標準化因子",
        normalized,
        "normalized_factors.csv",
    )


with tabs[2]:

    st.subheader("每週資金動能")

    st.caption(
        "以週五為週期標籤，"
        "最新一週可能尚未結束。"
    )

    st.line_chart(
        weekly["CRI"]
    )

    st.dataframe(
        weekly.tail(30)
    )

    download_csv(
        "下載每週研究報告",
        weekly,
        "cri_weekly.csv",
    )


with tabs[3]:

    st.subheader("歷史反轉事件研究")

    selected = events[
        events["selected"]
        & events["period"].isin(
            ["development", "test"]
        )
    ]

    confirmed = selected[
        selected["status"] != "pending"
    ]

    success = (
        confirmed["status"] == "success"
    ).sum()

    count = len(confirmed)

    st.metric(
        "已選事件基準成功率",
        f"{success / count:.1%}"
        if count
        else "無樣本",
    )

    st.write("已確認事件：", count)

    st.write(
        "待確認事件：",
        int(
            (
                events["status"]
                == "pending"
            ).sum()
        ),
    )

    st.subheader("反轉事件明細")

    st.dataframe(events)

    st.subheader("CRI 門檻研究")

    period = st.selectbox(
        "研究期間",
        ["development", "test"],
    )

    lag = st.slider(
        "資金訊號領先交易日",
        1, 20, 5,
    )

    view = report[
        (report["period"] == period)
        & (report["lag"] == lag)
    ].copy()

    st.dataframe(view)

    chart = view.set_index(
        "threshold"
    )[
        ["baseline", "success_rate"]
    ] * 100

    st.bar_chart(chart)

    st.subheader("開發與測試期間比較")

    st.dataframe(comparison)

    st.warning(
        "本研究不含交易成本及滑價。"
        "不可反覆利用測試結果挑選參數。"
        "樣本偏少時不宜推論預測能力。"
    )

    download_csv(
        "下載反轉事件",
        events,
        "events_v2.csv",
    )

    download_csv(
        "下載完整回測報告",
        report,
        "backtest_v2.csv",
    )

    download_csv(
        "下載期間比較",
        comparison,
        "comparison_v2.csv",
    )


with tabs[4]:

    st.subheader("原始資料完整性")

    st.dataframe(
        data_quality(d)
    )

    st.subheader("因子有效資料覆蓋率")

    st.dataframe(
        factor_coverage(raw)
    )

    st.subheader("標準化因子覆蓋率")

    st.dataframe(
        factor_coverage(normalized)
    )

    st.caption(
        "缺少資料不補零。"
        "不同因子覆蓋組合的 CRI "
        "不宜直接比較。"
    )

    download_csv(
        "下載完整歷史資料",
        d.set_index("date"),
        "history_v2.csv",
  )
