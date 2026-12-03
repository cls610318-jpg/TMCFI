
# TMCFI 2.1 - Research Dashboard

import inspect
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


st.set_page_config(
    page_title="TMCFI 2.1",
    page_icon="📊",
    layout="wide",
)

st.title("TMCFI 2.1")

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


def collect_single(code, token):

    # Compatibility adapter

    fn = None

    for name in (
        "fetch_stock",
        "fetch",
    ):

        candidate = getattr(
            collector,
            name,
            None,
        )

        if callable(candidate):
            fn = candidate
            break

    if fn is None:

        raise ValueError(
            "找不到相容的股票下載函式，"
            "請確認collector_v21.py"
        )

    signature = inspect.signature(fn)

    kwargs = {}

    if "token" in signature.parameters:
        kwargs["token"] = token

    if "start" in signature.parameters:
        kwargs["start"] = "2019-10-01"

    if "start_date" in signature.parameters:
        kwargs["start_date"] = "2019-10-01"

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
            "下載函式未回傳DataFrame"
        )

    if data.empty:

        raise ValueError("沒有歷史資料")

    data = data.copy()

    data["stock_id"] = str(code)
    data["name"] = stocks.get(code, code)
    data["sector"] = sectors.get(code, "")
    data["market"] = "TW"

    return data, warnings


with st.sidebar:

    st.header("研究設定")

    token = st.text_input(
        "FinMind Token",
        type="password",
    )

    if not token:

        try:

            token = st.secrets.get(
                "FINMIND_TOKEN",
                "",
            )

        except Exception:

            token = ""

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
            default=["2308"],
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

    labels = {
        "foreign": "外資",
        "trust": "投信",
        "dealer": "自營商",
        "volume": "成交量",
        "margin": "融資",
        "short": "融券",
    }

    for key, value in DEFAULT_WEIGHTS.items():

        weights[key] = st.slider(
            labels.get(key, key),
            0,
            100,
            int(value),
            5,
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
                labels.get(key, key),
                options=[1, -1],
                index=0 if value == 1 else 1,
                key="direction_" + key,
            )

    coverage = st.slider(
        "最低CRI資料完整度",
        50,
        100,
        70,
        5,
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

    uploaded = st.file_uploader(
        "或上傳歷史CSV",
        type=["csv"],
    )

    if st.button(
        "開始下載股票資料",
        type="primary",
        disabled=not bool(selected),
    ):

        frames = []
        reports = []

        bar = st.progress(0)
        status = st.empty()

        for i, code in enumerate(selected):

            status.text(
                "正在下載 "
                + code + " "
                + stocks[code]
            )

            try:

                d, warnings = (
                    collect_single(
                        code,
                        token,
                    )
                )

                frames.append(d)

                reports.append({
                    "stock_id": code,
                    "name": stocks[code],
                    "rows": len(d),
                    "status": "OK",
                    "warnings": str(warnings),
                })

            except Exception as error:

                reports.append({
                    "stock_id": code,
                    "name": stocks[code],
                    "status": "FAILED",
                    "warnings": type(error).__name__,
                })

            bar.progress(
                (i + 1) / len(selected)
            )

        st.session_state["collection_report"] = (
            pd.DataFrame(reports)
        )

        for key in [
            "history", "raw", "normalized",
            "quality", "daily",
            "weekly", "ranking",
            "backtest", "optimization",
            "validation",
        ]:

            st.session_state.pop(key, None)

        if frames:

            st.session_state["history"] = (
                pd.concat(
                    frames,
                    ignore_index=True,
                )
            )

            status.success("下載程序完成")

        else:

            status.error("全部股票下載失敗")

    if uploaded is not None:

        if st.button("讀取上傳CSV"):

            try:

                h = pd.read_csv(
                    uploaded,
                    dtype={"stock_id": str},
                )

                required = {
                    "stock_id", "date",
                    "adj_close", "volume",
                }

                if not required.issubset(h.columns):

                    raise ValueError(
                        "CSV缺少必要欄位"
                    )

                for key in [
                    "collection_report", "raw",
                    "normalized", "quality",
                    "daily", "weekly", "ranking",
                    "backtest", "optimization",
                    "validation",
                ]:

                    st.session_state.pop(
                        key, None
                    )

                st.session_state["history"] = h

                st.success("CSV讀取完成")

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

    if history is not None:

        c1, c2 = st.columns(2)

        c1.metric(
            "歷史資料筆數",
            len(history),
        )

        c2.metric(
            "取得股票數",
            history["stock_id"].nunique(),
        )

        show_table(history.tail(20))

        if st.button(
            "計算多因子及CRI",
            disabled=total_weight != 100,
        ):

            for key in [
                "raw", "normalized", "quality",
                "daily", "weekly", "ranking",
                "backtest", "optimization",
                "validation",
            ]:

                st.session_state.pop(key, None)

            try:

                with st.spinner(
                    "計算多因子及資金動能..."
                ):

                    raw, normalized, quality = (
                        calculate_all(history)
                    )

                    daily = calculate_cri(
                        normalized,
                        weights=weights,
                        directions=directions,
                        min_coverage=coverage,
                    )

                    weekly = calculate_weekly(
                        daily
                    )

                    ranking = latest_ranking(
                        daily
                    )

                    st.session_state.update({
                        "raw": raw,
                        "normalized": normalized,
                        "quality": quality,
                        "daily": daily,
                        "weekly": weekly,
                        "ranking": ranking,
                        "cri_settings": {
                            "weights": dict(weights),
                            "directions": dict(directions),
                            "coverage": coverage,
                        },
                    })

                if daily.empty:

                    st.warning(
                        "沒有有效CRI資料"
                    )

                else:

                    st.success("CRI計算程序完成")

            except Exception as error:

                st.error(str(error))

    st.subheader("因子資料品質")

    show_table(
        st.session_state.get("quality")
    )


daily = st.session_state.get(
    "daily",
    pd.DataFrame(),
)

weekly = st.session_state.get(
    "weekly",
    pd.DataFrame(),
)

current_settings = {
    "weights": dict(weights),
    "directions": dict(directions),
    "coverage": coverage,
}

settings_match = (
    current_settings
    == st.session_state.get("cri_settings")
)

if not daily.empty and not settings_match:

    st.warning(
        "CRI設定已變更，請回資料管理"
        "重新計算後再執行研究。"
    )


with tabs[1]:

    st.header("CRI資金動能趨勢")

    if not daily.empty:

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
            daily["stock_id"]
            .astype(str) == code
        ].sort_values("date")

        latest = g.iloc[-1]

        c1, c2 = st.columns(2)

        score = latest["cri"]

        c1.metric(
            "最新CRI",
            f"{score:.2f}"
            if pd.notna(score)
            else "資料不足",
        )

        c2.metric(
            "資料完整度",
            f"{latest['cri_coverage']:.1%}",
        )

        st.write(
            "資料日期：",
            str(latest["date"])[:10],
        )

        st.subheader("股價走勢")

        st.line_chart(
            g.set_index("date")[
                ["adj_close"]
            ]
        )

        st.subheader("每日資金動能")

        st.line_chart(
            g.set_index("date")[
                ["cri", "cri_5ma", "cri_20ma"]
            ]
        )

        if not weekly.empty:

            w = weekly[
                weekly["stock_id"]
                .astype(str) == code
            ]

            st.subheader("每週資金動能")

            st.line_chart(
                w.set_index("date")[
                    [
                        "cri_weekly",
                        "cri_weekly_4ma",
                    ]
                ]
            )

            st.caption(
                "最近一週可能尚未結束"
            )

    else:

        st.info("請先下載並計算資料")


with tabs[2]:

    st.header("跨股票CRI排名")

    ranking = st.session_state.get(
        "ranking",
        pd.DataFrame(),
    )

    if not ranking.empty:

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
        disabled=(
            daily.empty
            or not settings_match
        ),
    ):

        st.session_state.pop(
            "backtest", None
        )

        try:

            with st.spinner("回測計算中..."):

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

                st.session_state["backtest"] = (
                    result
                )

        except Exception as error:

            st.error(str(error))

    if "backtest" in st.session_state:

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


grid = {
    "before": [int(before)],
    "after": [int(after)],
    "fall": [float(fall)],
    "rise": [float(rise)],
    "threshold": list(range(40, 91, 5)),
    "lag": list(range(21)),
}


with tabs[4]:

    st.header("參數最佳化")

    st.caption(
        "固定事件定義，"
        "搜尋231組CRI門檻與Lag參數。"
        "使用2020至2023年訓練資料。"
    )

    if st.button(
        "執行參數最佳化",
        disabled=(
            daily.empty
            or not settings_match
        ),
    ):

        st.session_state.pop(
            "optimization", None
        )

        bar = st.progress(0)

        def update_progress(done, total):

            bar.progress(done / total)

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

            st.session_state["optimization"] = (
                results,
                candidates,
                heatmap,
            )

            bar.progress(1)

            st.success("參數搜尋完成")

        except Exception as error:

            st.error(str(error))

    if "optimization" in st.session_state:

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
                heatmap.style.background_gradient(
                    cmap="RdYlGn"
                ),
                use_container_width=True,
            )

        st.subheader("全部參數結果")

        show_table(results)


with tabs[5]:

    st.header("樣本外驗證")

    st.caption(
        "2024、2025及2026年度"
        "逐期向前驗證。"
    )

    if st.button(
        "執行樣本外驗證",
        disabled=(
            daily.empty
            or not settings_match
        ),
    ):

        st.session_state.pop(
            "validation", None
        )

        bar = st.progress(0)

        def validation_progress(done, total):

            bar.progress(done / total)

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

                st.session_state["validation"] = (
                    result
                )

            bar.progress(1)

            st.success("驗證程序完成")

        except Exception as error:

            st.error(str(error))

    if "validation" in st.session_state:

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

    files = {
        "history": "history_v21.csv",
        "collection_report":
            "collection_report_v21.csv",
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

    if "cri_settings" in st.session_state:

        cfg = st.session_state[
            "cri_settings"
        ]

        config = pd.DataFrame([
            {
                "group": key,
                "weight": value,
                "direction":
                    cfg["directions"][key],
                "min_coverage": cfg["coverage"],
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

        for data, filename in zip(
            st.session_state[key],
            filenames,
        ):

            if filename == "heatmap_v21.csv":

                data = data.reset_index()

            download(data, filename)


st.divider()

st.caption(
    "TMCFI 2.1 | Taiwan Multi-Factor "
    "Capital Flow Index | Research Edition"
)


# V215_DIAGNOSTICS_CENTER
from diagnostics_v215 import (
    make_full_diagnostics,
    annual_gate,
)

with st.expander("V2.1.5 資料品質診斷中心"):
    h215 = st.session_state.get("history")
    d215 = st.session_state.get("daily")

    if h215 is None or d215 is None:
        st.info("請先下載資料並計算 CRI")
    elif h215.empty or d215.empty:
        st.warning("目前沒有有效資料")
    else:
        try:
            a215 = make_full_diagnostics(
                h215, d215
            )

            g215 = annual_gate(
                d215,
                years=[2024, 2025, 2026]
            )

            st.subheader("資料品質診斷")
            st.dataframe(a215)

            st.download_button(
                "下載診斷報告 CSV",
                a215.to_csv(index=False).encode("utf-8-sig"),
                "diagnostics_v215.csv",
                "text/csv",
                key="download_diag_v215"
            )

            st.subheader("年度資料品質 Gate")
            st.dataframe(g215)

            st.download_button(
                "下載年度 Gate CSV",
                g215.to_csv(index=False).encode("utf-8-sig"),
                "annual_gate_v215.csv",
                "text/csv",
                key="download_gate_v215"
            )

            st.caption(
                "Gate 以現有資料列為基準，"
                "尚未納入交易所交易日曆。"
            )

        except Exception as e:
            st.error(f"診斷中心錯誤：{e}")
