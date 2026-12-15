"""Historical CRI and adjusted-price event view."""

from math import isclose

import altair as alt
import pandas as pd
import streamlit as st


BLUE = "#185abd"
ORANGE = "#a85314"
TEAL = "#d9edea"
SLATE = "#566779"
GREEN = "#137f6e"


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

    series = window.rename(columns={"cri": "日線 CRI", "cri_20ma": "CRI 20 日均線"})
    columns = [name for name in ("日線 CRI", "CRI 20 日均線") if name in series]
    curves = series.melt(id_vars="date", value_vars=columns, var_name="series", value_name="value")
    # Split at missing values so the research view does not bridge data gaps.
    curves["segment"] = curves.groupby("series")["value"].transform(lambda col: col.isna().cumsum())
    cri_line = alt.Chart(curves.dropna(subset=["value"])).mark_line(strokeWidth=2.4).encode(
        x=x, y=alt.Y("value:Q", title="CRI", scale=alt.Scale(domain=[0, 100])),
        color=alt.Color("series:N", scale=alt.Scale(domain=columns, range=[BLUE, SLATE][:len(columns)]),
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
    if cross is not None:
        crossover = window.loc[[cross]].assign(marker="事件前最近一次 5MA 上穿 20MA")
        cri_marks.append(alt.Chart(crossover).mark_point(filled=True, shape="triangle-up", size=100, color=GREEN)
                         .encode(x=x, y="cri_5ma:Q", tooltip=["marker:N", "date:T"]))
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
    stock = st.selectbox("反轉圖股票", sorted(event_table["stock_id"].unique()))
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
