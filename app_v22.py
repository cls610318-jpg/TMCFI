import pandas as pd
import streamlit as st

from market_v22 import market_context, sector_rotation
from backtest_v21 import build_events, DEFAULT_PARAMS
from reversal_chart import render_reversal_chart
from twse_v22 import fetch_fmtqik
from requests import RequestException


st.set_page_config(page_title="TMCFI V2.2 市場資金動能研究", layout="wide")
st.title("TMCFI V2.2 市場資金動能研究")
st.caption("開發預覽")
market_tab, sector_tab, reversal_tab = st.tabs(["加權指數與均量", "產業資金輪動", "CRI 與股價反轉圖"])
daily = None

with market_tab:
    market_file = st.file_uploader("上傳大盤 CSV", type=["csv"], key="market")
    st.caption("指定 date、index_close、market_volume，成交量單位為股。")
    official = st.session_state.get("official_market")
    if st.button("更新證交所大盤資料"):
        try:
            refreshed = fetch_fmtqik()
        except (ValueError, RequestException):
            st.warning("證交所更新未完成。可使用先前成功的資料或上傳 CSV。")
        else:
            if official is not None and refreshed["date"].max() < official["date"].max():
                latest = official["date"].max()
                st.warning(f"證交所回傳的資料較舊，保留先前成功更新的 {latest:%Y-%m-%d} 資料。")
            else:
                official = refreshed
                st.session_state["official_market"] = refreshed
    if market_file is not None or official is not None:
        try:
            uploaded = pd.read_csv(market_file) if market_file is not None else None
            if uploaded is not None and official is not None:
                base = market_context(uploaded)[["date", "index_close", "market_volume"]]
                if not base["date"].isin(official["date"]).any():
                    st.warning("CSV 與證交所更新沒有重疊交易日。畫面暫顯示 CSV，請補齊銜接資料。")
                    data = base
                else:
                    start, end = official["date"].min(), official["date"].max()
                    data = pd.concat([base.loc[~base["date"].between(start, end)], official])
            else:
                data = uploaded if uploaded is not None else official
            market = market_context(data)
        except ValueError as error:
            st.error(str(error))
        else:
            if market.empty:
                st.info("大盤 CSV 沒有交易資料。")
            else:
                last = market.iloc[-1]
                st.write(f"{last['date']:%Y-%m-%d} 收盤　市場狀態 {last['market_regime']}")
                chart = market.set_index("date")
                st.line_chart(chart[["index_close", "index_20ma"]])
                st.line_chart(chart[["market_volume", "volume_20ma"]])
                st.download_button("下載市場計算結果", market.to_csv(index=False).encode("utf-8-sig"),
                                   "market_context_v22.csv", "text/csv")

with sector_tab:
    cri_file = st.file_uploader("上傳 cri_daily_v21.csv", type=["csv"], key="cri")
    if cri_file is not None:
        try:
            daily = pd.read_csv(cri_file, dtype={"stock_id": str}, parse_dates=["date"])
            sectors = sector_rotation(daily)
        except ValueError as error:
            st.error(str(error))
        else:
            if sectors.empty:
                st.info("沒有產業樣本。")
            else:
                dates = sorted(sectors["date"].dt.strftime("%Y-%m-%d").unique(), reverse=True)
                as_of = st.selectbox("研究日期", dates)
                selected = sectors.loc[sectors["date"].eq(as_of)].sort_values("mean_cri_change_5", ascending=False)
                st.caption("以匯入股票等權彙整，列出每組有效股票數。")
                st.dataframe(selected.drop(columns="date"), hide_index=True)
                st.download_button("下載逐日產業結果", sectors.to_csv(index=False).encode("utf-8-sig"),
                                   "sector_rotation_v22.csv", "text/csv")

with reversal_tab:
    if daily is None:
        st.info("請先在產業資金輪動頁籤上傳日線 CSV。")
    else:
        settings = {key: DEFAULT_PARAMS[key] for key in ("before", "after", "fall", "rise", "cooldown", "cost")}
        try:
            events = build_events(daily, **settings)
            render_reversal_chart(
                daily, events, before=settings["before"], after=settings["after"], rise=settings["rise"],
                threshold=DEFAULT_PARAMS["threshold"], lag=DEFAULT_PARAMS["lag"],
            )
        except (KeyError, ValueError) as error:
            st.error(f"反轉圖無法使用此份日線資料。{error}")
