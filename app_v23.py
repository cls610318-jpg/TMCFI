import os
import sqlite3

import pandas as pd
import streamlit as st

from paper_v23 import paper_ledger, realized_metrics
from paper_store_v23 import latest_close


st.set_page_config(page_title="TMCFI V2.3 模擬交易驗證", layout="wide")
st.title("TMCFI V2.3 模擬交易驗證")
st.caption("開發預覽 · 歷史回放 · CRI 門檻 60、Lag 5、成本 0.6%")
source = st.file_uploader("上傳 cri_daily_v21.csv", type=["csv"])
ledger = None
if source is not None:
    try:
        daily = pd.read_csv(source, dtype={"stock_id": str})
        dates = pd.to_datetime(daily["date"], format="%Y-%m-%d", errors="raise").dropna()
        if dates.empty:
            st.info("目前沒有可回放的日期。")
            st.stop()
        cutoff = st.date_input("回放截止日", dates.max().date(), min_value=dates.min().date(),
                               max_value=dates.max().date())
        ledger = paper_ledger(daily, cutoff)
    except (KeyError, ValueError) as error:
        st.error(f"日線 CSV 無法使用。{error}")
elif db := os.environ.get("TMCFI_PAPER_LEDGER_DB"):
    try:
        saved = latest_close(db)
    except (sqlite3.Error, ValueError):
        st.error("無法讀取本機模擬台帳。")
    else:
        if saved is not None:
            as_of, ledger = saved
            st.caption(f"本機保存的收盤台帳 · {as_of}")

if ledger is not None:
    metrics = realized_metrics(ledger)
    columns = st.columns(4)
    columns[0].metric("歷史訊號", metrics["signals"])
    columns[1].metric("已平倉", metrics["closed_trades"])
    columns[2].metric("交易勝率", "—" if metrics["win_rate"] is None else f"{metrics['win_rate']:.1%}")
    columns[3].metric("扣成本平均報酬", "—" if metrics["mean_net_return"] is None else f"{metrics['mean_net_return']:.2%}")
    active, history = st.tabs(["待進場與持倉", "完整訊號與交易"])
    with active:
        st.dataframe(ledger.loc[ledger["status"].ne("已平倉")], hide_index=True)
    with history:
        st.dataframe(ledger, hide_index=True, column_config={
            "net_trade_return": st.column_config.NumberColumn("扣成本報酬（小數）", format="%.4f")
        })
        st.download_button("下載模擬交易明細", ledger.to_csv(index=False).encode("utf-8-sig"),
                           "paper_ledger_v23.csv", "text/csv")
