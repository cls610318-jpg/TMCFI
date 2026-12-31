import pandas as pd
import streamlit as st

from market_v22 import market_context, sector_rotation
from backtest_v21 import build_events, DEFAULT_PARAMS
from reversal_chart import render_reversal_chart
from twse_v22 import fetch_fmtqik
from requests import RequestException


from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
import requests
from cri_v21 import DEFAULT_WEIGHTS, DEFAULT_DIRECTIONS, calculate_cri
from factors_v21 import calculate_all


@st.cache_data(ttl=1800, show_spinner=False)
def month_rows(month):
    response = requests.get('https://www.twse.com.tw/rwd/zh/afterTrading/FMTQIK',
                            params={'date': month, 'response': 'json'}, timeout=(5, 15))
    response.raise_for_status()
    payload = response.json()
    fields = payload.get('fields', [])
    rows = []
    for row in payload.get('data', []):
        record = dict(zip(fields, row))
        y, m, d = map(int, record['日期'].split('/'))
        session = pd.Timestamp(year=y + 1911, month=m, day=d)
        if session.strftime('%Y%m') != month[:6]:
            raise ValueError('證交所回傳月份不符')
        rows.append({'date': session, 'index_close': str(record['發行量加權股價指數']).replace(',', ''),
                     'market_volume': str(record['成交股數']).replace(',', '')})
    if not rows:
        raise ValueError(f'{month[:6]} 無月資料')
    return pd.DataFrame(rows)


def fetch_period(start, end):
    months = pd.period_range(pd.Timestamp(start) - pd.DateOffset(months=2), end, freq='M')
    return pd.concat([month_rows(m.strftime('%Y%m01')) for m in months], ignore_index=True)

st.set_page_config(page_title="TMCFI V2.2 市場資金動能研究", layout="wide")
st.title("TMCFI V2.2 市場資金動能研究")
st.caption("開發預覽")
today = datetime.now(ZoneInfo('Asia/Taipei')).date()
start_day = st.date_input('研究開始日期', today.replace(day=1), max_value=today)
end_day = st.date_input('研究結束日期', today, max_value=today)
if start_day > end_day:
    st.warning('開始日期須早於或等於結束日期')
    st.stop()
first, last_day = pd.Timestamp(start_day), pd.Timestamp(end_day)
market_tab, sector_tab, reversal_tab = st.tabs(["加權指數與均量", "產業資金輪動", "CRI 與股價反轉圖"])
daily = None

with market_tab:
    market_file = st.file_uploader("上傳大盤 CSV", type=["csv"], key="market")
    st.caption("指定 date、index_close、market_volume，成交量單位為股。")
    official = st.session_state.get(("official_market", start_day, end_day))
    if st.button("更新證交所大盤資料"):
        try:
            try:
                refreshed = fetch_period(start_day, end_day)
            except (ValueError, KeyError, RequestException):
                if end_day.strftime('%Y%m') != today.strftime('%Y%m'):
                    raise
                refreshed = fetch_fmtqik()
                st.warning('跨月資料暫未取得，使用證交所近期資料；請核對實際範圍與暖機筆數。')
        except (ValueError, KeyError, RequestException):
            st.warning("證交所更新未完成。可使用先前成功的資料或上傳 CSV。")
        else:
            if official is not None and refreshed["date"].max() < official["date"].max():
                latest = official["date"].max()
                st.warning(f"證交所回傳的資料較舊，保留先前成功更新的 {latest:%Y-%m-%d} 資料。")
            else:
                official = refreshed
                st.session_state[("official_market", start_day, end_day)] = refreshed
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
            full = market_context(data)
            market = full[full.date.between(first, last_day)]
        except (ValueError, KeyError) as error:
            st.error(str(error))
        else:
            if market.empty:
                st.info("所選期間無大盤交易資料，請更新或補足 CSV。")
            else:
                st.caption(f"實際 {market.date.min():%Y-%m-%d} ～ {market.date.max():%Y-%m-%d}，{len(market)} 筆；期初前有 {int((full.date < first).sum())} 筆交易日暖機。")
                if market.index_20ma.isna().any():
                    st.warning('部分日期不足 20 筆，該日 20 日均線留空。')
                last = market.iloc[-1]
                st.write(f"{last['date']:%Y-%m-%d} 收盤　市場狀態 {last['market_regime']}")
                chart = market.set_index("date")
                st.line_chart(chart[["index_close", "index_20ma"]])
                st.line_chart(chart[["market_volume", "volume_20ma"]])
                st.download_button("下載市場計算結果", market.to_csv(index=False).encode("utf-8-sig"),
                                   "market_context_v22.csv", "text/csv")

with sector_tab:
    cri_file = st.file_uploader("上傳 cri_daily_v21.csv", type=["csv"], key="cri")
    raw_file = st.file_uploader('用歷史資料重算權重（history_v21.csv）', type=['csv'], key='raw_history')
    labels = dict(foreign='外資', trust='投信', dealer='自營商', volume='成交量', margin='融資', short='融券')
    with st.expander('六因子權重', expanded=True):
        weights = {k: st.slider(labels[k], 0, 100, int(v), 5, key='w_'+k) for k, v in DEFAULT_WEIGHTS.items()}
        st.caption(f'合計 {sum(weights.values())}% · 最低有效權重覆蓋 70%')
    if raw_file is not None or cri_file is not None:
        try:
            if raw_file is not None:
                if sum(weights.values()) != 100:
                    raise ValueError('請將六因子權重合計調為 100%')
                history = pd.read_csv(raw_file, dtype={'stock_id': str}, parse_dates=['date'])
                history = history[history.date <= last_day]
                _, norm, _ = calculate_all(history)
                source = calculate_cri(norm, weights=weights, directions=DEFAULT_DIRECTIONS, min_coverage=.70)
                st.caption('已依目前權重重算所匯入股票的 CRI。')
            else:
                source = pd.read_csv(cri_file, dtype={'stock_id': str}, parse_dates=['date'])
                st.info('正在檢視已計算的 CRI。請匯入 history_v21.csv 以套用上方權重。')
            sectors = sector_rotation(source)
            sectors = sectors[sectors.date.between(first, last_day)]
            daily = source[source.date.between(first, last_day)]
            if not daily.empty:
                st.caption(f'匯入樣本 {daily.stock_id.nunique()} 檔：{", ".join(sorted(daily.stock_id.unique()))}；實際 {daily.date.min():%Y-%m-%d} ～ {daily.date.max():%Y-%m-%d}')
                coverage = daily.groupby('date').cri.agg(['mean','count'])
                st.line_chart(coverage['mean'].rename('樣本等權 CRI'))
        except (ValueError, KeyError) as error:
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
    if daily is None or daily.empty:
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


@st.cache_data(ttl=1800, show_spinner=False)
def sox_returns(session):
    cutoff = pd.Timestamp(session, tz='America/New_York')
    response = requests.get(
        'https://query1.finance.yahoo.com/v8/finance/chart/%5ESOX',
        params={'period1': int((cutoff - pd.Timedelta(days=35)).timestamp()),
                'period2': int(cutoff.timestamp()), 'interval': '1d'},
        headers={'User-Agent': 'Mozilla/5.0'}, timeout=(3, 6))
    response.raise_for_status()
    chart = response.json()['chart']['result'][0]
    dates = pd.to_datetime(chart['timestamp'], unit='s', utc=True).tz_convert('America/New_York').normalize()
    prices = pd.Series(chart['indicators']['quote'][0]['close'], index=dates).sort_index()
    window = prices.loc[prices.index < cutoff].tail(11)
    if (len(window) != 11 or window.index.has_duplicates or window.isna().any()
            or (window <= 0).any() or (cutoff.date() - window.index[-1].date()).days > 4):
        raise ValueError('行情不足')
    return window.index[-1].date(), window.iloc[-1] / window.iloc[-4] - 1, window.iloc[-1] / window.iloc[0] - 1


def show_sox_comparison(session, direction):
    try:
        last_us, short, long = sox_returns(session)
    except (RequestException, ValueError, KeyError, IndexError, TypeError):
        st.caption('費半資料暫缺（Yahoo），台股訊號仍可檢視。')
        return
    matching = sum(int(value * direction > 0) for value in (short, long))
    label = ['兩段皆未同向', '僅一段同向', '兩段皆同向'][matching]
    st.caption(f'費半（Yahoo，美股 {last_us} 收盤）近 3 日 {short:+.2%}，近 10 日 {long:+.2%}；與台股訊號{label}。')


with market_tab:
    if 'market' in locals() and not market.empty:
        closes = full.sort_values('date').set_index('date')['index_close']
        average = closes.rolling(20).mean()
        above = closes >= average
        crossed = above.ne(above.shift()) & average.shift().notna()
        signals = above[crossed & above.index.isin(market.date)].sort_index(ascending=False)
        if not signals.empty:
            selected_day = st.selectbox('大盤穿越 20 日均線：選擇反轉候選查看費半',
                [None, *signals.index], format_func=lambda day: '選擇事件' if day is None else
                f'{day:%Y-%m-%d}　{"向上" if signals.loc[day] else "向下"}')
            if selected_day is not None:
                show_sox_comparison(selected_day.date(), 1 if signals.loc[selected_day] else -1)
