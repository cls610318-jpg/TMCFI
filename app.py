import streamlit as st
import pandas as pd
from engine import run
from collector import fetch
st.set_page_config(page_title='TMCFI 1.0 Lite',layout='wide')
st.title('TMCFI 1.0 Lite')
st.caption('歷史研究工具｜非即時交易訊號｜權重尚未驗證')
stock=st.selectbox('研究股票',['2308 台達電','2301 光寶科','3665 貿聯-KY','1519 華城','1513 中興電'])
token=st.text_input('FinMind Token（選填，依資料權限）',type='password')
u=st.file_uploader('或上傳所選股票 CSV（date, adj_close 必填）',type='csv')
if st.button('下載歷史資料'):
    try:
        with st.spinner('下載中'):
            d,w=fetch(stock.split()[0],token)
            st.session_state['data']=(stock,d,w)
    except Exception:
        st.error('下載失敗：請檢查資料來源、API權限或網路連線。')
b=st.number_input('反轉前交易日',5,60,20);a=st.number_input('反轉後交易日',5,60,20);f=st.slider('最低跌幅 %',1,50,10);r=st.slider('期末最低漲幅 %',1,50,8)
try:
    if u is not None:d=pd.read_csv(u);st.info('來源：使用者 CSV，請確認股票及還原價格、交易日完整性')
    elif 'data' in st.session_state and st.session_state['data'][0]==stock:
        _,d,w=st.session_state['data'];st.info('來源：FinMind，尚未與官方逐日核對');[st.warning(x) for x in w]
    else:st.stop()
    d,e,t,x=run(d,b,a,f,r);st.write('資料範圍',str(d.index.min().date()),str(d.index.max().date()),'筆數',len(d));st.line_chart(d.adj_close)
    n=(e.status!='pending').sum();s=(e.status=='success').sum();st.metric('已確認樣本成功率',f'{s/n:.1%}' if n else '無樣本');st.write('成功',int(s),'已確認',int(n),'待確認',int((e.status=='pending').sum()))
    st.caption('逐日樣本可能重疊，非獨立事件；統計為探索性全樣本，未做樣本外驗證。')
    st.dataframe(e);st.download_button('下載事件 CSV',e.to_csv().encode('utf-8-sig'),'events.csv')
    st.subheader('因子領先 1–20 日');st.dataframe(t);st.download_button('下載因子 CSV',t.to_csv(index=False).encode('utf-8-sig'),'factors.csv')
    st.subheader('因子資料覆蓋率');st.write(x.notna().mean());st.caption('缺少資料不補零；CRI 暫不計分。')
    st.download_button('下載原始研究資料',d.to_csv().encode('utf-8-sig'),'history.csv')
except Exception as e:st.error(str(e))
