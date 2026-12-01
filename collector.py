import requests
import pandas as pd

def fetch(stock,token=''):
    def get(dataset):
        p=dict(dataset=dataset,data_id=stock,start_date='2019-10-01')
        if token:p['token']=token
        r=requests.get('https://api.finmindtrade.com/api/v4/data',params=p,timeout=45);r.raise_for_status(); j=r.json()
        if j.get('status')!=200 or not j.get('data'):raise ValueError(str(j.get('msg','無資料')))
        return pd.DataFrame(j['data'])
    d=get('TaiwanStockPriceAdj').rename(columns={'close':'adj_close','Trading_Volume':'volume'})[['date','adj_close','volume']]; warnings=[]
    try:
        a=get('TaiwanStockInstitutionalInvestorsBuySell');a['net']=a.buy-a.sell
        for name,col in [('Foreign_Investor','foreign_net'),('Investment_Trust','trust_net')]:
            x=a[a.name==name].groupby('date').net.sum().rename(col);d=d.merge(x,on='date',how='left')
    except Exception as e:warnings.append('法人：'+str(e))
    try:
        a=get('TaiwanStockMarginPurchaseShortSale').rename(columns={'MarginPurchaseTodayBalance':'margin_balance'});d=d.merge(a[['date','margin_balance']],on='date',how='left')
    except Exception as e:warnings.append('融資：'+str(e))
    return d,warnings
