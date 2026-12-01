import pandas as pd

def run(d,before=20,after=20,fall=10,rise=8):
    d=d.copy(); d['date']=pd.to_datetime(d.date); d=d.sort_values('date').set_index('date')
    if d.index.has_duplicates: raise ValueError('日期重複')
    c=pd.to_numeric(d.adj_close,errors='raise')
    if c.isna().any() or (c<=0).any(): raise ValueError('價格無效')
    p=c/c.shift(before)-1; f=c.shift(-after)/c-1
    eligible=(p<=-fall/100)&(d.index>=pd.Timestamp('2020-01-01')); valid=eligible&f.notna(); y=f>=rise/100
    events=pd.DataFrame({'past_return':p,'future_return':f,'status':y.map({True:'success',False:'failure'}).where(f.notna(),'pending')})[eligible]
    factors={}
    for col in ['foreign_net','trust_net']:
        if col in d and 'volume' in d: factors[col]=d[col].rolling(5).sum()/d.volume.rolling(5).sum().replace(0,float('nan'))
    if 'foreign_net' in factors: factors['foreign_easing']=factors['foreign_net'].diff(5)
    for col in ['margin_balance','short_borrow_balance']:
        if col in d: factors[col]=-d[col].pct_change(5,fill_method=None)
    if 'large_holder_pct' in d: factors['large_holder_pct']=d.large_holder_pct.diff(5)
    if {'active_buy','active_sell'}<=set(d):
        b=d.active_buy.rolling(5).sum(); s=d.active_sell.rolling(5).sum(); factors['active_buy']=(b-s)/(b+s).replace(0,float('nan'))
    rows=[]
    for name,x in factors.items():
        for lag in range(1,21):
            z=x.shift(lag); v=valid&z.notna(); h=v&(z>0)
            rows.append([name,lag,int(v.sum()),int(h.sum()),y[v].mean(),y[h].mean(),y[h].mean()-y[v].mean()])
    return d,events,pd.DataFrame(rows,columns=['factor','lag','samples','signals','baseline','success_rate','lift']),pd.DataFrame(factors,index=d.index)
