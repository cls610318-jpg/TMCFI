import numpy as np
import pandas as pd
from backtest_v21 import run_backtest, build_events, evaluate

dates=pd.bdate_range('2020-01-01',periods=100)
price=np.tile([100,90,80,85,95,100,105,100,100,100],10)
d=pd.concat([pd.DataFrame(dict(date=dates,stock_id=str(i),adj_close=price,cri=65,sector='test')) for i in range(3)],ignore_index=True)
e,s,stocks,sectors=run_backtest(d,before=2,after=3,fall=10,rise=5,lag=1,cooldown=4)
assert len(e)>0 and len(stocks)==3 and len(sectors)==1
assert (e.signal_date_1.dropna() < e.loc[e.signal_date_1.notna(),'date']).all()
assert (e.entry_date.dropna() > e.loc[e.entry_date.notna(),'date']).all()
assert s.iloc[0].signals == s.iloc[0].samples
assert abs(s.iloc[0].lift)<1e-12
cut=dates[40]
a=build_events(d,before=2,after=3,fall=10,end=cut)
assert a.date.max()<=cut and a.exit_date.dropna().le(cut).all()
assert evaluate(pd.DataFrame())['signals']==0
try:
    build_events(pd.concat([d,d.iloc[:1]]))
except ValueError:
    pass
else:
    raise AssertionError('Duplicate not rejected')
print('PASS: TMCFI backtest synthetic tests')

