# TMCFI 2.1.5 - Cross Stock Backtest
import numpy as np
import pandas as pd
from statistics_v215 import wilson_interval

VERSION = '2.1.5'
DEFAULT_PARAMS = dict(before=20, after=20, fall=10, rise=8,
                      threshold=60, lag=5, cooldown=20, cost=0.6)


def build_events(daily, before=20, after=20, fall=10, rise=8,
                 cooldown=20, cost=0.6, start='2020-01-01', end=None):
    if min(before, after) < 1 or cooldown < 0:
        raise ValueError('Invalid window')
    if not 0 < fall < 100 or rise <= 0 or not 0 <= cost < 100:
        raise ValueError('Invalid parameters')
    if daily.empty:
        return pd.DataFrame()
    d = daily.copy()
    d['date'] = pd.to_datetime(d.date, errors='raise').dt.normalize()
    if d.date.isna().any() or d.stock_id.isna().any():
        raise ValueError('Invalid date or stock ID')
    d['stock_id'] = d.stock_id.astype(str)
    if d.duplicated(['stock_id', 'date']).any():
        raise ValueError('Duplicate stock dates')
    if end is not None:
        d = d[d.date <= pd.Timestamp(end)]
    frames = []
    for stock, g in d.groupby('stock_id'):
        g = g.sort_values('date').reset_index(drop=True)
        c = pd.to_numeric(g.adj_close, errors='coerce')
        if not np.isfinite(c).all() or (c <= 0).any():
            raise ValueError(f'Invalid prices: {stock}')
        cri = pd.to_numeric(g.cri, errors='coerce')
        cri = cri.where(cri.between(0, 100))
        past = c / c.shift(before) - 1
        future = c.shift(-after) / c - 1
        trade = c.shift(-(after + 1)) / c.shift(-1) * (1-cost/100) - 1
        eligible = (past <= -fall/100) & (g.date >= pd.Timestamp(start))
        selected = []
        last = -1000000
        for i in np.flatnonzero(eligible.to_numpy()):
            if i-last >= max(cooldown, after+1):
                selected.append(i)
                last = i
        if not selected:
            continue
        e = g.iloc[selected].copy()
        e['past_return'] = past.loc[selected]
        e['future_return'] = future.loc[selected]
        e['trade_return'] = trade.loc[selected]
        e['entry_date'] = g.date.shift(-1).loc[selected]
        e['outcome_date'] = g.date.shift(-after).loc[selected]
        e['exit_date'] = g.date.shift(-(after+1)).loc[selected]
        e['success'] = (e.future_return >= rise/100).where(e.future_return.notna())
        e['status'] = np.select([e.future_return.isna(), e.future_return >= rise/100],
                                ['pending', 'success'], default='failure')
        e['event_id'] = stock + '_' + e.date.dt.strftime('%Y%m%d')
        for lag in range(21):
            e[f'cri_lag_{lag}'] = cri.shift(lag).loc[selected]
            e[f'signal_date_{lag}'] = g.date.shift(lag).loc[selected]
        frames.append(e)
    return (pd.concat(frames, ignore_index=True).sort_values(['date','stock_id'])
            .reset_index(drop=True) if frames else pd.DataFrame())


def _cluster_interval(valid, signal, groups, iterations=2000, seed=42):
    # Resample entire clusters; recompute baseline and signal rate together.
    x = pd.DataFrame({'group': np.asarray(groups), 'n': 1,
                      'wins': valid.success.astype(float).to_numpy(),
                      'signals': signal.astype(int).to_numpy(),
                      'signal_wins': (valid.success.astype(float)*signal).to_numpy()})
    a = x.groupby('group')[['n','wins','signals','signal_wins']].sum().to_numpy()
    if len(a) < 2:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(iterations):
        n, w, s, sw = a[rng.integers(0,len(a),len(a))].sum(axis=0)
        if s > 0:
            values.append(sw/s-w/n)
    if len(values) < iterations*0.9:
        return np.nan, np.nan
    return tuple(np.quantile(values,[0.025,0.975]))


def evaluate(events, threshold=60, lag=5, statistics=False):
    if not 0 <= lag <= 20 or not 0 <= threshold <= 100:
        raise ValueError('Invalid lag or threshold')
    r = dict(lag=lag, threshold=threshold, total_events=len(events), samples=0,
             signals=0, stock_count=0, trade_samples=0, pending_events=0,
             sample_status='Insufficient')
    for k in ('baseline','success_rate','lift','mean_future_return','mean_trade_return',
              'trade_win_rate','profit_factor','trade_std','trade_worst_return',
              'baseline_ci_low','baseline_ci_high','success_ci_low','success_ci_high',
              'lift_stock_ci_low','lift_stock_ci_high','lift_month_ci_low','lift_month_ci_high'):
        r[k] = np.nan
    if events.empty:
        return r
    col = f'cri_lag_{lag}'
    r['pending_events'] = int(events.future_return.isna().sum())
    valid = events[events.future_return.notna() & events[col].notna()].copy()
    signal = valid[col] >= threshold
    s = valid[signal]
    r.update(samples=len(valid), signals=len(s), stock_count=s.stock_id.nunique())
    if len(valid):
        r['baseline'] = float(valid.success.mean())
        if statistics:
            r['baseline_ci_low'],r['baseline_ci_high'] = wilson_interval(int(valid.success.sum()),len(valid))
    if s.empty:
        return r
    r['success_rate'] = float(s.success.mean())
    r['lift'] = r['success_rate']-r['baseline']
    r['mean_future_return'] = s.future_return.mean()
    t = s.trade_return.dropna()
    r['trade_samples'] = len(t)
    if len(t):
        gains, losses = t[t>0].sum(), -t[t<0].sum()
        r.update(mean_trade_return=t.mean(), trade_win_rate=(t>0).mean(),
                 trade_std=t.std(), trade_worst_return=t.min(),
                 profit_factor=gains/losses if losses>0 else (np.inf if gains>0 else np.nan))
    if len(s)>=100 and r['stock_count']>=10:
        r['sample_status']='Research Ready'
    elif len(s)>=30 and r['stock_count']>=5:
        r['sample_status']='Preliminary'
    if statistics:
        r['success_ci_low'],r['success_ci_high'] = wilson_interval(int(s.success.sum()),len(s))
        r['lift_stock_ci_low'],r['lift_stock_ci_high'] = _cluster_interval(valid,signal,valid.stock_id)
        months = pd.to_datetime(valid.date).dt.to_period('M')
        r['lift_month_ci_low'],r['lift_month_ci_high'] = _cluster_interval(valid,signal,months)
    return r


def evaluate_by_stock(events, threshold=60, lag=5):
    rows=[]
    if not events.empty:
        for stock,g in events.groupby('stock_id'):
            r=evaluate(g,threshold,lag)
            r['stock_id']=stock
            for c in ('name','sector'):
                if c in g: r[c]=g[c].iloc[0]
            rows.append(r)
    return pd.DataFrame(rows)


def evaluate_by_sector(events, threshold=60, lag=5):
    rows=[]
    if not events.empty and 'sector' in events:
        for sector,g in events.groupby('sector'):
            r=evaluate(g,threshold,lag)
            r['sector']=sector
            rows.append(r)
    return pd.DataFrame(rows)


def run_backtest(daily, before=20, after=20, fall=10, rise=8,
                 threshold=60, lag=5, cooldown=20, cost=0.6,
                 start='2020-01-01', end=None):
    events=build_events(daily,before,after,fall,rise,cooldown,cost,start,end)
    return (events,pd.DataFrame([evaluate(events,threshold,lag,statistics=True)]),
            evaluate_by_stock(events,threshold,lag),evaluate_by_sector(events,threshold,lag))
