import requests
import pandas as pd
import yfinance as yf


def fetch(stock, token=''):
    warnings = []
    start = '2019-10-01'

    def get(dataset):
        p = dict(
            dataset=dataset,
            data_id=stock,
            start_date=start
        )

        if token:
            p['token'] = token.strip()

        try:
            r = requests.get(
                'https://api.finmindtrade.com/api/v4/data',
                params=p,
                timeout=45
            )

            if r.status_code != 200:
                raise ValueError(
                    f'FinMind HTTP {r.status_code}'
                )

            j = r.json()

            if j.get('status') != 200 or not j.get('data'):
                raise ValueError('FinMind 無可用資料')

            return pd.DataFrame(j['data'])

        except Exception:
            raise ValueError('FinMind 資料取得失敗') from None

    def normalize_date(data):
        data['date'] = pd.to_datetime(
            data['date']
        ).dt.strftime('%Y-%m-%d')
        return data

    try:
        d = get('TaiwanStockPriceAdj').rename(
            columns={
                'close': 'adj_close',
                'Trading_Volume': 'volume'
            }
        )

        d = d[['date', 'adj_close', 'volume']]

    except Exception:
        warnings.append(
            'FinMind 還原股價取得失敗，改用 Yahoo Finance'
        )

        try:
            y = yf.Ticker(stock + '.TW').history(
                start=start,
                auto_adjust=True
            )

            if y.empty:
                raise ValueError('無歷史股價')

            y = y.reset_index()

            d = y.rename(
                columns={
                    'Date': 'date',
                    'Close': 'adj_close',
                    'Volume': 'volume'
                }
            )

            d = d[['date', 'adj_close', 'volume']]

        except Exception:
            raise ValueError(
                'FinMind 與 Yahoo Finance 股價下載皆失敗'
            ) from None

    d = normalize_date(d)

    d['adj_close'] = pd.to_numeric(
        d['adj_close'], errors='coerce'
    )

    d['volume'] = pd.to_numeric(
        d['volume'], errors='coerce'
    )

    d = d.dropna(subset=['date', 'adj_close'])
    d = d[d['adj_close'] > 0]
    d = d.drop_duplicates('date')
    d = d.sort_values('date')

    if d.empty:
        raise ValueError('沒有有效的歷史股價')

    try:
        a = get(
            'TaiwanStockInstitutionalInvestorsBuySell'
        )

        a = normalize_date(a)
        a['net'] = a['buy'] - a['sell']

        for name, col in [
            ('Foreign_Investor', 'foreign_net'),
            ('Investment_Trust', 'trust_net')
        ]:
            x = (
                a[a['name'] == name]
                .groupby('date')['net']
                .sum()
                .rename(col)
            )

            d = d.merge(
                x, on='date', how='left'
            )

    except Exception:
        warnings.append('法人資料取得失敗')

    try:
        a = get(
            'TaiwanStockMarginPurchaseShortSale'
        )

        a = normalize_date(a)

        a = a.rename(
            columns={
                'MarginPurchaseTodayBalance':
                'margin_balance'
            }
        )

        a = a.drop_duplicates('date')

        d = d.merge(
            a[['date', 'margin_balance']],
            on='date',
            how='left'
        )

    except Exception:
        warnings.append('融資資料取得失敗')

    return d.reset_index(drop=True), warnings
