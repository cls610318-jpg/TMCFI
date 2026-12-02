
import os
import requests
import pandas as pd
import yfinance as yf

VERSION = '1.1.1'
START = '2019-10-01'
API = 'https://api.finmindtrade.com/api/v4/data'


def fetch(stock, token=''):
    warnings = []
    stock = str(stock).strip()
    token = (token or os.getenv('FINMIND_TOKEN', '')).strip()

    def get(dataset):
        params = {
            'dataset': dataset,
            'data_id': stock,
            'start_date': START
        }

        if token:
            params['token'] = token

        try:
            response = requests.get(
                API,
                params=params,
                timeout=45
            )
        except requests.Timeout:
            raise ValueError(
                f'{dataset}: API 連線逾時'
            ) from None
        except requests.RequestException:
            raise ValueError(
                f'{dataset}: 網路連線失敗'
            ) from None

        if response.status_code != 200:
            raise ValueError(
                f'{dataset}: HTTP {response.status_code}'
            )

        try:
            result = response.json()
        except ValueError:
            raise ValueError(
                f'{dataset}: API 回傳格式錯誤'
            ) from None

        if result.get('status') != 200:
            raise ValueError(
                f'{dataset}: API 狀態 '
                f'{result.get("status")}'
            )

        if not result.get('data'):
            raise ValueError(
                f'{dataset}: 無可用資料'
            )

        return pd.DataFrame(result['data'])

    def normalize_date(data):
        data = data.copy()
        data['date'] = pd.to_datetime(
            data['date'],
            errors='coerce'
        ).dt.strftime('%Y-%m-%d')

        return data.dropna(subset=['date'])

    def numeric(data, columns):
        for col in columns:
            if col in data.columns:
                data[col] = pd.to_numeric(
                    data[col], errors='coerce'
                )
        return data

    def clean_price(data):
        data = normalize_date(data)
        data = numeric(
            data, ['adj_close', 'volume']
        )
        data = data.dropna(
            subset=['date', 'adj_close']
        )
        data = data[data['adj_close'] > 0]
        data = data.drop_duplicates('date')
        data = data.sort_values('date')

        if data.empty:
            raise ValueError('沒有有效歷史股價')

        return data

    # 1. 還原股價及成交量

    try:
        d = get('TaiwanStockPriceAdj').rename(
            columns={
                'close': 'adj_close',
                'Trading_Volume': 'volume'
            }
        )

        d = clean_price(
            d[['date', 'adj_close', 'volume']]
        )
        source = 'FinMind'

    except Exception as e:
        warnings.append(
            f'FinMind 股價失敗: {type(e).__name__}'
        )
        if isinstance(e, ValueError):
            warnings.append(str(e))

        d = None

        for suffix in ['.TW', '.TWO']:
            try:
                y = yf.Ticker(
                    stock + suffix
                ).history(
                    start=START,
                    auto_adjust=True
                )

                if y.empty:
                    continue

                y = y.reset_index()

                y = y.rename(columns={
                    'Date': 'date',
                    'Close': 'adj_close',
                    'Volume': 'volume'
                })

                d = clean_price(
                    y[['date', 'adj_close', 'volume']]
                )
                source = 'Yahoo Finance' + suffix
                break

            except Exception:
                continue

        if d is None:
            raise ValueError(
                'FinMind 與 Yahoo Finance '
                '股價下載皆失敗'
            )

    d['price_source'] = source
    warnings.append(f'實際股價來源: {source}')

    # 2. 原始成交金額

    try:
        a = normalize_date(
            get('TaiwanStockPrice')
        )

        a = a.rename(columns={
            'Trading_money': 'trading_value'
        })

        a = numeric(a, ['trading_value'])
        a = a.drop_duplicates('date')

        d = d.merge(
            a[['date', 'trading_value']],
            on='date',
            how='left'
        )

    except Exception as e:
        warnings.append(
            '成交金額資料失敗: '
            + (str(e) if isinstance(e, ValueError)
               else type(e).__name__)
        )

    # 3. 三大法人

    try:
        a = normalize_date(
            get(
                'TaiwanStockInstitutionalInvestorsBuySell'
            )
        )

        a = numeric(a, ['buy', 'sell'])
        a['net'] = a['buy'] - a['sell']

        groups = {
            'foreign_net': ['Foreign_Investor'],
            'trust_net': ['Investment_Trust'],
            'dealer_self_net': ['Dealer_self'],
            'dealer_hedge_net': ['Dealer_Hedging']
        }

        for col, names in groups.items():
            part = a[a['name'].isin(names)]

            if part.empty:
                warnings.append(
                    f'{col}: 無對應法人分類'
                )
                continue

            x = (
                part.groupby('date')['net']
                .sum(min_count=1)
                .rename(col)
            )

            d = d.merge(
                x, on='date', how='left'
            )

        dealer_cols = [
            'dealer_self_net',
            'dealer_hedge_net'
        ]

        if set(dealer_cols) <= set(d.columns):
            d['dealer_net'] = d[
                dealer_cols
            ].sum(axis=1, min_count=2)

        total_cols = [
            'foreign_net',
            'trust_net',
            'dealer_net'
        ]

        if set(total_cols) <= set(d.columns):
            d['institution_net'] = d[
                total_cols
            ].sum(axis=1, min_count=3)

    except Exception as e:
        warnings.append(
            '法人資料失敗: '
            + (str(e) if isinstance(e, ValueError)
               else type(e).__name__)
        )

    # 4. 融資融券

    try:
        a = normalize_date(
            get(
                'TaiwanStockMarginPurchaseShortSale'
            )
        )

        a = a.rename(columns={
            'MarginPurchaseTodayBalance':
                'margin_balance',
            'ShortSaleTodayBalance':
                'short_balance'
        })

        cols = [
            c for c in [
                'margin_balance',
                'short_balance'
            ] if c in a.columns
        ]

        if not cols:
            raise ValueError('缺少信用交易欄位')

        a = numeric(a, cols)
        a = a.drop_duplicates('date')

        d = d.merge(
            a[['date'] + cols],
            on='date',
            how='left'
        )

        if 'margin_balance' in d:
            d['margin_change'] = (
                d['margin_balance'].diff()
            )

        if 'short_balance' in d:
            d['short_change'] = (
                d['short_balance'].diff()
            )

        if {
            'margin_balance',
            'short_balance'
        } <= set(d.columns):
            d['short_margin_ratio'] = (
                d['short_balance']
                / d['margin_balance'].replace(
                    0, float('nan')
                )
            )

    except Exception as e:
        warnings.append(
            '融資融券資料失敗: '
            + (str(e) if isinstance(e, ValueError)
               else type(e).__name__)
        )

    # 5. 成交量動能

    d = d.sort_values('date')

    d['volume_ma5'] = (
        d['volume'].rolling(5).mean()
    )

    d['volume_ma20'] = (
        d['volume'].rolling(20).mean()
    )

    d['volume_ratio'] = (
        d['volume']
        / d['volume_ma20'].replace(
            0, float('nan')
        )
    )

    # 6. 資料品質檢查

    expected = [
        'adj_close',
        'volume',
        'trading_value',
        'foreign_net',
        'trust_net',
        'dealer_net',
        'institution_net',
        'margin_balance',
        'short_balance'
    ]

    for col in expected:
        if col not in d.columns:
            warnings.append(
                f'{col}: 尚未取得資料'
            )
            continue

        coverage = d[col].notna().mean()

        if coverage < 0.95:
            warnings.append(
                f'{col}: 資料覆蓋率 '
                f'{coverage:.1%}'
            )

    warnings.append(
        f'Collector V{VERSION} | '
        f'共 {len(d)} 筆 | '
        f'{d.date.min()} ~ {d.date.max()}'
    )

    return d.reset_index(drop=True), warnings
