"""Historical close-to-close paper ledger using the existing TMCFI rules."""

import pandas as pd

from backtest_v21 import DEFAULT_PARAMS, build_events


LEDGER_COLUMNS = [
    "stock_id", "signal_date", "cri_observation_date", "cri_value",
    "entry_date", "entry_price", "exit_date", "exit_price", "status", "net_trade_return",
]


def paper_ledger(daily, as_of):
    required = {"date", "stock_id", "adj_close", "cri"}
    if not required.issubset(daily.columns):
        raise ValueError("日線資料需要 date、stock_id、adj_close、cri")
    values = daily[list(sorted(required))].copy()
    values["date"] = pd.to_datetime(values["date"], format="%Y-%m-%d", errors="raise")
    if values[["date", "stock_id"]].isna().any().any():
        raise ValueError("日期與股票代號不可缺漏")
    values["stock_id"] = values["stock_id"].astype(str)
    values["adj_close"] = pd.to_numeric(values["adj_close"], errors="raise")
    values["cri"] = pd.to_numeric(values["cri"], errors="raise")
    if not values["cri"].dropna().between(0, 100).all():
        raise ValueError("CRI 必須在 0 與 100 之間")

    cutoff = pd.Timestamp(as_of).normalize()
    if pd.isna(cutoff):
        raise ValueError("回放截止日不可缺漏")
    visible = values.loc[values["date"].le(cutoff)]
    event_settings = {key: DEFAULT_PARAMS[key] for key in ("before", "after", "fall", "rise", "cooldown", "cost")}
    events = build_events(visible, **event_settings)
    if events.empty:
        return pd.DataFrame(columns=LEDGER_COLUMNS)

    lag = DEFAULT_PARAMS["lag"]
    cri_col = f"cri_lag_{lag}"
    observed = f"signal_date_{lag}"
    signals = events.loc[events[cri_col].ge(DEFAULT_PARAMS["threshold"])].copy()
    prices = visible.set_index(["stock_id", "date"])["adj_close"]
    for leg in ("entry", "exit"):
        keys = pd.MultiIndex.from_frame(signals[["stock_id", f"{leg}_date"]])
        signals[f"{leg}_price"] = prices.reindex(keys).to_numpy()
    signals["status"] = "等待進場"
    signals.loc[signals["entry_date"].notna(), "status"] = "持倉中"
    signals.loc[signals["exit_date"].notna(), "status"] = "已平倉"
    signals = signals.rename(columns={
        "date": "signal_date", observed: "cri_observation_date",
        cri_col: "cri_value", "trade_return": "net_trade_return",
    })
    return signals[LEDGER_COLUMNS].reset_index(drop=True)


def realized_metrics(ledger):
    trades = ledger["net_trade_return"].dropna()
    return {
        "signals": len(ledger),
        "closed_trades": len(trades),
        "win_rate": trades.gt(0).mean() if len(trades) else None,
        "mean_net_return": trades.mean() if len(trades) else None,
    }
