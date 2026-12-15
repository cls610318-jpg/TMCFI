"""Persist one local paper-ledger snapshot per completed session."""

from argparse import ArgumentParser
from contextlib import closing
from datetime import date
from io import StringIO
from pathlib import Path
import sqlite3

import pandas as pd

from paper_v23 import paper_ledger


def save_close(db, daily, as_of):
    cutoff = date.fromisoformat(as_of).isoformat()
    dates = pd.to_datetime(daily["date"], format="%Y-%m-%d", errors="raise")
    if not dates.eq(cutoff).any():
        raise ValueError(f"{cutoff} 沒有對應的收盤資料")
    ledger = paper_ledger(daily, cutoff)
    snapshot = ledger.to_json(orient="table", index=False, date_format="iso", double_precision=15)
    with closing(sqlite3.connect(db)) as connection, connection:
        connection.execute(
            "CREATE TABLE IF NOT EXISTS paper_closes (as_of TEXT PRIMARY KEY, ledger_json TEXT NOT NULL)"
        )
        connection.execute(
            "INSERT INTO paper_closes (as_of, ledger_json) VALUES (?, ?) "
            "ON CONFLICT (as_of) DO UPDATE SET ledger_json = excluded.ledger_json",
            (cutoff, snapshot),
        )
    return ledger


def latest_close(db):
    if not Path(db).is_file():
        return None
    with closing(sqlite3.connect(db)) as connection:
        row = connection.execute(
            "SELECT as_of, ledger_json FROM paper_closes ORDER BY as_of DESC LIMIT 1"
        ).fetchone()
    return (row[0], pd.read_json(StringIO(row[1]), orient="table")) if row else None


def main():
    parser = ArgumentParser()
    parser.add_argument("daily_csv", type=Path)
    parser.add_argument("db", type=Path)
    parser.add_argument("--as-of", required=True)
    args = parser.parse_args()
    daily = pd.read_csv(args.daily_csv, dtype={"stock_id": str})
    ledger = save_close(args.db, daily, args.as_of)
    print(f"{args.as_of} 已保存 {len(ledger)} 筆模擬交易")


if __name__ == "__main__":
    main()
