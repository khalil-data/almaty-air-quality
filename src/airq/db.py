"""Load the processed tables into SQLite and run every query in sql/."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd

SCHEMA_FILE = "00_schema.sql"
TABLES = ("stations", "hourly", "daily", "weather_daily")


def connect(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path)
    con.execute("PRAGMA foreign_keys = ON")
    return con


def create_schema(con: sqlite3.Connection, sql_dir: Path) -> None:
    con.executescript((sql_dir / SCHEMA_FILE).read_text(encoding="utf-8"))


def load_tables(con: sqlite3.Connection, frames: dict[str, pd.DataFrame]) -> None:
    for table in TABLES:
        frame = frames[table]
        cols = [r[1] for r in con.execute(f"PRAGMA table_info({table})")]
        frame[cols].to_sql(table, con, if_exists="append", index=False)
    con.commit()


def query_files(sql_dir: Path) -> list[Path]:
    return sorted(p for p in sql_dir.glob("*.sql") if p.name != SCHEMA_FILE)


def run_queries(con: sqlite3.Connection, sql_dir: Path, out_dir: Path) -> dict[str, pd.DataFrame]:
    out_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    for path in query_files(sql_dir):
        df = pd.read_sql_query(path.read_text(encoding="utf-8"), con)
        df.to_csv(out_dir / f"sql_{path.stem}.csv", index=False, encoding="utf-8")
        results[path.stem] = df
    return results
