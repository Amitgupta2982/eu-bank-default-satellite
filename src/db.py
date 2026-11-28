"""Data-access layer: every analysis script reads the panel from the SQLite database through these helpers."""
import sqlite3
import pandas as pd
from config import ROOT

DB = ROOT / "data" / "capstone.db"


def query(sql, params=None):
    """Run a read-only SQL query against data/capstone.db and return a DataFrame."""
    with sqlite3.connect(f"file:{DB}?mode=ro", uri=True) as con:
        return pd.read_sql_query(sql, con, params=params)


def load_panel(where=None):
    """Load the analysis panel (optionally filtered with a SQL WHERE clause) with dates parsed."""
    sql = "SELECT * FROM panel_eu_irb" + (f" WHERE {where}" if where else "")
    df = query(sql)
    df["quarter_end"] = pd.to_datetime(df["quarter_end"])
    return df
