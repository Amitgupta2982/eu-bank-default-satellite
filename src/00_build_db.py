"""Step 0: load all project data into one SQLite database (data/capstone.db).

Run:  python src/00_build_db.py      (after 01_extract.py and 02_build_panel.py)

Tables
  eba_irb_cells       IRB original and defaulted exposure by bank, quarter, counterparty country, exposure class
  eba_bank_items      bank-level items (total assets, CET1 ratio, Stage 2 loans) by bank and quarter
  eba_country_codes   EBA country code lists by exercise
  eurostat_macro      Eurostat series in long format (dataset, geo, time, value)
  ecb_mir             ECB MFI interest rates in long format (series, geo, time, value)
  panel_eu_irb        analysis panel: one row per bank x counterparty country x exposure class x quarter
Views
  v_rq12              complete records for RQ1-RQ2 (outcome and all lagged inputs present)
  v_rq34              complete records for RQ3-RQ4 (next-quarter target also present)
"""
import sqlite3
import pandas as pd
from config import RAW, INTERIM, PROCESSED, ROOT

DB = ROOT / "data" / "capstone.db"
FEATS = ["unemp", "d_unemp", "gdp_growth", "hpi_growth", "inflation", "lt_rate",
         "log_assets", "cet1_ratio", "stage2_share"]

TABLES = {
    "eba_irb_cells": INTERIM / "eba_irb_cells.csv",
    "eba_bank_items": INTERIM / "eba_bank_items.csv",
    "eba_country_codes": INTERIM / "eba_country_codes.csv",
    "eurostat_macro": RAW / "eurostat_macro_long.csv",
    "ecb_mir": RAW / "ecb_mir_long.csv",
    "panel_eu_irb": PROCESSED / "panel_eu_irb.csv",
}
INDEXES = {
    "eba_irb_cells": ["lei", "period"],
    "eba_bank_items": ["lei", "period"],
    "eurostat_macro": ["dataset", "geo", "time"],
    "ecb_mir": ["series", "geo", "time"],
    "panel_eu_irb": ["lei", "cpty_country", "exposure_class", "quarter_end"],
}


def build():
    DB.unlink(missing_ok=True)
    con = sqlite3.connect(DB)
    for name, path in TABLES.items():
        df = pd.read_csv(path, dtype={"ISO_code": str}, keep_default_na=(name != "eba_country_codes"))
        df.to_sql(name, con, index=False)
        con.execute(f"CREATE INDEX ix_{name} ON {name} ({', '.join(INDEXES.get(name, [df.columns[0]]))})")
        print(f"{name:<18} {len(df):>8,} rows")
    cond = " AND ".join(f"{c} IS NOT NULL" for c in FEATS + ["d_der"])
    con.execute(f"CREATE VIEW v_rq12 AS SELECT * FROM panel_eu_irb WHERE {cond}")
    con.execute(f"CREATE VIEW v_rq34 AS SELECT * FROM panel_eu_irb WHERE {cond} AND rise_next IS NOT NULL")
    con.commit()
    for v in ["v_rq12", "v_rq34"]:
        print(f"{v:<18} {con.execute(f'SELECT COUNT(*) FROM {v}').fetchone()[0]:>8,} rows")
    con.close()


if __name__ == "__main__":
    build()
