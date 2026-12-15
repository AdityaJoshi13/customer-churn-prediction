"""Download the IBM Telco data, load it into SQLite and build features with SQL."""
import sqlite3
import urllib.request

import pandas as pd

from config import DATA_URL, DB_PATH, RAW_CSV, SQL_FEATURES, DATA_DIR


def download() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if not RAW_CSV.exists():
        print(f"Downloading {DATA_URL}")
        urllib.request.urlretrieve(DATA_URL, RAW_CSV)


def build_features() -> pd.DataFrame:
    """Load the raw CSV into SQLite, run sql/features.sql and return the feature table."""
    download()
    raw = pd.read_csv(RAW_CSV, dtype={"TotalCharges": str})
    with sqlite3.connect(DB_PATH) as con:
        raw.to_sql("customers_raw", con, if_exists="replace", index=False)
        con.executescript(SQL_FEATURES.read_text())
        df = pd.read_sql("SELECT * FROM customer_features", con)
    return df


if __name__ == "__main__":
    df = build_features()
    print(df.shape)
    print(f"Churn rate: {df['churn'].mean():.3f}")
    print(df.head())
