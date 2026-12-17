"""Load the five raw parquet files and assess their quality.

Run `python src/data_loader.py` to print the assessment. Nothing is modified here;
cleaning rules live in preprocessing.py.
"""
from typing import NamedTuple

import pandas as pd

from config import DATA_RAW_DIR, ORDER_KEY

ORDER_DATE_COLS = ["download_date", "kit_start", "kit_end", "est_ship_date"]


class RawData(NamedTuple):
    train: pd.DataFrame
    inference: pd.DataFrame
    expected_minutes: pd.DataFrame
    calendar: pd.DataFrame
    capacity: pd.DataFrame


# Documented unique identifier of each table
TABLE_KEYS = {
    "train": ORDER_KEY,
    "inference": ORDER_KEY,
    "expected_minutes": ["family_desc"],
    "calendar": ["date"],
    "capacity": ["date"],
}


def load_datasets(raw_dir=DATA_RAW_DIR) -> RawData:
    """Read all five parquet files, preserving file row order."""
    data = RawData(*(pd.read_parquet(raw_dir / f"{name}.parquet") for name in RawData._fields))
    check_schema_alignment(data.train, data.inference)
    return data


def check_schema_alignment(train: pd.DataFrame, inference: pd.DataFrame) -> None:
    """Require inference to match train in column order and dtype, minus `kit_end`."""
    expected = train.drop(columns="kit_end").dtypes
    if list(expected.index) != list(inference.columns):
        raise ValueError("train (without kit_end) and inference have different columns or order")
    if not (expected == inference.dtypes).all():
        raise ValueError("train and inference have mismatched dtypes")


def summarize_tables(data: RawData) -> pd.DataFrame:
    """One row per table: shape, missing values and uniqueness of the documented key."""
    rows = []
    for name, df in data._asdict().items():
        key = TABLE_KEYS[name]
        rows.append({
            "table": name,
            "rows": len(df),
            "cols": df.shape[1],
            "missing_cells": int(df.isna().sum().sum()),
            "null_key_rows": int(df[key].isna().any(axis=1).sum()),
            "surplus_key_rows": int(df.duplicated(key).sum()),
        })
    return pd.DataFrame(rows).set_index("table")


def summarize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Dtype, missing count and cardinality of every column."""
    return pd.DataFrame({
        "dtype": df.dtypes.astype(str), "missing": df.isna().sum(), "unique": df.nunique(),
    })


def summarize_date_ranges(data: RawData) -> pd.DataFrame:
    """Min and max of each date column, and whether any value has a time of day."""
    rows = []
    for name, df in data._asdict().items():
        for col in [c for c in [*ORDER_DATE_COLS, "date"] if c in df.columns]:
            s = df[col].dropna()
            rows.append({
                "table": name, "column": col, "min": s.min().date(), "max": s.max().date(),
                "missing": int(df[col].isna().sum()),
                "has_time_of_day": bool((s != s.dt.normalize()).any()),
            })
    return pd.DataFrame(rows).set_index(["table", "column"])


def summarize_join_coverage(data: RawData) -> pd.DataFrame:
    """Share of order rows with a match in each supplementary table."""
    lookups = {
        "expected_minutes": ("family_desc", data.expected_minutes["family_desc"]),
        "calendar": ("kit_start", data.calendar["date"]),
        "capacity": ("kit_start", data.capacity["date"]),
    }
    orders = {"train": data.train, "inference": data.inference}
    return pd.DataFrame({
        name: {lookup: df[col].isin(keys.dropna()).mean() for lookup, (col, keys) in lookups.items()}
        for name, df in orders.items()
    })


def main() -> None:
    data = load_datasets()
    print("TABLES\n", summarize_tables(data), sep="")
    print("\nDATE RANGES\n", summarize_date_ranges(data), sep="")
    print("\nJOIN COVERAGE (share of rows matched)\n", summarize_join_coverage(data).round(4), sep="")
    for name, df in data._asdict().items():
        print(f"\nCOLUMNS: {name}\n", summarize_columns(df), sep="")
    print("\nSchema check passed: inference matches train minus kit_end (same column order and dtypes).")


if __name__ == "__main__":
    with pd.option_context("display.width", 160, "display.max_columns", None, "display.max_rows", None):
        main()
