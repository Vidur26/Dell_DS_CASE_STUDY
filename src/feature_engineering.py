"""Build model features from the cleaned, joined frames.

Run `python src/feature_engineering.py` to write train and inference features to
data/processed/ (git-ignored).

Every function is deterministic, adds columns without dropping or reordering rows, and never
reads kit_end. Nothing is fitted here: order aggregates use only the frame passed in, so train
and inference must be passed separately. Encoding and imputation belong inside the folds.

Assumptions (continued from preprocessing.py; evidence is in the data quality notes)
A11 Expected minutes describe a whole order, not one unit, so they are not multiplied by quantity.
A12 order_amt and quantity_produced are order totals repeated on every line, so they are never summed.
A13 is_cfi changed meaning in October 2025. It is kept in the frame but off by default.
A14 est_ship_date is set before kitting starts, so time to ship date is safe to use.
A15 Working days are Monday to Friday, less the holidays listed in the calendar file.
A16 Capacity may be recorded after the fact, so its columns are off by default (replaces A10).
A17 Features that raised error on later periods in the ablation are off by default: fiscal week
    of quarter (under one year of history) and raw family names (hundreds of sparse levels).
"""
import numpy as np
import pandas as pd

from config import DATA_PROCESSED_DIR, TARGET_DERIVED_COLS
from data_loader import load_datasets
from preprocessing import MINUTE_COLS, build_datasets

# Features used by default
BASE_FEATURES = {
    "product": [*MINUTE_COLS, "expected_total_minutes", "is_expected_minutes_missing", "is_expected_burn_missing"],
    "order": [
        "quantity_produced", "line_qty", "order_amt", "order_amt_per_unit", "cfs_flag", "is_zero_order_amt",
        "order_line_count", "order_total_line_qty", "line_share_of_order",
    ],
    "timing": [
        "day_of_week", "is_weekend", "is_holiday", "is_eoq", "is_idc",
        "download_to_start_days",
    ],
    "ship_date": ["start_to_est_ship_days", "start_to_est_ship_workdays", "is_est_ship_before_start"],
    "category": ["mcid", "buid", "tie_num", "lob_desc"],
}
# Features that need a deliberate decision to switch on
OPTIONAL_FEATURES = {
    "is_cfi": ["is_cfi"],                                        # recording change (A13)
    "regular_hours": ["regular_hours"],                          # possibly post-hoc (A16)
    "overtime": ["ot_hours", "ot_flag", "total_shift_hours"],    # possibly post-hoc (A16)
    "fiscal_week": ["fiscal_qtr_weeknum"],                       # worse on future data (A17)
    "family_names": ["family_parent_desc", "family_desc"],       # worse on future data unless smoothed (A17)
}
CATEGORICAL_FEATURES = BASE_FEATURES["category"] + OPTIONAL_FEATURES["family_names"]

# Carried through for splitting, ordering and scoring; never model inputs
REFERENCE_COLS = ["row_id", "sales_order_id", "kit_start"]


def add_product_features(df: pd.DataFrame) -> pd.DataFrame:
    """Combine expected minutes without scaling by quantity (A11).

    Families with no burn time get a total of kit + build; families absent from the lookup stay NaN.
    """
    return df.assign(
        expected_total_minutes=df[MINUTE_COLS].sum(axis=1, min_count=1),
        is_expected_burn_missing=df["expected_burn_minutes"].isna().astype(int),
    )


def add_order_features(df: pd.DataFrame) -> pd.DataFrame:
    """Describe the whole sales order each line belongs to (A12)."""
    lines = df.groupby("sales_order_id")["line_qty"]
    total_line_qty = lines.transform("sum")
    return df.assign(
        order_line_count=lines.transform("size"),
        order_total_line_qty=total_line_qty,
        line_share_of_order=df["line_qty"] / total_line_qty,
        order_amt_per_unit=df["order_amt"] / df["quantity_produced"],
    )


def add_timing_features(df: pd.DataFrame, holidays: pd.DatetimeIndex) -> pd.DataFrame:
    """Measure the wait before kitting and the time left until the estimated ship date (A14, A15)."""
    to_ship = df["est_ship_date"] - df["kit_start"]
    has_ship_date = df["est_ship_date"].notna()
    workdays = pd.Series(np.nan, index=df.index)
    workdays[has_ship_date] = np.busday_count(
        df.loc[has_ship_date, "kit_start"].to_numpy().astype("datetime64[D]"),
        df.loc[has_ship_date, "est_ship_date"].to_numpy().astype("datetime64[D]"),
        holidays=holidays.to_numpy().astype("datetime64[D]"),
    )
    return df.assign(
        download_to_start_days=(df["kit_start"] - df["download_date"]).dt.days.astype(float),
        start_to_est_ship_days=to_ship.dt.days.astype(float),
        start_to_est_ship_workdays=workdays,
    )


def add_capacity_features(df: pd.DataFrame) -> pd.DataFrame:
    """Total the shift hours. Off by default in get_feature_columns (A16)."""
    return df.assign(total_shift_hours=df["regular_hours"] + df["ot_hours"])


def get_holidays(calendar: pd.DataFrame) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(calendar.loc[calendar["is_holiday"] == 1, "date"])


def engineer_features(df: pd.DataFrame, calendar: pd.DataFrame) -> pd.DataFrame:
    """Return references, all features (including optional ones) and, for train, target columns."""
    out = add_product_features(df)
    out = add_order_features(out)
    out = add_timing_features(out, get_holidays(calendar))
    out = add_capacity_features(out)
    targets = [c for c in TARGET_DERIVED_COLS if c in out.columns]
    return out[REFERENCE_COLS + get_feature_columns(*OPTIONAL_FEATURES) + targets]


def get_feature_columns(*optional_groups: str) -> list[str]:
    """Default model inputs, plus any OPTIONAL_FEATURES groups named, e.g. ("overtime",)."""
    columns = [c for group in BASE_FEATURES.values() for c in group]
    return columns + [c for group in optional_groups for c in OPTIONAL_FEATURES[group]]


def main() -> None:
    data = load_datasets()
    for name, df in zip(("train", "inference"), build_datasets(data)):
        features = engineer_features(df, data.calendar)
        path = DATA_PROCESSED_DIR / f"{name}_features.parquet"
        features.to_parquet(path, index=False)
        print(f"{name}: {len(features):,} rows, {len(get_feature_columns())} default features, saved to {path}")


if __name__ == "__main__":
    main()
