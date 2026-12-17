"""Clean the raw tables and join them into model-ready train and inference frames.

Run `python src/preprocessing.py` to write both frames to data/processed/ (git-ignored).

Assumptions (evidence is in reports/VidurSrungarakavi_DS_Case_DataQualityNotes_2026.md)
A1  All dates are day-precision, so kit_duration_mins is always a multiple of 1,440.
A2  kit_end < kit_start means kit_start was overwritten. The true start is unknown, so
    these training rows are dropped rather than repaired.
A3  Train only contains orders with kit_end >= 2025-03-10. Orders started before then are
    present only if they ran long, so they are dropped as a biased sample.
A4  Durations over 14 days are treated as real delays: kept and flagged. A capped copy of
    the target is provided for training; evaluation should use the uncapped target.
A5  est_ship_date 1900-01-01 is a "missing" placeholder. Other implausible ship dates are
    kept and flagged.
A6  quantity_produced = 0 is an entry error; line_qty is used instead.
A7  Orders sharing sales_order_id + family_desc but not tie_num are separate product lines,
    so they are kept.
A8  Families absent from expected_minutes stay NaN with a flag. Any imputation belongs
    inside the modelling folds.
A9  The calendar applies to our factory even though its masked site code differs.
A10 Replaced by A16 in feature_engineering.py: capacity hours may be recorded after the fact,
    so they are joined here but are not used as features by default.

Inference rows are never dropped or reordered.
"""
import pandas as pd

from config import DATA_PROCESSED_DIR, TARGET_COL
from data_loader import ORDER_DATE_COLS, RawData, load_datasets

MINUTES_PER_DAY = 24 * 60
TRAIN_WINDOW_START = pd.Timestamp("2025-03-10")  # earliest kit_end in train (A3)
LONG_DURATION_MINS = 14 * MINUTES_PER_DAY        # 99.9th percentile of train durations (A4)
MISSING_DATE_PLACEHOLDER = pd.Timestamp("1900-01-01")

MINUTE_COLS = ["expected_build_minutes", "expected_burn_minutes", "expected_kit_minutes"]
ID_CODE_COLS = ["buid", "tie_num"]
QUANTITY_COLS = ["quantity_produced", "line_qty"]


def clean_orders(orders: pd.DataFrame) -> pd.DataFrame:
    """Fix types and flag anomalies. Applied identically to train and inference; keeps all rows."""
    df = orders.copy()
    # Position in the source file, used to return predictions in the original order
    df.insert(0, "row_id", range(len(df)))

    for col in [c for c in ORDER_DATE_COLS if c in df.columns]:
        df[col] = pd.to_datetime(df[col])
    # These arrive as Decimal objects: codes become strings, quantities become integers
    df[ID_CODE_COLS] = df[ID_CODE_COLS].astype("int64").astype(str)
    df[QUANTITY_COLS] = df[QUANTITY_COLS].astype("int64")

    df["quantity_produced"] = df["quantity_produced"].mask(df["quantity_produced"] == 0, df["line_qty"])  # A6
    df["est_ship_date"] = df["est_ship_date"].mask(df["est_ship_date"] == MISSING_DATE_PLACEHOLDER)       # A5

    df["is_download_date_missing"] = df["download_date"].isna().astype(int)
    df["is_est_ship_missing"] = df["est_ship_date"].isna().astype(int)
    df["is_est_ship_before_start"] = (df["est_ship_date"] < df["kit_start"]).astype(int)
    df["is_zero_order_amt"] = (df["order_amt"] == 0).astype(int)
    return df


def add_target(train: pd.DataFrame) -> pd.DataFrame:
    """Add the regression target (A1) and its capped and flagged variants (A4)."""
    df = train.copy()
    df[TARGET_COL] = (df["kit_end"] - df["kit_start"]).dt.total_seconds() / 60
    df["kit_duration_mins_capped"] = df[TARGET_COL].clip(upper=LONG_DURATION_MINS)
    df["is_long_duration"] = (df[TARGET_COL] > LONG_DURATION_MINS).astype(int)
    return df


def drop_invalid_training_rows(train: pd.DataFrame) -> pd.DataFrame:
    """Remove rows whose target is wrong (A2) or selected on the outcome (A3)."""
    ends_before_start = train[TARGET_COL] < 0
    before_window = train["kit_start"] < TRAIN_WINDOW_START
    return train[~(ends_before_start | before_window)].reset_index(drop=True)


def clean_expected_minutes(expected: pd.DataFrame) -> pd.DataFrame:
    """Drop the row with no family name and convert Decimal minutes to float."""
    df = expected.dropna(subset=["family_desc"]).copy()
    df[MINUTE_COLS] = df[MINUTE_COLS].astype(float)
    return df


def clean_calendar(calendar: pd.DataFrame) -> pd.DataFrame:
    """Drop the calendar's site code, which never matches the order site (A9)."""
    return calendar.drop(columns="site")


def clean_capacity(capacity: pd.DataFrame) -> pd.DataFrame:
    """Reduce capacity from one row per order to one row per date.

    Repeated rows for a date are identical, so no aggregation is needed. If that ever stops
    being true, the many-to-one check in merge_supplementary fails.
    """
    df = capacity.dropna(subset=["date"]).drop_duplicates().copy()
    # 2025-11-01 reports overtime hours while its flag says there was none
    df["ot_flag"] = (df["ot_hours"] > 0).astype(int)
    return df


def merge_supplementary(
    orders: pd.DataFrame, expected: pd.DataFrame, calendar: pd.DataFrame, capacity: pd.DataFrame
) -> pd.DataFrame:
    """Left-join the cleaned lookups, guaranteeing unchanged row count and order.

    Calendar and capacity join on the kit_start date only; kit_end is never used, so no
    information about the outcome enters the features.
    """
    df = orders.assign(kit_start_date=orders["kit_start"].dt.normalize())
    df = df.merge(expected, on="family_desc", how="left", validate="many_to_one")
    for lookup in (calendar, capacity):
        lookup = lookup.rename(columns={"date": "kit_start_date"})
        df = df.merge(lookup, on="kit_start_date", how="left", validate="many_to_one")
    df["is_expected_minutes_missing"] = df["expected_kit_minutes"].isna().astype(int)  # A8

    if not df["row_id"].equals(orders["row_id"]):
        raise ValueError("Join changed the number or order of order rows")
    return df


def build_datasets(data: RawData) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (train, inference), cleaned and joined."""
    lookups = (
        clean_expected_minutes(data.expected_minutes),
        clean_calendar(data.calendar),
        clean_capacity(data.capacity),
    )
    train = drop_invalid_training_rows(add_target(clean_orders(data.train)))
    return merge_supplementary(train, *lookups), merge_supplementary(clean_orders(data.inference), *lookups)


def main() -> None:
    data = load_datasets()
    train, inference = build_datasets(data)
    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    for name, raw, df in [("train", data.train, train), ("inference", data.inference, inference)]:
        path = DATA_PROCESSED_DIR / f"{name}_merged.parquet"
        df.to_parquet(path, index=False)
        print(f"{name}: {len(raw):,} raw rows -> {len(df):,} rows x {df.shape[1]} columns, saved to {path}")


if __name__ == "__main__":
    main()
