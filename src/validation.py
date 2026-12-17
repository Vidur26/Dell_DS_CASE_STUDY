"""Time-ordered, order-grouped validation splits and leakage checks."""
from typing import NamedTuple

import pandas as pd

from config import TARGET_DERIVED_COLS
from feature_engineering import engineer_features, get_feature_columns

# Match the real task: inference covers 33 days and starts after a 2-day gap (1-2 Feb 2026)
VALIDATION_DAYS = 33
GAP_DAYS = 2


class Fold(NamedTuple):
    train: pd.DataFrame
    valid: pd.DataFrame


def make_time_folds(
    df: pd.DataFrame, n_folds: int = 3, valid_days: int = VALIDATION_DAYS, gap_days: int = GAP_DAYS
) -> list[Fold]:
    """Expanding-window folds, oldest first; the last one ends on the final train date.

    Splitting on kit_start keeps each sales order whole, because all its lines share one start
    date. check_fold verifies this.

    Orders still open when validation begins stay in the training side, as they do in the real
    train/inference files. Removing them would keep only fast orders near the cut-off.
    """
    folds = []
    valid_end = df["kit_start"].max()
    for _ in range(n_folds):
        valid_start = valid_end - pd.Timedelta(days=valid_days - 1)
        fold = Fold(
            train=df[df["kit_start"] < valid_start - pd.Timedelta(days=gap_days)],
            valid=df[df["kit_start"].between(valid_start, valid_end)],
        )
        check_fold(fold)
        folds.append(fold)
        valid_end = valid_start - pd.Timedelta(days=1)
    return folds[::-1]


def check_fold(fold: Fold) -> None:
    """Require time order and no sales order on both sides."""
    if fold.train.empty or fold.valid.empty:
        raise ValueError("Fold has an empty side; reduce n_folds or valid_days")
    if fold.train["kit_start"].max() >= fold.valid["kit_start"].min():
        raise ValueError("Training rows overlap the validation period")
    if fold.valid["sales_order_id"].isin(fold.train["sales_order_id"]).any():
        raise ValueError("A sales order appears in both training and validation")


def describe_folds(folds: list[Fold]) -> pd.DataFrame:
    return pd.DataFrame([{
        "train_from": f.train["kit_start"].min().date(), "train_to": f.train["kit_start"].max().date(),
        "train_rows": len(f.train),
        "valid_from": f.valid["kit_start"].min().date(), "valid_to": f.valid["kit_start"].max().date(),
        "valid_rows": len(f.valid),
        "open_at_cutoff": int((f.train["kit_end"] >= f.valid["kit_start"].min()).sum()),
    } for f in folds]).rename_axis("fold")


def check_features(
    merged_train: pd.DataFrame, merged_inference: pd.DataFrame, calendar: pd.DataFrame
) -> pd.DataFrame:
    """Run every feature leakage and alignment check; returns one pass/fail row per check."""
    features = get_feature_columns()
    train = engineer_features(merged_train, calendar)
    inference = engineer_features(merged_inference, calendar)
    train_without_target = engineer_features(
        merged_train.drop(columns=TARGET_DERIVED_COLS), calendar)
    shuffled = engineer_features(merged_inference.sample(frac=1, random_state=0), calendar).sort_index()

    results = {
        "No target-derived column among features": not set(features) & set(TARGET_DERIVED_COLS),
        "Features identical when kit_end is removed": train_without_target.equals(
            train.drop(columns=TARGET_DERIVED_COLS)),
        "Features do not depend on row order": shuffled.equals(inference),
        "Inference row order unchanged": inference["row_id"].tolist() == list(range(len(inference))),
        "Train and inference feature dtypes match": train[features].dtypes.equals(inference[features].dtypes),
        "No sales order in both train and inference": not inference["sales_order_id"].isin(
            train["sales_order_id"]).any(),
    }
    return pd.DataFrame({"passed": results}).rename_axis("check")
