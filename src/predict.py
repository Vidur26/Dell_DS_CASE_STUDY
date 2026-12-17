"""Fit the selected model on all training rows and save kit_end predictions.

Run `python src/predict.py` after `python src/feature_engineering.py`.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from config import DATA_PROCESSED_DIR, DATA_RAW_DIR, PREDICTIONS_DIR
from evaluate import to_whole_days
from train import fit_model, get_spec

SELECTED_MODEL = "XGBoost L2, raw target"  # chosen by rule A20 in train.py
PREDICTIONS_FILE = "VidurSrungarakavi_DS_Case_Predictions_2026.npy"


def predict_kit_end(kit_start: pd.Series, predicted_days: np.ndarray) -> np.ndarray:
    """Add whole-day durations to kit_start. Returns datetime64[ns], like kit_end in train."""
    durations = pd.to_timedelta(to_whole_days(predicted_days), unit="D")
    return (pd.DatetimeIndex(kit_start) + durations).to_numpy().astype("datetime64[ns]")


def save_predictions(kit_end: np.ndarray, raw_inference: pd.DataFrame, features: pd.DataFrame) -> Path:
    """Check the array against the raw inference file, then save it in that exact order."""
    for col in ("sales_order_id", "kit_start"):
        if not np.array_equal(raw_inference[col].to_numpy(), features[col].to_numpy()):
            raise ValueError(f"Features are not in inference row order ({col} differs)")
    if len(kit_end) != len(raw_inference) or np.isnat(kit_end).any():
        raise ValueError("Predictions are missing or incomplete")
    if (kit_end < raw_inference["kit_start"].to_numpy()).any():
        raise ValueError("A predicted kit_end is before kit_start")
    path = PREDICTIONS_DIR / PREDICTIONS_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, kit_end)
    return path


def main() -> None:
    train = pd.read_parquet(DATA_PROCESSED_DIR / "train_features.parquet")
    inference = pd.read_parquet(DATA_PROCESSED_DIR / "inference_features.parquet")
    raw_inference = pd.read_parquet(DATA_RAW_DIR / "inference.parquet")
    model = fit_model(get_spec(SELECTED_MODEL), train)
    kit_end = predict_kit_end(inference["kit_start"], model.predict(inference))
    path = save_predictions(kit_end, raw_inference, inference)
    print(f"{SELECTED_MODEL} ({model.n_trees} trees): saved {len(kit_end):,} predictions to {path}")


if __name__ == "__main__":
    main()
