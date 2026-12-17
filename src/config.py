from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = BASE_DIR / "data" / "raw"
DATA_PROCESSED_DIR = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"
PREDICTIONS_DIR = BASE_DIR / "outputs" / "predictions"
FIGURES_DIR = BASE_DIR / "outputs" / "figures"
REPORTS_DIR = BASE_DIR / "reports"

RANDOM_SEED = 42
TARGET_COL = "kit_duration_mins"

# Unique identifier per the case-study data dictionary
ORDER_KEY = ["sales_order_id", "family_desc"]

# Columns derived from kit_end. They exist on train only and must never be features.
TARGET_DERIVED_COLS = [
    "kit_end",
    TARGET_COL,
    "kit_duration_mins_capped",
    "is_long_duration",
]
