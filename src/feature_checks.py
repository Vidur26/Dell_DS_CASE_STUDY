"""Evidence for feature choices: workload formulas, drift and ablations.

The model here is a quick, untuned diagnostic for comparing feature sets. It is not the final model.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold

from config import RANDOM_SEED, TARGET_COL
from evaluate import evaluate_regression
from feature_engineering import (
    BASE_FEATURES, CATEGORICAL_FEATURES, OPTIONAL_FEATURES, get_feature_columns,
)
from validation import Fold

MINUTES_PER_DAY = 1440
IS_CFI_CHANGE = pd.Timestamp("2025-10-01")  # last day before is_cfi jumps on 2025-10-02
# family_desc has more levels than the diagnostic model accepts; family_parent_desc stands in
DIAGNOSTIC_EXCLUDED = ["family_desc"]
NOISE_COL = "random_noise"
KIT_X_QTY_COL = "kit_x_quantity"


def compare_workload_formulas(train: pd.DataFrame) -> pd.DataFrame:
    """Correlate candidate workload measures with duration, overall and month by month."""
    kit, build = train["expected_kit_minutes"], train["expected_build_minutes"]
    qty = train["quantity_produced"]
    candidates = {
        "kit": kit,
        "log(kit)": np.log(kit),
        "kit + build": kit + build,
        "kit + build + burn": train["expected_total_minutes"],
        "kit / build": kit / build,
        "kit / quantity": kit / qty,
        "kit x quantity": kit * qty,
        "kit x sqrt(quantity)": kit * np.sqrt(qty),
        "quantity": qty,
        "order amount": train["order_amt"],
        "order amount / unit": train["order_amt_per_unit"],
    }
    month = train["kit_start"].dt.to_period("M")
    rows = {}
    for name, values in candidates.items():
        monthly = [values[idx].corr(train.loc[idx, TARGET_COL], method="spearman")
                   for idx in train.groupby(month).groups.values()]
        rows[name] = {
            "spearman": values.corr(train[TARGET_COL], method="spearman"),
            "pearson_capped": values.corr(train["kit_duration_mins_capped"]),
            "worst_month": min(monthly), "best_month": max(monthly),
        }
    return pd.DataFrame(rows).T.sort_values("spearman", ascending=False)


def summarize_drift(train: pd.DataFrame, inference: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Compare medians and means of numeric features in train, its last month and inference."""
    last_month = train[train["kit_start"] >= train["kit_start"].max().replace(day=1)]
    frames = {"train": train, "last_month": last_month, "inference": inference}
    return pd.concat({stat: pd.DataFrame({n: f[columns].agg(stat) for n, f in frames.items()})
                      for stat in ("median", "mean")}, axis=1)


def summarize_is_cfi(train: pd.DataFrame) -> pd.DataFrame:
    """Share of is_cfi = 1 and its correlation with duration, before and after the change."""
    period = np.where(train["kit_start"] <= IS_CFI_CHANGE, "before change", "after change")
    groups = {**dict(list(train.groupby(period))), "all train": train}
    return pd.DataFrame({name: {
        "rows": len(g), "share_is_cfi": g["is_cfi"].mean(),
        "mean_days": g[TARGET_COL].mean() / MINUTES_PER_DAY,
        "spearman_with_duration": g["is_cfi"].corr(g[TARGET_COL], method="spearman"),
    } for name, g in groups.items()}).T.loc[["before change", "after change", "all train"]]


def score_fold(fold: Fold, features: list[str]) -> dict:
    """Train on the capped target, score on the uncapped one. Errors are in days."""
    features = [c for c in features if c not in DIAGNOSTIC_EXCLUDED]
    x_train, x_valid = fold.train[features].copy(), fold.valid[features].copy()
    for col in [c for c in CATEGORICAL_FEATURES if c in features]:
        # Categories come from the training side only; unseen values become missing
        levels = pd.CategoricalDtype(sorted(x_train[col].unique()))
        x_train[col], x_valid[col] = x_train[col].astype(levels), x_valid[col].astype(levels)
    model = HistGradientBoostingRegressor(
        max_iter=200, learning_rate=0.05, min_samples_leaf=100, early_stopping=False,
        categorical_features="from_dtype", random_state=RANDOM_SEED)
    model.fit(x_train, fold.train["kit_duration_mins_capped"] / MINUTES_PER_DAY)
    return evaluate_regression(fold.valid[TARGET_COL] / MINUTES_PER_DAY, model.predict(x_valid))


def build_ablation_sets() -> dict[str, list[str]]:
    """Default features, then each optional group added and each default choice removed."""
    default = get_feature_columns()

    def without(*columns: str) -> list[str]:
        return [c for c in default if c not in columns]

    return {
        "default": default,
        "+ random noise (reference)": [*default, NOISE_COL],
        **{f"+ {group}": get_feature_columns(group) for group in OPTIONAL_FEATURES},
        "+ kit x quantity": [*default, KIT_X_QTY_COL],
        "- expected minutes": without(*BASE_FEATURES["product"]),
        "- order amount / unit": without("order_amt_per_unit"),
        "- order aggregates": without("order_line_count", "order_total_line_qty", "line_share_of_order"),
        "- ship date": without(*BASE_FEATURES["ship_date"]),
        "- timing": without(*BASE_FEATURES["timing"]),
    }


def add_ablation_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Add comparison-only columns: pure noise and the rejected quantity-scaled workload."""
    return df.assign(**{
        NOISE_COL: np.random.default_rng(RANDOM_SEED).normal(size=len(df)),
        KIT_X_QTY_COL: df["expected_kit_minutes"] * df["quantity_produced"],
    })


def run_ablation(folds: list[Fold], feature_sets: dict[str, list[str]]) -> pd.DataFrame:
    """Score each feature set on every fold. Negative RMSE change means better than the first set."""
    rows = {name: pd.concat({i: pd.Series(score_fold(f, cols)) for i, f in enumerate(folds)})
            for name, cols in feature_sets.items()}
    scores = pd.DataFrame(rows).T
    out = pd.DataFrame({m: scores.xs(m, axis=1, level=1).mean(axis=1) for m in ("MAE", "RMSE", "R2")})
    rmse = scores.xs("RMSE", axis=1, level=1)
    for i in rmse:
        out[f"rmse_change_fold{i}"] = rmse[i] - rmse[i].iloc[0]
    return out


def score_mean_baseline(folds: list[Fold]) -> pd.Series:
    """Average error in days when always predicting the training mean."""
    return pd.DataFrame([evaluate_regression(
        f.valid[TARGET_COL] / MINUTES_PER_DAY,
        np.full(len(f.valid), f.train["kit_duration_mins_capped"].mean() / MINUTES_PER_DAY),
    ) for f in folds]).mean()


def score_random_split(train: pd.DataFrame, n_folds: int = 3) -> pd.Series:
    """Same model under ordinary shuffled folds, to show how optimistic they are."""
    splitter = KFold(n_folds, shuffle=True, random_state=RANDOM_SEED)
    return pd.DataFrame([score_fold(Fold(train.iloc[a], train.iloc[b]), get_feature_columns())
                         for a, b in splitter.split(train)]).mean()
