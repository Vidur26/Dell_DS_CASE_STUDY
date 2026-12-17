"""Candidate models, time-ordered evaluation and the final fit.

Run `python src/train.py` to print the model comparison.

Assumptions (continued from feature_engineering.py; evidence is in the data quality notes)
A18 Hyperparameters are fixed, conservative values chosen in advance, not tuned on the folds.
A19 Tree counts come from early stopping on the last 33 days of each training period. The
    validation fold is never seen. The model is then refitted on the whole training period.
A20 Model choice uses whole-day predictions, because kit_end is a date: among models within
    0.01 days of the best MAE, take the lowest RMSE.
A21 The submission is one model refitted on all training rows, not an average of fold models,
    so that it learns from the most recent orders.

LightGBM and XGBoost need OpenMP (on macOS: `brew install libomp`).
"""
from dataclasses import dataclass, replace
from typing import Callable

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from config import DATA_PROCESSED_DIR, RANDOM_SEED, TARGET_COL
from evaluate import MINUTES_PER_DAY, score_models
from feature_engineering import CATEGORICAL_FEATURES, get_feature_columns
from validation import Fold, make_time_folds

CAPPED, RAW = "kit_duration_mins_capped", TARGET_COL
MAX_TREES = 1000
EARLY_STOPPING_ROUNDS = 50
MAE_TOLERANCE_DAYS = 0.01
LGB_PARAMS = dict(
    learning_rate=0.03, num_leaves=31, min_child_samples=200, colsample_bytree=0.8, subsample=0.8,
    subsample_freq=1, reg_lambda=5, random_state=RANDOM_SEED, n_jobs=4, verbose=-1)
XGB_PARAMS = dict(
    learning_rate=0.03, max_depth=5, min_child_weight=200, colsample_bytree=0.8, subsample=0.8,
    reg_lambda=5, random_state=RANDOM_SEED, n_jobs=4, enable_categorical=True)
XGB_OBJECTIVES = {"l1": "reg:absoluteerror", "l2": "reg:squarederror"}

Predictor = Callable[[pd.DataFrame], np.ndarray]


@dataclass(frozen=True)
class ModelSpec:
    name: str
    type: str                # "Baseline", "Linear" or "Boosting"
    algorithm: str           # "mean", "median", "weekday_mean", "weekday_median", "ridge", "lgb", "xgb"
    target: str = CAPPED
    loss: str = "l2"
    features: tuple[str, ...] = tuple(get_feature_columns())


@dataclass
class FittedModel:
    spec: ModelSpec
    predict_days: Predictor
    n_trees: int | None = None
    estimator: object = None

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Predicted duration in days, never negative."""
        return np.clip(np.asarray(self.predict_days(df), dtype=float), 0, None)


CANDIDATES = [
    ModelSpec("Overall mean", "Baseline", "mean"),
    ModelSpec("Overall median", "Baseline", "median"),
    ModelSpec("Weekday mean", "Baseline", "weekday_mean"),
    ModelSpec("Weekday median", "Baseline", "weekday_median"),
    ModelSpec("Ridge", "Linear", "ridge"),
    *[ModelSpec(f"{label} {loss.upper()}, {target_label} target", "Boosting", algorithm, target, loss)
      for label, algorithm in (("LightGBM", "lgb"), ("XGBoost", "xgb"))
      for loss in ("l2", "l1")
      for target_label, target in (("capped", CAPPED), ("raw", RAW))],
]


def _fit_baseline(spec: ModelSpec, train: pd.DataFrame) -> FittedModel:
    y = train[spec.target] / MINUTES_PER_DAY
    stat = spec.algorithm.removeprefix("weekday_")
    overall = y.agg(stat)
    if not spec.algorithm.startswith("weekday_"):
        return FittedModel(spec, lambda df: np.full(len(df), overall))
    by_weekday = y.groupby(train["day_of_week"]).agg(stat)
    return FittedModel(spec, lambda df: df["day_of_week"].map(by_weekday).fillna(overall).to_numpy())


def _fit_ridge(spec: ModelSpec, train: pd.DataFrame) -> FittedModel:
    features = list(spec.features)
    one_hot = [*[c for c in features if c in CATEGORICAL_FEATURES], "day_of_week"]
    skewed = [c for c in features if c.startswith(("expected_", "order_amt"))]
    numeric = [c for c in features if c not in one_hot + skewed]
    model = make_pipeline(
        ColumnTransformer([
            ("one_hot", OneHotEncoder(handle_unknown="ignore", min_frequency=50), one_hot),
            ("skewed", make_pipeline(SimpleImputer(strategy="median"), FunctionTransformer(np.log1p),
                                     StandardScaler()), skewed),
            ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
        ]),
        Ridge(alpha=100),
    ).fit(train[features], train[spec.target] / MINUTES_PER_DAY)
    return FittedModel(spec, lambda df: model.predict(df[features]), estimator=model)


def _make_encoder(train: pd.DataFrame, features: list[str]) -> Callable[[pd.DataFrame], pd.DataFrame]:
    """Use category levels seen in training only; unseen levels become missing."""
    levels = {c: pd.CategoricalDtype(sorted(train[c].unique())) for c in features if c in CATEGORICAL_FEATURES}
    return lambda df: df[features].astype(levels)


def _make_booster(spec: ModelSpec, n_trees: int, **extra):
    if spec.algorithm == "lgb":
        return lgb.LGBMRegressor(objective=spec.loss, n_estimators=n_trees, **LGB_PARAMS, **extra)
    return xgb.XGBRegressor(objective=XGB_OBJECTIVES[spec.loss], n_estimators=n_trees, **XGB_PARAMS, **extra)


def find_tree_count(spec: ModelSpec, train: pd.DataFrame) -> int:
    """Early stopping on the last 33 days of the training period (A19)."""
    inner = make_time_folds(train, n_folds=1)[0]
    encode = _make_encoder(inner.train, list(spec.features))
    x, y = encode(inner.train), inner.train[spec.target] / MINUTES_PER_DAY
    x_stop, y_stop = encode(inner.valid), inner.valid[spec.target] / MINUTES_PER_DAY
    if spec.algorithm == "lgb":
        model = _make_booster(spec, MAX_TREES).fit(
            x, y, eval_X=x_stop, eval_y=y_stop,
            callbacks=[lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False)])
        return model.best_iteration_
    model = _make_booster(spec, MAX_TREES, early_stopping_rounds=EARLY_STOPPING_ROUNDS)
    return model.fit(x, y, eval_set=[(x_stop, y_stop)], verbose=False).best_iteration + 1


def fit_model(spec: ModelSpec, train: pd.DataFrame) -> FittedModel:
    """Fit any candidate on the rows given."""
    if spec.type == "Baseline":
        return _fit_baseline(spec, train)
    if spec.type == "Linear":
        return _fit_ridge(spec, train)
    n_trees = find_tree_count(spec, train)
    encode = _make_encoder(train, list(spec.features))
    model = _make_booster(spec, n_trees).fit(encode(train), train[spec.target] / MINUTES_PER_DAY)
    return FittedModel(spec, lambda df: model.predict(encode(df)), n_trees, model)


def cross_validate(
    folds: list[Fold], specs: list[ModelSpec] = CANDIDATES
) -> tuple[pd.DataFrame, dict[str, list[FittedModel]]]:
    """Return validation rows with one prediction column per model, and the fitted models."""
    fitted = {spec.name: [fit_model(spec, f.train) for f in folds] for spec in specs}
    oof = pd.concat([
        f.valid.assign(fold=i, actual_days=f.valid[TARGET_COL] / MINUTES_PER_DAY,
                       **{name: models[i].predict(f.valid) for name, models in fitted.items()})
        for i, f in enumerate(folds)
    ], ignore_index=True)
    return oof, fitted


def model_types(specs: list[ModelSpec] = CANDIDATES) -> dict[str, str]:
    return {s.name: s.type for s in specs}


def select_model(scores: pd.DataFrame) -> str:
    """Apply rule A20 to the non-baseline rows of a whole-day score table."""
    models = scores.drop(index="Baseline", level="type")
    close = models[models["MAE"] <= models["MAE"].min() + MAE_TOLERANCE_DAYS]
    return close["RMSE"].idxmin()[1]


def get_spec(name: str) -> ModelSpec:
    return next(s for s in CANDIDATES if s.name == name)


def drop_features(spec: ModelSpec, name: str, columns: list[str]) -> ModelSpec:
    """Copy a model without some features, for sensitivity checks."""
    return replace(spec, name=name, features=tuple(c for c in spec.features if c not in columns))


def permutation_importance(
    folds: list[Fold], models: list[FittedModel], n_repeats: int = 3
) -> pd.DataFrame:
    """Rise in validation RMSE (days) when one feature is shuffled, for each fold."""
    rng = np.random.default_rng(RANDOM_SEED)
    result = {}
    for i, (fold, model) in enumerate(zip(folds, models)):
        actual = (fold.valid[TARGET_COL] / MINUTES_PER_DAY).to_numpy()

        def rmse(df: pd.DataFrame) -> float:
            return float(np.sqrt(np.mean((model.predict(df) - actual) ** 2)))

        base = rmse(fold.valid)
        result[f"fold{i}"] = {
            c: np.mean([rmse(fold.valid.assign(**{c: rng.permutation(fold.valid[c].array)}))
                        for _ in range(n_repeats)]) - base
            for c in model.spec.features}
    table = pd.DataFrame(result)
    table.insert(0, "mean", table.mean(axis=1))
    return table.sort_values("mean", ascending=False)


def main() -> None:
    folds = make_time_folds(pd.read_parquet(DATA_PROCESSED_DIR / "train_features.parquet"))
    oof, _ = cross_validate(folds)
    for label, whole_days in (("Unrounded predictions", False), ("Whole-day predictions", True)):
        scores = score_models(oof, model_types(), whole_days)
        print(f"\n{label}\n{scores.round(3).to_string()}")
    print(f"\nSelected model: {select_model(scores)}")


if __name__ == "__main__":
    main()
