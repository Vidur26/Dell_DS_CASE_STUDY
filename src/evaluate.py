"""Metrics and error diagnostics. All inputs and errors here are in days unless stated."""
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from config import RANDOM_SEED

MINUTES_PER_DAY = 1440
WEEKDAYS = ["Saturday", "Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
DURATION_BANDS = {"0-1 days": (0, 1), "2-3 days": (2, 3), "4-7 days": (4, 7),
                  "8-14 days": (8, 14), "over 14 days": (15, np.inf)}
LEAD_TIME_BANDS = {"past due": (-np.inf, -1), "0-14 days": (0, 14), "15-60 days": (15, 60),
                   "61-120 days": (61, 120), "over 120 days": (121, np.inf)}


def evaluate_regression(y_true, y_pred) -> dict:
    """Compute standard regression metrics for kit cycle time prediction."""
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred)),
    }


def to_whole_days(days: np.ndarray) -> np.ndarray:
    """Round to the nearest whole day (halves up), because kit_end has no time of day."""
    return np.floor(np.asarray(days) + 0.5)


def summarize_errors(y_true: pd.Series, y_pred: pd.Series) -> dict:
    """Standard metrics plus bias and hit rates."""
    error = y_pred - y_true
    return {
        **evaluate_regression(y_true, y_pred),
        "bias": error.mean(),
        "exact_day": (error.abs() < 0.5).mean(),
        "within_1_day": (error.abs() <= 1).mean(),
    }


def score_models(oof: pd.DataFrame, models: dict[str, str], whole_days: bool) -> pd.DataFrame:
    """Score each model on every fold; returns metrics averaged over folds, plus MAE in minutes.

    oof: validation rows with `fold`, `actual_days` and one prediction column per model.
    models: model name -> type label, so baselines stay clearly separated in the table.
    """
    rows = []
    for name, kind in models.items():
        by_fold = score_by_fold(oof, name, whole_days)
        rows.append({"type": kind, "model": name, **by_fold.mean(), "MAE_minutes": by_fold["MAE"].mean() * MINUTES_PER_DAY})
    return pd.DataFrame(rows).set_index(["type", "model"])


def score_by_fold(oof: pd.DataFrame, model: str, whole_days: bool = True) -> pd.DataFrame:
    """Metrics for one model on each validation fold."""
    return pd.DataFrame({
        fold: summarize_errors(g["actual_days"], to_whole_days(g[model]) if whole_days else g[model])
        for fold, g in oof.groupby("fold")
    }).T.rename_axis("fold")


def compare_with_baseline(
    oof: pd.DataFrame, model: str, baseline: str, whole_days: bool = True, n_boot: int = 2000
) -> pd.DataFrame:
    """Model minus baseline on pooled folds, with 95% intervals. Negative means the model is better.

    Whole start dates are resampled, because orders started on one day share the same conditions
    and are not independent.
    """
    pred = {m: to_whole_days(oof[m]) if whole_days else oof[m].to_numpy() for m in (model, baseline)}
    errors = pd.DataFrame({m: p - oof["actual_days"].to_numpy() for m, p in pred.items()})
    stats = pd.DataFrame({
        "n": 1, **{f"abs_{m}": errors[m].abs() for m in pred}, **{f"sq_{m}": errors[m] ** 2 for m in pred},
    }).groupby(oof["kit_start"].to_numpy()).sum()

    def differences(total: pd.DataFrame) -> pd.DataFrame:
        mae = (total[f"abs_{model}"] - total[f"abs_{baseline}"]) / total["n"]
        rmse = np.sqrt(total[f"sq_{model}"] / total["n"]) - np.sqrt(total[f"sq_{baseline}"] / total["n"])
        return pd.DataFrame({"MAE": mae, "RMSE": rmse})

    rng = np.random.default_rng(RANDOM_SEED)
    draws = rng.multinomial(len(stats), np.full(len(stats), 1 / len(stats)), size=n_boot)
    boot = differences(pd.DataFrame(draws @ stats.to_numpy(), columns=stats.columns))
    return pd.DataFrame({
        "difference": differences(stats.sum().to_frame().T).iloc[0],
        "low_95": boot.quantile(0.025), "high_95": boot.quantile(0.975),
    })


def _score_groups(oof: pd.DataFrame, groups: pd.Series, model: str, baseline: str) -> pd.DataFrame:
    rows = {}
    for name, g in oof.groupby(groups, observed=True):
        pred, base = to_whole_days(g[model]), to_whole_days(g[baseline])
        error = pred - g["actual_days"]
        rows[name] = {
            "orders": len(g), "share": len(g) / len(oof), "mean_actual": g["actual_days"].mean(),
            "mean_predicted": pred.mean(), "MAE": error.abs().mean(),
            "RMSE": np.sqrt((error ** 2).mean()), "bias": error.mean(),
            "baseline_MAE": (base - g["actual_days"]).abs().mean(),
            "baseline_RMSE": np.sqrt(((base - g["actual_days"]) ** 2).mean()),
        }
    return pd.DataFrame(rows).T


def _assign_bands(values: pd.Series, bands: dict) -> pd.Series:
    labels = pd.Series(pd.NA, index=values.index, dtype=object)
    for name, (low, high) in bands.items():
        labels[values.between(low, high)] = name
    return labels.astype(pd.CategoricalDtype(list(bands), ordered=True))


def errors_by_weekday(oof: pd.DataFrame, model: str, baseline: str) -> pd.DataFrame:
    names = oof["day_of_week"].map(dict(enumerate(WEEKDAYS, start=1)))
    return _score_groups(oof, names, model, baseline).reindex(WEEKDAYS)


def errors_by_duration(oof: pd.DataFrame, model: str, baseline: str) -> pd.DataFrame:
    """Bands use the actual duration, which is unknown when predicting: diagnostic only."""
    return _score_groups(oof, _assign_bands(oof["actual_days"], DURATION_BANDS), model, baseline)


def errors_by_lead_time(oof: pd.DataFrame, inference: pd.DataFrame, model: str, baseline: str) -> pd.DataFrame:
    """Errors by days until the estimated ship date, with each band's share of inference."""
    table = _score_groups(oof, _assign_bands(oof["start_to_est_ship_days"], LEAD_TIME_BANDS), model, baseline)
    bands = _assign_bands(inference["start_to_est_ship_days"], LEAD_TIME_BANDS)
    table.insert(2, "share_in_inference", bands.value_counts(normalize=True))
    return table


def reweight_to_inference(by_lead_time: pd.DataFrame) -> pd.DataFrame:
    """Expected error if validation had the same lead-time mix as inference."""
    weights = {"validation mix": by_lead_time["orders"] / by_lead_time["orders"].sum(),
               "inference mix": by_lead_time["share_in_inference"]}
    return pd.DataFrame({name: {
        "MAE": (w * by_lead_time["MAE"]).sum(), "RMSE": np.sqrt((w * by_lead_time["RMSE"] ** 2).sum()),
        "baseline_MAE": (w * by_lead_time["baseline_MAE"]).sum(),
        "baseline_RMSE": np.sqrt((w * by_lead_time["baseline_RMSE"] ** 2).sum()),
    } for name, w in weights.items()}).T
