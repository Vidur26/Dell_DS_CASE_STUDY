"""Presentation charts, saved to outputs/figures/ at 300 dpi.

The notebook calls these functions with results it has already computed. Every number shown is
calculated from the data passed in, except explanatory wording. Run `python src/plots.py` to
rebuild all five without the notebook.

Colors: blue = main series, amber = the point to notice, gray = context.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

from config import FIGURES_DIR, TARGET_COL
from data_loader import RawData
from evaluate import MINUTES_PER_DAY, errors_by_duration, errors_by_weekday, to_whole_days
from preprocessing import TRAIN_WINDOW_START, clean_capacity

BLUE, AMBER, GRAY = "#0076CE", "#D97706", "#A3AEBD"
INK, MUTED, GRID = "#0B2545", "#475569", "#E2E8F0"
FILE_PREFIX = "VidurSrungarakavi_DS_Case"
DPI = 300
WEEK_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
STYLE = {
    "font.family": "sans-serif", "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"],
    "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED, "axes.edgecolor": GRID,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 12,
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.major.size": 0, "ytick.major.size": 0,
    "grid.color": GRID, "grid.linewidth": 0.8, "figure.facecolor": "white",
}


def _new_figure(title: str, subtitle: str, note: str, width_ratios: list[float], left: float = 0.1):
    """One row of panels under a left-aligned title and subtitle, with a note at the bottom."""
    fig, axes = plt.subplots(1, len(width_ratios), figsize=(13.33, 5.6), width_ratios=width_ratios)
    fig.subplots_adjust(left=left, right=0.97, top=0.74, bottom=0.2, wspace=0.46)
    fig.text(0.02, 0.945, title, fontsize=17, fontweight="bold")
    fig.text(0.02, 0.885, subtitle, fontsize=11, color=MUTED)
    fig.text(0.02, 0.025, note, fontsize=8.5, color=MUTED, linespacing=1.4)
    return fig, axes


def _save(fig: Figure, name: str) -> Figure:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / f"{FILE_PREFIX}_{name}_2026.png", dpi=DPI)
    plt.close(fig)  # the notebook shows the returned figure once
    return fig


def _barh(ax, labels, values, colors, fmt="{:.2f}", height=0.55) -> None:
    """Horizontal bars, first label at the top, with the value at each bar end."""
    values = list(values)
    bars = ax.barh(list(labels), values, color=colors, height=height)
    ax.bar_label(bars, labels=[fmt.format(v) for v in values], padding=4, color=INK, fontsize=10)
    ax.invert_yaxis()
    ax.xaxis.set_visible(False)
    ax.spines["bottom"].set_visible(False)
    ax.margins(x=0.16)


def _bar(ax, labels, values, colors, fmt="{:.2f}") -> None:
    bars = ax.bar(list(labels), list(values), color=colors, width=0.6)
    ax.bar_label(bars, labels=[fmt.format(v) for v in values], padding=3, color=INK, fontsize=10)
    ax.yaxis.set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.margins(y=0.12)


def _legend(ax, entries: dict[str, str], **kwargs) -> None:
    ax.legend([plt.Rectangle((0, 0), 1, 1, color=c) for c in entries.values()], list(entries),
              handlelength=1, handleheight=1, fontsize=9, labelcolor=MUTED,
              frameon=True, facecolor="white", edgecolor="none", framealpha=1, **kwargs)


@plt.rc_context(STYLE)
def plot_data_cleaning(data: RawData, clean_train: pd.DataFrame) -> Figure:
    """Rows removed from train, anomalies treated, and capacity reduced to one row per date."""
    raw = data.train
    backwards = int((raw["kit_end"] < raw["kit_start"]).sum())
    early = int((raw["kit_start"] < TRAIN_WINDOW_START).sum())
    long_orders = int(clean_train["is_long_duration"].sum())
    removed = len(raw) - len(clean_train)
    fig, axes = _new_figure(
        f"Cleaning removed only {removed / len(raw):.1%} of training orders",
        "Wrong or biased records were dropped; genuine long delays were kept",
        "Early orders appear in the data only if they ran long enough to end on or after "
        f"{TRAIN_WINDOW_START:%d %B %Y}, so they are a biased sample.\n"
        "Capacity rows repeat identically within each date, so removing repeats loses no information. "
        "Each panel has its own scale.",
        [1, 1.15, 1])
    count = "{:,.0f}"
    axes[0].set_title("Training rows")
    _barh(axes[0], ["Raw", "Clean"], [len(raw), len(clean_train)], [GRAY, BLUE], count, 0.4)
    axes[1].set_title("What was removed or kept (rows)")
    _barh(axes[1], ["Started before\n10 March 2025", "Ended before\nit started", "Took over\n14 days"],
          [early, backwards, long_orders], [AMBER, AMBER, BLUE], count, 0.45)
    _legend(axes[1], {"Removed": AMBER, "Kept and flagged": BLUE}, loc="lower right")
    axes[2].set_title("Capacity table rows")
    _barh(axes[2], ["Raw:\none per order", "Used:\none per date"],
          [len(data.capacity), len(clean_capacity(data.capacity))], [GRAY, BLUE], count, 0.4)
    return _save(fig, "Fig1_DataCleaning")


@plt.rc_context(STYLE)
def plot_start_day(train: pd.DataFrame, oof: pd.DataFrame, model: str) -> Figure:
    """Average duration and model error by the weekday kitting starts."""
    days = train[TARGET_COL] / MINUTES_PER_DAY
    duration = days.groupby(train["kit_start"].dt.day_name()).mean()[WEEK_ORDER]
    errors = errors_by_weekday(oof, model, model).loc[WEEK_ORDER]
    labels = [d[:3] for d in WEEK_ORDER]
    fig, axes = _new_figure(
        "The day kitting starts shapes both duration and error",
        f"Saturday starts average {duration['Saturday']:.1f} days against {duration['Wednesday']:.1f} on "
        f"Wednesday; Friday starts are the hardest to predict",
        f"Left: {len(train):,} clean training orders. Right: {len(oof):,} orders from three time-ordered "
        f"validation folds, whole-day predictions.\nSunday error rests on only "
        f"{int(errors.loc['Sunday', 'orders']):,} orders. MAE = mean absolute error.",
        [1, 1])
    axes[0].set_title("Average kit duration by start day (days)")
    _bar(axes[0], labels, duration, [AMBER if d == "Saturday" else BLUE for d in WEEK_ORDER])
    axes[1].set_title("XGBoost error by start day (MAE, days)")
    _bar(axes[1], labels, errors["MAE"], [AMBER if d == "Friday" else BLUE for d in WEEK_ORDER])
    return _save(fig, "Fig2_StartDay")


@plt.rc_context(STYLE)
def plot_feature_correlations(train: pd.DataFrame) -> Figure:
    """Rank correlations with duration, and the is_cfi recording change."""
    values = {
        "Weekend start": (train["is_weekend"], BLUE),
        "Kit + build + burn minutes": (train["expected_total_minutes"], BLUE),
        "Order amount per unit": (train["order_amt_per_unit"], BLUE),
        "Expected kit minutes": (train["expected_kit_minutes"], BLUE),
        "Kit minutes x quantity": (train["expected_kit_minutes"] * train["quantity_produced"], AMBER),
        "Regular shift hours": (train["regular_hours"], GRAY),
        "Overtime hours": (train["ot_hours"], GRAY),
        "is_cfi flag": (train["is_cfi"], GRAY),
    }
    corr = [s.corr(train[TARGET_COL], method="spearman") for s, _ in values.values()]
    fig, axes = _new_figure(
        "Start day matters most; multiplying minutes by quantity weakens their signal",
        "Some columns correlate with duration but are off by default because they could mislead on future orders",
        "Shift hours mostly repeat the weekday pattern and may be recorded after the fact, so their correlation "
        "is not safe evidence.\nis_cfi is always 1 in the inference data. Correlation does not show cause.",
        [1.25, 1], left=0.17)
    ax = axes[0]
    ax.set_title("Correlation with kit duration (Spearman)")
    _barh(ax, values, corr, [c for _, c in values.values()])
    ax.axvline(0, color=MUTED, linewidth=0.8)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(-0.5, 0.5)
    _legend(ax, {"Used in the model": BLUE, "Tested and rejected": AMBER, "Off by default": GRAY},
            loc="upper center", bbox_to_anchor=(0.35, -0.01), ncols=3, columnspacing=1.2)

    ax = axes[1]
    share = train.groupby(train["kit_start"].dt.to_period("M"))["is_cfi"].mean()
    ax.set_title("Share of orders with is_cfi = 1, by start month")
    ax.plot(range(len(share)), share, color=BLUE, linewidth=2, marker="o", markersize=7,
            markeredgecolor="white", markeredgewidth=1.5, clip_on=False, zorder=3)
    ax.set_xticks(range(len(share)), [f"{p:%b}" + (f"\n{p:%Y}" if i == 0 or p.month == 1 else "")
                                      for i, p in enumerate(share.index)])
    ax.set_ylim(0, 1.05)
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.grid(axis="y")
    ax.spines["left"].set_visible(False)
    october = share.index.get_loc(pd.Period("2025-10", "M"))
    ax.annotate("Recording appears to change\nin October 2025", (october, share.iloc[october]),
                xytext=(october - 5.4, 0.665), color=INK, fontsize=9.5,
                arrowprops={"arrowstyle": "-", "color": MUTED, "linewidth": 0.8})
    return _save(fig, "Fig3_FeatureSignal")


def make_split_scores(time_r2: float, random_r2: float) -> pd.Series:
    """R2 of the same diagnostic model under the two validation methods."""
    return pd.Series({"Time-ordered folds\n(realistic)": time_r2, "Random folds\n(misleading)": random_r2})


@plt.rc_context(STYLE)
def plot_model_comparison(scores: pd.DataFrame, selected: str, split_r2: pd.Series) -> Figure:
    """Whole-day MAE and RMSE for baselines and models, and time-ordered against random folds."""
    by_model = scores.droplevel("type")
    lgb_best = by_model.filter(like="LightGBM", axis=0)["MAE"].idxmin()
    rows = {"Overall mean": "Overall mean", "Weekday median": "Weekday median",
            "Ridge": "Ridge", "LightGBM": lgb_best, "XGBoost\n(selected)": selected}
    table = by_model.loc[list(rows.values())].set_axis(list(rows))
    colors = [GRAY] * 4 + [BLUE]
    fig, axes = _new_figure(
        "XGBoost has the lowest error, but a simple weekday rule comes close",
        f"Selected model: MAE {table['MAE'].iloc[-1]:.2f} days, RMSE {table['RMSE'].iloc[-1]:.2f} days, "
        f"R² {table['R2'].iloc[-1]:.2f}, {table['within_1_day'].iloc[-1]:.0%} within 1 day. "
        "Statistically tied with Ridge",
        f"Left and center: average of three time-ordered folds, whole-day predictions; lower is better. "
        f"LightGBM shown is its lowest-MAE version ({lgb_best.split(', ')[0].split()[-1]} loss).\n"
        "Right: an earlier untuned test model scored both ways with unrounded predictions, so its R² is not "
        "comparable with the selected model's.",
        [1, 1, 0.85], left=0.11)
    axes[0].set_title("Average error (MAE, days)")
    _barh(axes[0], table.index, table["MAE"], colors)
    _legend(axes[0], {"Selected model": BLUE, "Baselines and other models": GRAY},
            loc="upper left", bbox_to_anchor=(-0.05, 0.0), ncols=2, columnspacing=1.2)
    axes[1].set_title("Error weighted to large misses (RMSE, days)")
    _barh(axes[1], table.index, table["RMSE"], colors)
    axes[2].set_title("Same test model, two validations (R²)")
    _bar(axes[2], split_r2.index, split_r2, [BLUE, AMBER])
    return _save(fig, "Fig4_ModelComparison")


@plt.rc_context(STYLE)
def plot_errors_and_predictions(
    oof: pd.DataFrame, model: str, train: pd.DataFrame, inference: pd.DataFrame, predicted_days: np.ndarray
) -> Figure:
    """Bias by actual duration, inference predictions, and the ship-date lead-time shift."""
    bias = errors_by_duration(oof, model, model)["bias"]
    overall = (to_whole_days(oof[model]) - oof["actual_days"]).mean()
    fig, axes = _new_figure(
        "Long delays are not foreseen, and the inference orders look different",
        f"Predictions run {-overall:.2f} days early on average, and {-bias['4-7 days']:.1f} days early for orders "
        "that take 4-7 days",
        f"Left: {len(oof):,} validation orders, grouped by actual duration, which is unknown when predicting. "
        f"Center: actual durations are from validation; inference actuals are not available.\n"
        "Right: lead time is the days from kit start to estimated ship date; orders outside 0-180 days are "
        "not drawn but count in the medians and shares.",
        [1, 1, 1.1])
    ax = axes[0]
    ax.set_title("Average miss by actual duration (days)")
    _barh(ax, bias.index, bias, [AMBER if b < -1 else BLUE for b in bias], "{:+.1f}")
    ax.axvline(0, color=MUTED, linewidth=0.8)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", pad=12)
    ax.set_xlim(bias.min() * 1.25, 4)
    ax.text(0, -0.07, "Negative = predicted too early", transform=ax.transAxes, color=MUTED, fontsize=9)

    ax = axes[1]
    names = ["0", "1", "2", "3+"]
    def share(days) -> np.ndarray:
        return pd.Series(np.minimum(days, 3)).value_counts(normalize=True).reindex(range(4), fill_value=0).to_numpy()
    ax.set_title("Share of orders by kit duration (days)")
    series = [(oof["actual_days"].to_numpy(), GRAY, -0.2), (to_whole_days(predicted_days), BLUE, 0.2)]
    for days, color, offset in series:
        bars = ax.bar(np.arange(4) + offset, share(days), width=0.36, color=color)
        ax.bar_label(bars, labels=[f"{v:.0%}" for v in share(days)], padding=3, fontsize=9, color=INK)
    ax.set_xticks(range(4), names)
    ax.yaxis.set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.set_ylim(0, 1.0)
    ax.set_xlabel("Days from kit start to kit end")
    _legend(ax, {"Actual, validation": GRAY, f"Predicted, inference ({len(predicted_days):,})": BLUE},
            loc="upper right")

    ax = axes[2]
    ax.set_title("Ship-date lead time (share of orders)")
    bins = np.arange(0, 181, 10)
    for df, name, color in ((train, "Train", GRAY), (inference, "Inference", BLUE)):
        lead = df["start_to_est_ship_days"].dropna()
        ax.hist(lead, bins=bins, weights=np.full(len(lead), 1 / len(lead)), histtype="step", linewidth=2,
                color=color)
    medians = {n: d["start_to_est_ship_days"].median() for n, d in (("Train", train), ("Inference", inference))}
    _legend(ax, {f"{n}: median {m:.0f} days": c for (n, m), c in zip(medians.items(), (GRAY, BLUE))},
            loc="upper right")
    ax.set_xlim(0, 180)
    ax.set_xticks(range(0, 181, 30))
    ax.set_xlabel("Days from kit start to estimated ship date")
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.grid(axis="y")
    ax.spines["left"].set_visible(False)
    return _save(fig, "Fig5_ErrorsAndPredictions")


def main() -> None:
    from data_loader import load_datasets
    from evaluate import score_models
    from feature_checks import score_fold, score_random_split
    from feature_engineering import engineer_features, get_feature_columns
    from predict import SELECTED_MODEL
    from preprocessing import build_datasets
    from train import cross_validate, fit_model, get_spec, model_types
    from validation import make_time_folds

    data = load_datasets()
    clean_train, clean_inference = build_datasets(data)
    train = engineer_features(clean_train, data.calendar)
    inference = engineer_features(clean_inference, data.calendar)
    folds = make_time_folds(train)
    oof, _ = cross_validate(folds)
    scores = score_models(oof, model_types(), whole_days=True)
    time_r2 = np.mean([score_fold(f, get_feature_columns())["R2"] for f in folds])
    split_r2 = make_split_scores(time_r2, score_random_split(train)["R2"])
    predicted = fit_model(get_spec(SELECTED_MODEL), train).predict(inference)

    plot_data_cleaning(data, clean_train)
    plot_start_day(train, oof, SELECTED_MODEL)
    plot_feature_correlations(train)
    plot_model_comparison(scores, SELECTED_MODEL, split_r2)
    plot_errors_and_predictions(oof, SELECTED_MODEL, train, inference, predicted)
    print(f"Saved 5 figures to {FIGURES_DIR}")


if __name__ == "__main__":
    main()
