"""
Abdelrahman's Final EDA, Modeling & Evaluation Module for the Air Pollution Level Prediction project.

Inputs:
    data/final/final_dataset.csv  (7,674 rows x 69 columns, chronologically sorted)

Outputs:
    models/best_co_model.joblib
    reports/model_comparison.csv
    reports/modeling_evaluation_report.json
    reports/test_predictions.csv
    reports/figures/final_eda_correlation_heatmap.png
    reports/figures/final_eda_weather_vs_co.png
    reports/figures/final_eda_seasonal_rush_heatmap.png
    reports/figures/model_comparison_metrics.png
    reports/figures/best_model_actual_vs_predicted.png
    reports/figures/best_model_residual_diagnostics.png
    reports/figures/best_model_permutation_importance.png
    reports/figures/best_model_error_by_regime.png

Run from the project root:
    python -m src.modeling
"""

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

# Paths & Constants
PROJECT_ROOT = Path(__file__).resolve().parents[1]
FINAL_DATASET_PATH = PROJECT_ROOT / "data" / "final" / "final_dataset.csv"
MODELS_DIR = PROJECT_ROOT / "models"
BEST_MODEL_PATH = MODELS_DIR / "best_co_model.joblib"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

MODEL_COMPARISON_PATH = REPORTS_DIR / "model_comparison.csv"
EVAL_REPORT_PATH = REPORTS_DIR / "modeling_evaluation_report.json"
TEST_PREDICTIONS_PATH = REPORTS_DIR / "test_predictions.csv"

TARGET = "CO(GT)"
DROP_NON_FEATURES = ["datetime", "date", TARGET]
CAT_COLS = ["daily_dominant_weather"]


# =====================================================================
# 1. Data Loading & Final EDA Plots
# =====================================================================

def load_final_dataset(path: Path = FINAL_DATASET_PATH) -> pd.DataFrame:
    """Load final_dataset.csv and enforce chronological monotonicity & non-null target."""
    if not path.exists():
        raise FileNotFoundError(f"Final integrated dataset not found: {path}")

    df = pd.read_csv(path)
    dt = pd.to_datetime(df["datetime"])
    if not dt.is_monotonic_increasing:
        df = df.sort_values("datetime").reset_index(drop=True)
    if df[TARGET].isna().any():
        raise ValueError(f"Target {TARGET} contains missing values.")

    logger.info("Loaded final dataset: shape=%s, range=%s -> %s",
                df.shape, df["datetime"].min(), df["datetime"].max())
    return df


def make_final_eda_plots(df: pd.DataFrame, output_dir: Path = FIGURES_DIR) -> None:
    """Generate 3 comprehensive Final EDA figures on final_dataset.csv."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    output_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    # 1. Correlation Heatmap (CO(GT) + top correlated numeric features across sources)
    num_df = df.select_dtypes(include=[np.number])
    target_corrs = num_df.corr()[TARGET].drop(TARGET).dropna()
    top_feats = target_corrs.abs().sort_values(ascending=False).head(14).index.tolist()
    heat_cols = [TARGET] + top_feats
    corr_mat = df[heat_cols].corr()

    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(corr_mat, annot=True, fmt=".2f", cmap="coolwarm", center=0,
                linewidths=0.5, square=True, ax=ax, annot_kws={"size": 8})
    ax.set_title("Final Dataset Correlation Matrix — Target CO(GT) & Top 14 Features",
                 fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_dir / "final_eda_correlation_heatmap.png", dpi=150)
    plt.close(fig)

    # 2. Weather Drivers vs CO(GT) (2x2 Panel)
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    sns.regplot(data=df, x="surface_pressure", y=TARGET, scatter_kws={"alpha": 0.15, "s": 10},
                line_kws={"color": "#c44e52", "lw": 2}, ax=axes[0, 0], color="#4c72b0")
    axes[0, 0].set_title("CO(GT) vs. Surface Pressure (Inversion Trapping)", fontweight="bold")
    axes[0, 0].set_xlabel("Surface Pressure (hPa)")

    sns.regplot(data=df, x="wind_speed_10m", y=TARGET, scatter_kws={"alpha": 0.15, "s": 10},
                line_kws={"color": "#c44e52", "lw": 2}, ax=axes[0, 1], color="#55a868")
    axes[0, 1].set_title("CO(GT) vs. Wind Speed 10m (Ventilation Dispersion)", fontweight="bold")
    axes[0, 1].set_xlabel("Wind Speed at 10m (km/h)")

    sns.regplot(data=df, x="T_fused", y=TARGET, scatter_kws={"alpha": 0.15, "s": 10},
                line_kws={"color": "#c44e52", "lw": 2}, ax=axes[1, 0], color="#dd8452")
    axes[1, 0].set_title("CO(GT) vs. Fused Ambient Temperature (T_fused)", fontweight="bold")
    axes[1, 0].set_xlabel("Fused Temperature (°C)")

    rain_plot_df = df.assign(rain_label=df["is_raining"].map({0: "Dry Hour", 1: "Raining Hour"}))
    sns.boxplot(data=rain_plot_df, x="rain_label", y=TARGET, hue="rain_label",
                palette={"Dry Hour": "#dd8452", "Raining Hour": "#4c72b0"},
                ax=axes[1, 1], legend=False)
    axes[1, 1].set_title("CO(GT) Distribution: Dry vs. Raining Hours", fontweight="bold")
    axes[1, 1].set_xlabel("Precipitation Status")

    fig.tight_layout()
    fig.savefig(output_dir / "final_eda_weather_vs_co.png", dpi=150)
    plt.close(fig)

    # 3. Seasonal & Weekly Rush-Hour Heatmaps
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))

    season_names = {1: "Winter", 2: "Spring", 3: "Summer", 4: "Autumn"}
    df_tmp = df.assign(season_name=df["season"].map(season_names))
    piv_season = df_tmp.pivot_table(index="season_name", columns="hour", values=TARGET, aggfunc="mean")
    piv_season = piv_season.reindex(["Winter", "Spring", "Summer", "Autumn"])
    sns.heatmap(piv_season, cmap="YlOrRd", ax=axes[0], cbar_kws={"label": "Mean CO(GT)"})
    axes[0].set_title("Mean CO(GT) by Season & Hour of Day", fontweight="bold")
    axes[0].set_xlabel("Hour of Day")
    axes[0].set_ylabel("Season")

    dow_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    df_tmp["dow_name"] = df_tmp["day_of_week"].map(lambda d: dow_names[d])
    piv_dow = df_tmp.pivot_table(index="dow_name", columns="hour", values=TARGET, aggfunc="mean")
    piv_dow = piv_dow.reindex(dow_names)
    sns.heatmap(piv_dow, cmap="YlOrRd", ax=axes[1], cbar_kws={"label": "Mean CO(GT)"})
    axes[1].set_title("Mean CO(GT) by Day of Week & Hour of Day", fontweight="bold")
    axes[1].set_xlabel("Hour of Day")
    axes[1].set_ylabel("Day of Week")

    fig.tight_layout()
    fig.savefig(output_dir / "final_eda_seasonal_rush_heatmap.png", dpi=150)
    plt.close(fig)

    logger.info("Final EDA plots saved to %s", output_dir)


# =====================================================================
# 2. Chronological Splitting & Preprocessing Pipelines
# =====================================================================

def chronological_train_test_split(
    df: pd.DataFrame, train_ratio: float = 0.8
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.DataFrame, pd.DataFrame, List[str], List[str]]:
    """Split dataset chronologically (no shuffling) to prevent temporal leakage."""
    split_idx = int(len(df) * train_ratio)
    train_df = df.iloc[:split_idx].copy()
    test_df = df.iloc[split_idx:].copy()

    feature_cols = [c for c in df.columns if c not in DROP_NON_FEATURES]
    cat_cols = [c for c in CAT_COLS if c in feature_cols]
    num_cols = [c for c in feature_cols if c not in cat_cols]

    X_train, y_train = train_df[feature_cols], train_df[TARGET]
    X_test, y_test = test_df[feature_cols], test_df[TARGET]

    logger.info(
        "Chronological split — Train: %d (%s -> %s) | Test: %d (%s -> %s) | Features: %d (%d num, %d cat)",
        len(train_df), train_df["datetime"].min(), train_df["datetime"].max(),
        len(test_df), test_df["datetime"].min(), test_df["datetime"].max(),
        len(feature_cols), len(num_cols), len(cat_cols),
    )
    return X_train, X_test, y_train, y_test, train_df, test_df, num_cols, cat_cols


def build_preprocessor(
    num_cols: List[str], cat_cols: List[str], scale_numeric: bool = False
) -> ColumnTransformer:
    """Create leak-free preprocessing ColumnTransformer fit exclusively inside Pipeline."""
    num_steps: List[Tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))
    num_pipe = Pipeline(num_steps)

    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, num_cols),
            ("cat", cat_pipe, cat_cols),
        ],
        remainder="drop",
    )


def compute_regression_metrics(y_true: pd.Series, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute MAE, MSE, RMSE, and R2 as specified by project requirements."""
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)
    return {
        "mae": round(float(mae), 4),
        "mse": round(float(mse), 4),
        "rmse": round(float(rmse), 4),
        "r2": round(float(r2), 4),
    }


# =====================================================================
# 3. Model Benchmarking & Hyperparameter Tuning
# =====================================================================

def _model_candidates() -> List[Dict[str, Any]]:
    """Return diverse linear and tree/boosting regression candidate definitions."""
    return [
        {
            "name": "LinearRegression",
            "family": "LinearRegression",
            "scale": True,
            "estimator": LinearRegression(),
        },
        {
            "name": "Ridge",
            "family": "Ridge",
            "scale": True,
            "estimator": Ridge(alpha=10.0),
        },
        {
            "name": "Lasso",
            "family": "Lasso",
            "scale": True,
            "estimator": Lasso(alpha=0.01, max_iter=5000, random_state=42),
        },
        {
            "name": "RandomForest",
            "family": "RandomForest",
            "scale": False,
            "estimator": RandomForestRegressor(n_estimators=150, random_state=42, n_jobs=-1),
        },
        {
            "name": "ExtraTrees",
            "family": "ExtraTrees",
            "scale": False,
            "estimator": ExtraTreesRegressor(n_estimators=150, random_state=42, n_jobs=-1),
        },
        {
            "name": "GradientBoosting",
            "family": "GradientBoosting",
            "scale": False,
            "estimator": GradientBoostingRegressor(
                n_estimators=150, learning_rate=0.08, max_depth=4, random_state=42
            ),
        },
        {
            "name": "HistGradientBoosting",
            "family": "HistGradientBoosting",
            "scale": False,
            "estimator": HistGradientBoostingRegressor(
                max_iter=200, learning_rate=0.06, max_depth=6, random_state=42
            ),
        },
    ]


def benchmark_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    num_cols: List[str],
    cat_cols: List[str],
) -> Tuple[pd.DataFrame, Dict[str, Pipeline]]:
    """Evaluate all 7 candidate algorithms with 5-fold TimeSeriesSplit CV + hold-out test."""
    tscv = TimeSeriesSplit(n_splits=5)
    rows = []
    fitted_pipes: Dict[str, Pipeline] = {}

    for spec in _model_candidates():
        name = spec["name"]
        pipe = Pipeline([
            ("preprocessor", build_preprocessor(num_cols, cat_cols, scale_numeric=spec["scale"])),
            ("model", spec["estimator"]),
        ])

        cv_res = cross_validate(
            pipe, X_train, y_train, cv=tscv,
            scoring={"rmse": "neg_root_mean_squared_error", "r2": "r2"},
            n_jobs=-1,
        )
        cv_rmse = -cv_res["test_rmse"]
        cv_r2 = cv_res["test_r2"]

        pipe.fit(X_train, y_train)
        test_preds = pipe.predict(X_test)
        test_metrics = compute_regression_metrics(y_test, test_preds)
        fitted_pipes[name] = pipe

        row = {
            "model_name": name,
            "family": spec["family"],
            "is_tuned": False,
            "cv_rmse_mean": round(float(cv_rmse.mean()), 4),
            "cv_rmse_std": round(float(cv_rmse.std()), 4),
            "cv_r2_mean": round(float(cv_r2.mean()), 4),
            **test_metrics,
        }
        rows.append(row)
        logger.info(
            "[Benchmark] %-20s | CV RMSE=%.4f (±%.4f) | Test R2=%.4f | Test RMSE=%.4f | Test MAE=%.4f",
            name, row["cv_rmse_mean"], row["cv_rmse_std"], row["r2"], row["rmse"], row["mae"],
        )

    comparison_df = pd.DataFrame(rows).sort_values("cv_rmse_mean").reset_index(drop=True)
    return comparison_df, fitted_pipes


def _tuning_spaces() -> Dict[str, Tuple[Any, Dict[str, Any]]]:
    """Compact hyperparameter search spaces for top ensemble families."""
    return {
        "HistGradientBoosting": (
            HistGradientBoostingRegressor(random_state=42),
            {
                "model__max_iter": [150, 250, 350],
                "model__learning_rate": [0.03, 0.05, 0.08],
                "model__max_depth": [4, 6, 8, None],
                "model__min_samples_leaf": [15, 25, 40],
                "model__l2_regularization": [0.0, 0.5, 2.0],
            },
        ),
        "ExtraTrees": (
            ExtraTreesRegressor(random_state=42, n_jobs=-1),
            {
                "model__n_estimators": [150, 250],
                "model__max_depth": [14, 20, None],
                "model__min_samples_split": [2, 5, 10],
                "model__min_samples_leaf": [1, 2, 4],
                "model__max_features": [0.6, 0.8, 1.0],
            },
        ),
        "GradientBoosting": (
            GradientBoostingRegressor(random_state=42),
            {
                "model__n_estimators": [150, 250],
                "model__learning_rate": [0.04, 0.06, 0.09],
                "model__max_depth": [3, 4, 5],
                "model__subsample": [0.8, 0.9, 1.0],
                "model__min_samples_leaf": [5, 15, 25],
            },
        ),
        "RandomForest": (
            RandomForestRegressor(random_state=42, n_jobs=-1),
            {
                "model__n_estimators": [150, 250],
                "model__max_depth": [14, 20, None],
                "model__min_samples_leaf": [1, 2, 4],
                "model__max_features": [0.6, 0.8, 1.0],
            },
        ),
    }


def tune_top_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    num_cols: List[str],
    cat_cols: List[str],
    comparison_df: pd.DataFrame,
    fitted_pipes: Dict[str, Pipeline],
) -> Tuple[pd.DataFrame, str, Pipeline, Dict[str, Any]]:
    """
    Tune the top 2 non-linear ensemble families via RandomizedSearchCV with
    5-fold TimeSeriesSplit strictly on X_train, then select overall best model.
    """
    tscv = TimeSeriesSplit(n_splits=5)
    spaces = _tuning_spaces()

    top_families = [
        fam for fam in comparison_df["family"].tolist() if fam in spaces
    ][:2]

    tuned_rows = []
    candidate_pipes = dict(fitted_pipes)
    best_params_by_model: Dict[str, Any] = {}

    for fam in top_families:
        base_est, param_dist = spaces[fam]
        pipe = Pipeline([
            ("preprocessor", build_preprocessor(num_cols, cat_cols, scale_numeric=False)),
            ("model", base_est),
        ])
        search = RandomizedSearchCV(
            estimator=pipe,
            param_distributions=param_dist,
            n_iter=12,
            cv=tscv,
            scoring="neg_root_mean_squared_error",
            random_state=42,
            n_jobs=-1,
            refit=True,
        )
        search.fit(X_train, y_train)

        best_idx = search.best_index_
        cv_rmse_mean = round(float(-search.cv_results_["mean_test_score"][best_idx]), 4)
        cv_rmse_std = round(float(search.cv_results_["std_test_score"][best_idx]), 4)

        best_pipe = search.best_estimator_
        cv_r2_res = cross_validate(best_pipe, X_train, y_train, cv=tscv, scoring="r2", n_jobs=-1)
        cv_r2_mean = round(float(cv_r2_res["test_score"].mean()), 4)

        test_preds = best_pipe.predict(X_test)
        test_metrics = compute_regression_metrics(y_test, test_preds)

        tuned_name = f"{fam} (Tuned)"
        candidate_pipes[tuned_name] = best_pipe
        best_params_by_model[tuned_name] = search.best_params_

        row = {
            "model_name": tuned_name,
            "family": fam,
            "is_tuned": True,
            "cv_rmse_mean": cv_rmse_mean,
            "cv_rmse_std": cv_rmse_std,
            "cv_r2_mean": cv_r2_mean,
            **test_metrics,
        }
        tuned_rows.append(row)
        logger.info(
            "[Tuned]     %-20s | CV RMSE=%.4f (±%.4f) | Test R2=%.4f | Test RMSE=%.4f | Test MAE=%.4f",
            tuned_name, row["cv_rmse_mean"], row["cv_rmse_std"], row["r2"], row["rmse"], row["mae"],
        )

    full_comparison = (
        pd.concat([comparison_df, pd.DataFrame(tuned_rows)], ignore_index=True)
        .sort_values(["cv_rmse_mean", "cv_rmse_std"])
        .reset_index(drop=True)
    )

    winner_row = full_comparison.iloc[0]
    best_model_name = str(winner_row["model_name"])
    best_model = candidate_pipes[best_model_name]

    tuning_summary = {
        "tuned_families": top_families,
        "best_model_name": best_model_name,
        "best_params": best_params_by_model.get(best_model_name, "default_baseline"),
        "selection_criterion": "lowest 5-fold TimeSeriesSplit CV RMSE on training split",
    }
    logger.info("Selected best model: %s (CV RMSE=%.4f, Test R2=%.4f, Test RMSE=%.4f)",
                best_model_name, winner_row["cv_rmse_mean"], winner_row["r2"], winner_row["rmse"])
    return full_comparison, best_model_name, best_model, tuning_summary


# =====================================================================
# 4. Hold-Out Error Diagnostics & Permutation Importance
# =====================================================================

def evaluate_best_model(
    best_model: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    test_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute test predictions, operating-regime error breakdown, and permutation importance."""
    y_pred = best_model.predict(X_test)
    residuals = y_test.values - y_pred

    preds_df = pd.DataFrame({
        "datetime": test_df["datetime"].values,
        "date": test_df["date"].values,
        "y_true": y_test.values,
        "y_pred": np.round(y_pred, 4),
        "residual": np.round(residuals, 4),
        "abs_error": np.round(np.abs(residuals), 4),
        "is_rush_hour": test_df["is_rush_hour"].values,
        "is_weekend": test_df["is_weekend"].values,
        "sensor_board_outage_flag": test_df["sensor_board_outage_flag"].values,
    })

    # Regime breakdown
    regime_masks = [
        ("Rush Hour (7–9h, 17–20h)", preds_df["is_rush_hour"] == 1),
        ("Non-Rush Hour", preds_df["is_rush_hour"] == 0),
        ("Weekday", preds_df["is_weekend"] == 0),
        ("Weekend", preds_df["is_weekend"] == 1),
        ("Sensor Normal (All Onboard OK)", preds_df["sensor_board_outage_flag"] == 0),
        ("Sensor Outage (Weather Fallback)", preds_df["sensor_board_outage_flag"] == 1),
        ("CO Low (< 1.5 mg/m³)", preds_df["y_true"] < 1.5),
        ("CO Moderate (1.5–3.5 mg/m³)", (preds_df["y_true"] >= 1.5) & (preds_df["y_true"] < 3.5)),
        ("CO High (>= 3.5 mg/m³)", preds_df["y_true"] >= 3.5),
    ]
    regime_rows = []
    for label, mask in regime_masks:
        sub = preds_df[mask]
        if len(sub) == 0:
            continue
        m = compute_regression_metrics(sub["y_true"], sub["y_pred"].values)
        regime_rows.append({"regime": label, "count": int(len(sub)), **m})
    regime_df = pd.DataFrame(regime_rows)

    # Permutation importance on raw test columns (increase in RMSE when shuffled)
    perm = permutation_importance(
        best_model, X_test, y_test,
        n_repeats=10, random_state=42,
        scoring="neg_root_mean_squared_error", n_jobs=-1,
    )
    perm_imp_df = (
        pd.DataFrame({
            "feature": X_test.columns,
            "rmse_increase_mean": np.round(perm.importances_mean, 5),
            "rmse_increase_std": np.round(perm.importances_std, 5),
        })
        .sort_values("rmse_increase_mean", ascending=False)
        .reset_index(drop=True)
    )

    logger.info("Evaluation diagnostics complete — Top feature: %s (+%.4f RMSE when shuffled)",
                perm_imp_df.iloc[0]["feature"], perm_imp_df.iloc[0]["rmse_increase_mean"])
    return preds_df, regime_df, perm_imp_df


# =====================================================================
# 5. Evaluation Visualizations
# =====================================================================

def make_evaluation_plots(
    comparison_df: pd.DataFrame,
    preds_df: pd.DataFrame,
    perm_imp_df: pd.DataFrame,
    regime_df: pd.DataFrame,
    best_model_name: str,
    output_dir: Path = FIGURES_DIR,
) -> None:
    """Save 5 evaluation figures summarizing model performance, residuals, regimes, and drivers."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    output_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    # 1. Model Comparison Metrics (Test R2 & Test RMSE)
    comp_sorted = comparison_df.sort_values("rmse", ascending=True).reset_index(drop=True)
    comp_sorted["is_winner"] = comp_sorted["model_name"] == best_model_name

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    sns.barplot(
        data=comp_sorted, x="r2", y="model_name", hue="is_winner",
        palette={True: "#2b5c8f", False: "#8da0cb"}, ax=axes[0], legend=False,
    )
    axes[0].set_title("Hold-Out Test R² Comparison (Higher is Better)", fontweight="bold")
    axes[0].set_xlabel("Test R²")
    axes[0].set_ylabel("")
    axes[0].set_xlim(min(0.75, comp_sorted["r2"].min() - 0.03), 1.0)
    for idx, val in enumerate(comp_sorted["r2"]):
        axes[0].text(val + 0.004, idx, f"{val:.4f}", va="center", fontsize=8.5)

    sns.barplot(
        data=comp_sorted, x="rmse", y="model_name", hue="is_winner",
        palette={True: "#c44e52", False: "#d99b9d"}, ax=axes[1], legend=False,
    )
    axes[1].set_title("Hold-Out Test RMSE Comparison (Lower is Better)", fontweight="bold")
    axes[1].set_xlabel("Test RMSE (mg/m³)")
    axes[1].set_ylabel("")
    axes[1].set_xlim(0, comp_sorted["rmse"].max() * 1.16)
    for idx, val in enumerate(comp_sorted["rmse"]):
        axes[1].text(val + 0.01, idx, f"{val:.4f}", va="center", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(output_dir / "model_comparison_metrics.png", dpi=150)
    plt.close(fig)

    # 2. Best Model Actual vs Predicted (Scatter + Test Time Series)
    m_all = compute_regression_metrics(preds_df["y_true"], preds_df["y_pred"].values)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))

    axes[0].scatter(preds_df["y_true"], preds_df["y_pred"], alpha=0.32, s=14, color="#2b5c8f")
    lims = [0, max(preds_df["y_true"].max(), preds_df["y_pred"].max()) * 1.04]
    axes[0].plot(lims, lims, "r--", lw=1.8, label="Ideal Fit (y = x)")
    axes[0].set_xlim(lims)
    axes[0].set_ylim(lims)
    axes[0].set_title(
        f"{best_model_name}: Actual vs. Predicted\nR² = {m_all['r2']:.4f} | RMSE = {m_all['rmse']:.4f} | MAE = {m_all['mae']:.4f}",
        fontweight="bold",
    )
    axes[0].set_xlabel("Actual CO(GT) (mg/m³)")
    axes[0].set_ylabel("Predicted CO(GT) (mg/m³)")
    axes[0].legend()

    test_dt = pd.to_datetime(preds_df["datetime"])
    # Show the last 300 hours cleanly so peaks and tracking are legible
    tail_n = min(300, len(preds_df))
    axes[1].plot(test_dt.iloc[-tail_n:], preds_df["y_true"].iloc[-tail_n:],
                 label="Actual CO(GT)", color="#222222", lw=1.3)
    axes[1].plot(test_dt.iloc[-tail_n:], preds_df["y_pred"].iloc[-tail_n:],
                 label=f"Predicted ({best_model_name})", color="#2b5c8f", lw=1.2, ls="--")
    axes[1].set_title(f"Chronological Test Tracking (Final {tail_n} Unseen Hours)", fontweight="bold")
    axes[1].set_xlabel("Datetime")
    axes[1].set_ylabel("CO(GT) (mg/m³)")
    axes[1].legend()
    axes[1].tick_params(axis="x", rotation=25)

    fig.tight_layout()
    fig.savefig(output_dir / "best_model_actual_vs_predicted.png", dpi=150)
    plt.close(fig)

    # 3. Residual Diagnostics
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    mean_bias = float(preds_df["residual"].mean())
    sns.histplot(preds_df["residual"], bins=45, kde=True, color="#4c72b0", ax=axes[0])
    axes[0].axvline(0, color="#c44e52", lw=1.8, ls="--", label="Zero Error")
    axes[0].axvline(mean_bias, color="#dd8452", lw=1.5, ls=":", label=f"Mean Bias = {mean_bias:.4f}")
    axes[0].set_title(f"{best_model_name}: Residual Distribution", fontweight="bold")
    axes[0].set_xlabel("Residual (Actual - Predicted, mg/m³)")
    axes[0].legend()

    axes[1].scatter(preds_df["y_pred"], preds_df["residual"], alpha=0.3, s=14, color="#55a868")
    axes[1].axhline(0, color="#c44e52", lw=1.6, ls="--")
    axes[1].set_title("Residuals vs. Predicted CO(GT)", fontweight="bold")
    axes[1].set_xlabel("Predicted CO(GT) (mg/m³)")
    axes[1].set_ylabel("Residual (mg/m³)")

    fig.tight_layout()
    fig.savefig(output_dir / "best_model_residual_diagnostics.png", dpi=150)
    plt.close(fig)

    # 4. Hold-Out Permutation Importance (Top 15)
    top15 = perm_imp_df.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(10, 6.5))
    ax.barh(top15["feature"], top15["rmse_increase_mean"],
            xerr=top15["rmse_increase_std"], color="#2b5c8f", alpha=0.88, capsize=3)
    ax.set_title(f"{best_model_name}: Top 15 Features by Hold-Out Permutation Importance",
                 fontsize=12.5, fontweight="bold")
    ax.set_xlabel("Mean Increase in Test RMSE When Feature Shuffled (mg/m³)")
    fig.tight_layout()
    fig.savefig(output_dir / "best_model_permutation_importance.png", dpi=150)
    plt.close(fig)

    # 5. Error Breakdown by Operating Regime
    reg_melt = regime_df.melt(
        id_vars=["regime", "count"], value_vars=["rmse", "mae"],
        var_name="Metric", value_name="Error (mg/m³)",
    )
    reg_melt["Metric"] = reg_melt["Metric"].str.upper()

    fig, ax = plt.subplots(figsize=(12, 6))
    sns.barplot(
        data=reg_melt, y="regime", x="Error (mg/m³)", hue="Metric",
        palette={"RMSE": "#c44e52", "MAE": "#4c72b0"}, ax=ax,
    )
    ax.set_title(f"{best_model_name}: Test Error Across Operating Regimes & Sensor States",
                 fontsize=12.5, fontweight="bold")
    ax.set_ylabel("")
    fig.tight_layout()
    fig.savefig(output_dir / "best_model_error_by_regime.png", dpi=150)
    plt.close(fig)

    logger.info("Evaluation figures saved to %s", output_dir)


# =====================================================================
# 6. End-to-End Pipeline Execution
# =====================================================================

def run_pipeline() -> Dict[str, Any]:
    """Execute Abdelrahman's Final EDA, Modeling & Evaluation workflow end-to-end."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 75)
    print("AIR POLLUTION PREDICTION PROJECT — FINAL EDA, MODELING & EVALUATION")
    print("Module Owner: Abdelrahman (عبد الرحمن)")
    print("=" * 75)

    # 1. Load final integrated dataset & generate Final EDA figures
    df = load_final_dataset()
    make_final_eda_plots(df, FIGURES_DIR)

    # 2. Chronological split (no shuffling)
    X_train, X_test, y_train, y_test, train_df, test_df, num_cols, cat_cols = chronological_train_test_split(df)

    # 3. Benchmark 7 diverse regression algorithms
    base_comp_df, fitted_pipes = benchmark_models(X_train, y_train, X_test, y_test, num_cols, cat_cols)

    # 4. Tune top 2 non-linear ensemble families & select overall winner
    full_comp_df, best_model_name, best_model, tuning_summary = tune_top_models(
        X_train, y_train, X_test, y_test, num_cols, cat_cols, base_comp_df, fitted_pipes
    )

    # 5. Save best model pipeline & comparison CSV
    joblib.dump(best_model, BEST_MODEL_PATH)
    full_comp_df.to_csv(MODEL_COMPARISON_PATH, index=False)

    # 6. Evaluate best model (predictions, regimes, permutation importance)
    preds_df, regime_df, perm_imp_df = evaluate_best_model(best_model, X_test, y_test, test_df)
    preds_df.to_csv(TEST_PREDICTIONS_PATH, index=False)

    # 7. Save evaluation JSON report
    best_metrics = compute_regression_metrics(preds_df["y_true"], preds_df["y_pred"].values)
    eval_report = {
        "dataset_shape": list(df.shape),
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "train_range": f"{train_df['datetime'].min()} -> {train_df['datetime'].max()}",
        "test_range": f"{test_df['datetime'].min()} -> {test_df['datetime'].max()}",
        "num_numeric_features": len(num_cols),
        "num_categorical_features": len(cat_cols),
        "best_model_name": best_model_name,
        "best_model_test_metrics": best_metrics,
        "tuning_summary": tuning_summary,
        "model_comparison": full_comp_df.to_dict(orient="records"),
        "regime_breakdown": regime_df.to_dict(orient="records"),
        "top_15_permutation_importance": perm_imp_df.head(15).to_dict(orient="records"),
    }
    with open(EVAL_REPORT_PATH, "w", encoding="utf-8") as fp:
        json.dump(eval_report, fp, indent=2)

    # 8. Generate 5 evaluation figures
    make_evaluation_plots(full_comp_df, preds_df, perm_imp_df, regime_df, best_model_name, FIGURES_DIR)

    print(f"\n[1] Chronological Split: Train={len(train_df)} | Test={len(test_df)}")
    print(f"[2] Best Model: {best_model_name}")
    print(f"    - Test MAE:  {best_metrics['mae']:.4f} mg/m³")
    print(f"    - Test MSE:  {best_metrics['mse']:.4f}")
    print(f"    - Test RMSE: {best_metrics['rmse']:.4f} mg/m³")
    print(f"    - Test R2:   {best_metrics['r2']:.4f}")
    print(f"[3] Saved best model:  {BEST_MODEL_PATH}")
    print(f"[4] Saved comparison:  {MODEL_COMPARISON_PATH}")
    print(f"[5] Saved predictions: {TEST_PREDICTIONS_PATH}")
    print(f"[6] Saved eval report: {EVAL_REPORT_PATH}")
    print("=" * 75)

    return eval_report


if __name__ == "__main__":
    run_pipeline()
