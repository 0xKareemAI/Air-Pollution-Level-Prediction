"""Production Streamlit Application for Rome Urban CO(GT) Prediction.

Loads the serialized ExtraTrees (Tuned) sklearn Pipeline (`models/best_co_model.joblib`),
the integrated dataset (`data/final/final_dataset.csv`), evaluation reports, and figures
to provide live inference (including Sensor Board Outage simulation), batch CSV prediction,
an interactive evaluation dashboard, and a CRISP-DM project overview.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

# ---------------------------------------------------------------------------
# Project Paths & Domain Constants
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "best_co_model.joblib"
FINAL_DATASET_PATH = PROJECT_ROOT / "data" / "final" / "final_dataset.csv"
MODEL_COMPARISON_PATH = PROJECT_ROOT / "reports" / "model_comparison.csv"
EVAL_REPORT_PATH = PROJECT_ROOT / "reports" / "modeling_evaluation_report.json"
TEST_PREDICTIONS_PATH = PROJECT_ROOT / "reports" / "test_predictions.csv"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"

TARGET = "CO(GT)"
DROP_NON_FEATURES = ["datetime", "date", TARGET]
TRAIN_ROW_COUNT = 6139  # Strict chronological 80/20 split boundary

ONBOARD_SENSOR_CHANNELS = [
    "PT08.S1(CO)",
    "C6H6(GT)",
    "PT08.S2(NMHC)",
    "PT08.S3(NOx)",
    "PT08.S4(NO2)",
    "PT08.S5(O3)",
    "T",
    "RH",
    "AH",
]
OUTAGE_NAN_COLUMNS = ONBOARD_SENSOR_CHANNELS + ["temp_gradient", "humidity_gradient"]
RUSH_HOURS = {7, 8, 9, 17, 18, 19, 20}
DAY_LABELS = [
    "0 — Monday",
    "1 — Tuesday",
    "2 — Wednesday",
    "3 — Thursday",
    "4 — Friday",
    "5 — Saturday",
    "6 — Sunday",
]
MONTH_LABELS = [
    "1 — January",
    "2 — February",
    "3 — March",
    "4 — April",
    "5 — May",
    "6 — June",
    "7 — July",
    "8 — August",
    "9 — September",
    "10 — October",
    "11 — November",
    "12 — December",
]

FIGURE_METADATA: Dict[str, Tuple[str, str]] = {
    "target_distribution.png": ("Sama Amr (Phase 2)", "Target CO(GT) distribution highlighting right-skewed urban peaks."),
    "feature_distributions.png": ("Sama Amr (Phase 2)", "Histograms of chemical sensors and ambient meteorological variables."),
    "correlation_heatmap.png": ("Sama Amr (Phase 2)", "Primary sensor correlation matrix."),
    "co_time_series.png": ("Sama Amr (Phase 2)", "Hourly CO(GT) trajectory across March 2004 – April 2005."),
    "outliers_boxplot.png": ("Sama Amr (Phase 2)", "Tukey IQR outlier spread across numerical primary features."),
    "scraped_temperature_trend.png": ("Kareem Soliman (Phase 3)", "Timeanddate daily temperature envelope (Mean/Min/Max) for Rome."),
    "scraped_weather_distributions.png": ("Kareem Soliman (Phase 3)", "Empirical distributions of scraped daily weather variables."),
    "scraped_precipitation_monthly.png": ("Kareem Soliman (Phase 3)", "Monthly precipitation days across Rome's Mediterranean seasons."),
    "scraped_weather_conditions.png": ("Kareem Soliman (Phase 3)", "Frequency of dominant daily weather conditions."),
    "api_weather_trends.png": ("Ahmed Wael (Phase 3)", "Open-Meteo hourly reanalysis profiles for Rome (2004–2005)."),
    "api_primary_temperature_comparison.png": ("Ahmed Wael (Phase 3)", "Primary sensor T vs Open-Meteo temperature_2m (r = 0.9508)."),
    "api_primary_humidity_comparison.png": ("Ahmed Wael (Phase 3)", "Primary sensor RH vs Open-Meteo relative_humidity_2m (r = 0.6894)."),
    "new_features_correlation_with_target.png": ("Ahmed Wael (Phase 3)", "Pearson correlations of Open-Meteo features with CO(GT)."),
    "feature_importance_comparison.png": ("Ahmed Wael (Phase 3)", "Baseline vs weather-augmented feature importance comparison."),
    "integration_match_audit.png": ("Mahmoud Alkhateeb (Phase 3)", "Left-join match rates (100%) and retained sensor missingness audit."),
    "temporal_co_patterns.png": ("Mahmoud Alkhateeb (Phase 3)", "Diurnal rush-hour and weekday vs weekend CO(GT) patterns."),
    "engineered_features_correlation.png": ("Mahmoud Alkhateeb (Phase 3)", "Top engineered and exogenous feature correlations with CO(GT)."),
    "integration_benchmark_comparison.png": ("Mahmoud Alkhateeb (Phase 3)", "3-stage chronological benchmark (R2: 0.8169 -> 0.8447 -> 0.8664)."),
    "final_eda_correlation_heatmap.png": ("Abdelrahman (Phase 4)", "Final dataset top-14 correlation matrix with CO(GT)."),
    "final_eda_weather_vs_co.png": ("Abdelrahman (Phase 4)", "Atmospheric pressure, wind speed, temperature, and rain vs CO(GT)."),
    "final_eda_seasonal_rush_heatmap.png": ("Abdelrahman (Phase 4)", "Mean CO(GT) heatmaps by season, weekday, and hour of day."),
    "model_comparison_metrics.png": ("Abdelrahman (Phase 4-5)", "9-model chronological CV and hold-out R2/RMSE comparison."),
    "best_model_actual_vs_predicted.png": ("Abdelrahman (Phase 5)", "ExtraTrees (Tuned) hold-out actual vs predicted tracking."),
    "best_model_residual_diagnostics.png": ("Abdelrahman (Phase 5)", "Hold-out residual distribution and residual vs predicted diagnostics."),
    "best_model_permutation_importance.png": ("Abdelrahman (Phase 5)", "Top 15 hold-out permutation importances (10 repeats)."),
    "best_model_error_by_regime.png": ("Abdelrahman (Phase 5)", "Error breakdown across traffic, day-of-week, outage, and CO regimes."),
}


# ---------------------------------------------------------------------------
# Cached Data & Artifact Loaders
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading trained ExtraTrees CO(GT) pipeline...")
def load_model() -> Any:
    """Load the serialized scikit-learn Pipeline, with a cross-version fit fallback."""
    if MODEL_PATH.exists():
        try:
            return joblib.load(MODEL_PATH)
        except Exception:
            pass

    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import ExtraTreesRegressor
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder

    df = load_final_dataset()
    train_df = df.iloc[:TRAIN_ROW_COUNT]
    feature_cols = [c for c in df.columns if c not in DROP_NON_FEATURES]
    cat_cols = ["daily_dominant_weather"] if "daily_dominant_weather" in feature_cols else []
    num_cols = [c for c in feature_cols if c not in cat_cols]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", Pipeline([("imputer", SimpleImputer(strategy="median"))]), num_cols),
            (
                "cat",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                ]),
                cat_cols,
            ),
        ],
        remainder="drop",
    )
    pipe = Pipeline([
        ("preprocessor", preprocessor),
        (
            "model",
            ExtraTreesRegressor(
                n_estimators=250,
                max_depth=14,
                min_samples_split=5,
                min_samples_leaf=4,
                max_features=1.0,
                random_state=42,
                n_jobs=-1,
            ),
        ),
    ])
    pipe.fit(train_df[feature_cols], train_df[TARGET])
    return pipe


@st.cache_data(show_spinner="Loading integrated dataset...")
def load_final_dataset() -> pd.DataFrame:
    """Load the 7,674 x 69 master integrated dataset."""
    if not FINAL_DATASET_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {FINAL_DATASET_PATH}")
    return pd.read_csv(FINAL_DATASET_PATH)


@st.cache_data
def load_training_metadata() -> Dict[str, Any]:
    """Compute training-split medians, categorical mode, bounds, and 66-column order."""
    df = load_final_dataset()
    feature_columns = [c for c in df.columns if c not in DROP_NON_FEATURES]
    train_df = df.iloc[:TRAIN_ROW_COUNT]

    defaults: Dict[str, Any] = {}
    bounds: Dict[str, Tuple[float, float, float]] = {}

    for col in feature_columns:
        if pd.api.types.is_numeric_dtype(train_df[col]):
            series = train_df[col].dropna()
            full_series = df[col].dropna()
            med = float(series.median())
            defaults[col] = int(round(med)) if pd.api.types.is_integer_dtype(train_df[col]) else round(med, 4)
            bounds[col] = (float(full_series.min()), med, float(full_series.max()))
        else:
            mode_vals = train_df[col].dropna().mode()
            defaults[col] = str(mode_vals.iloc[0]) if len(mode_vals) > 0 else "Sunny."

    weather_categories = sorted(df["daily_dominant_weather"].dropna().unique().tolist())

    return {
        "feature_columns": feature_columns,
        "defaults": defaults,
        "bounds": bounds,
        "weather_categories": weather_categories,
    }


@st.cache_data
def load_model_comparison() -> pd.DataFrame:
    """Load the 9-model chronological CV & hold-out comparison CSV."""
    return pd.read_csv(MODEL_COMPARISON_PATH)


@st.cache_data
def load_eval_report() -> Dict[str, Any]:
    """Load the structured evaluation JSON report."""
    with open(EVAL_REPORT_PATH, "r", encoding="utf-8") as fh:
        return json.load(fh)


@st.cache_data
def load_test_predictions() -> pd.DataFrame:
    """Load the 1,535 hold-out chronological predictions and residuals."""
    df = pd.read_csv(TEST_PREDICTIONS_PATH)
    df["datetime_dt"] = pd.to_datetime(df["datetime"])
    return df


@st.cache_data
def list_report_figures() -> List[Path]:
    """Return sorted PNG figure paths from reports/figures/."""
    if not FIGURES_DIR.exists():
        return []
    return sorted(FIGURES_DIR.glob("*.png"))


# ---------------------------------------------------------------------------
# Pure Feature-Engineering & Inference Helpers
# ---------------------------------------------------------------------------
def map_season(month: int) -> int:
    """Map calendar month (1-12) to season: 1=Winter, 2=Spring, 3=Summer, 4=Autumn."""
    if month in (12, 1, 2):
        return 1
    if month in (3, 4, 5):
        return 2
    if month in (6, 7, 8):
        return 3
    return 4


def classify_co_level(co_value: float) -> Tuple[str, str, str]:
    """Map predicted CO(GT) in mg/m^3 to Good / Moderate / High category, color, and note."""
    if co_value < 1.5:
        return "Good", "#16a34a", "Low urban concentration (< 1.5 mg/m³)"
    if co_value < 3.5:
        return "Moderate", "#d97706", "Elevated traffic-influenced concentration (1.5 – 3.5 mg/m³)"
    return "High", "#dc2626", "High pollution episode (>= 3.5 mg/m³)"


def build_feature_dataframe(
    user_inputs: Dict[str, Any],
    training_defaults: Dict[str, Any],
    feature_columns: List[str],
    simulate_outage: bool = False,
) -> pd.DataFrame:
    """Construct an exact 66-column feature DataFrame matching final_dataset.csv schema.

    Fills secondary rolling/daily defaults from training medians, overlays user inputs,
    computes cyclical calendar encodings and physical fusion/meteorological indices, and
    handles Sensor Board Outage simulation by setting the 9 onboard channels plus
    temp_gradient and humidity_gradient to np.nan with sensor_board_outage_flag=1.
    """
    row: Dict[str, Any] = dict(training_defaults)
    for key, val in user_inputs.items():
        if key in row:
            row[key] = val

    # Weather & physical indices (matching src/integration.py)
    temp_2m = float(row["temperature_2m"])
    rh_2m = float(row["relative_humidity_2m"])
    dew_2m = float(row["dew_point_2m"])
    precip = float(row["precipitation"])
    pressure = float(row["surface_pressure"])
    wind_spd = float(row["wind_speed_10m"])
    wind_dir = float(row["wind_direction_10m"])

    wind_rad = float(np.deg2rad(wind_dir))
    wind_dir_sin = round(float(np.sin(wind_rad)), 4)
    wind_dir_cos = round(float(np.cos(wind_rad)), 4)
    row["wind_dir_sin"] = wind_dir_sin
    row["wind_dir_cos"] = wind_dir_cos
    row["wind_u"] = round(-wind_spd * wind_dir_sin, 2)
    row["wind_v"] = round(-wind_spd * wind_dir_cos, 2)

    row["dew_point_spread"] = round(temp_2m - dew_2m, 2)
    row["stagnation_index"] = round(pressure / (wind_spd + 1.0), 2)
    row["is_raining"] = int(precip > 0.0)

    # Calendar & cyclical features
    hour = int(row["hour"])
    month = int(row["month"])
    dow = int(row["day_of_week"])

    row["hour"] = hour
    row["month"] = month
    row["day_of_week"] = dow
    row["is_weekend"] = int(dow >= 5)
    row["is_rush_hour"] = int(hour in RUSH_HOURS)
    row["season"] = map_season(month)

    row["hour_sin"] = round(float(np.sin(2.0 * np.pi * hour / 24.0)), 4)
    row["hour_cos"] = round(float(np.cos(2.0 * np.pi * hour / 24.0)), 4)
    row["dow_sin"] = round(float(np.sin(2.0 * np.pi * dow / 7.0)), 4)
    row["dow_cos"] = round(float(np.cos(2.0 * np.pi * dow / 7.0)), 4)
    row["month_sin"] = round(float(np.sin(2.0 * np.pi * month / 12.0)), 4)
    row["month_cos"] = round(float(np.cos(2.0 * np.pi * month / 12.0)), 4)

    # Sensor Board Outage handling
    t_val = row.get("T")
    rh_val = row.get("RH")
    is_outage = bool(simulate_outage or pd.isna(t_val))

    if is_outage:
        for col in OUTAGE_NAN_COLUMNS:
            row[col] = np.nan
        row["sensor_board_outage_flag"] = 1
        row["T_fused"] = round(temp_2m, 2)
        row["RH_fused"] = round(rh_2m, 2)
    else:
        t_num = float(t_val)
        rh_num = float(rh_val) if not pd.isna(rh_val) else rh_2m
        row["sensor_board_outage_flag"] = 0
        row["T_fused"] = round(t_num, 2)
        row["RH_fused"] = round(rh_num, 2)
        row["temp_gradient"] = round(t_num - temp_2m, 2)
        row["humidity_gradient"] = round(rh_num - rh_2m, 2)

    return pd.DataFrame([row], columns=feature_columns)


def prepare_batch_features(
    uploaded_df: pd.DataFrame,
    training_defaults: Dict[str, Any],
    feature_columns: List[str],
) -> Tuple[pd.DataFrame, Optional[pd.Series], Optional[pd.Series]]:
    """Align an uploaded CSV DataFrame to the exact 66-column feature schema.

    Preserves optional `datetime` and ground-truth `CO(GT)` columns for display/scoring,
    fills any omitted feature columns from training defaults, and orders columns strictly.
    """
    dt_series = uploaded_df["datetime"].copy() if "datetime" in uploaded_df.columns else None
    y_true_series = (
        pd.to_numeric(uploaded_df[TARGET], errors="coerce")
        if TARGET in uploaded_df.columns
        else None
    )

    aligned = pd.DataFrame(index=uploaded_df.index)
    for col in feature_columns:
        if col in uploaded_df.columns:
            aligned[col] = uploaded_df[col]
        else:
            aligned[col] = training_defaults[col]

    return aligned[feature_columns], dt_series, y_true_series


# ---------------------------------------------------------------------------
# Plotly Chart Builders
# ---------------------------------------------------------------------------
def make_co_gauge(co_value: float) -> go.Figure:
    """Create a Plotly gauge indicator for predicted CO(GT) in mg/m^3."""
    label, color, _ = classify_co_level(co_value)
    axis_max = max(8.0, float(np.ceil(co_value + 1.0)))

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=co_value,
            number={"suffix": " mg/m³", "valueformat": ".2f", "font": {"size": 34}},
            title={"text": f"Predicted CO(GT) — <b>{label}</b>", "font": {"size": 17}},
            gauge={
                "axis": {"range": [0, axis_max], "tickwidth": 1},
                "bar": {"color": color, "thickness": 0.28},
                "bgcolor": "white",
                "borderwidth": 1,
                "bordercolor": "#cbd5e1",
                "steps": [
                    {"range": [0, 1.5], "color": "rgba(22, 163, 74, 0.18)"},
                    {"range": [1.5, 3.5], "color": "rgba(217, 119, 6, 0.20)"},
                    {"range": [3.5, axis_max], "color": "rgba(220, 38, 38, 0.18)"},
                ],
                "threshold": {
                    "line": {"color": color, "width": 4},
                    "thickness": 0.8,
                    "value": co_value,
                },
            },
        )
    )
    fig.update_layout(height=290, margin=dict(l=20, r=20, t=55, b=15))
    return fig


def make_model_comparison_chart(comp_df: pd.DataFrame) -> go.Figure:
    """Build interactive 2-panel Plotly chart comparing all 9 benchmark models."""
    ordered = comp_df.sort_values("cv_rmse_mean", ascending=True).copy()
    colors = [
        "#0f766e" if name == "ExtraTrees (Tuned)" else "#64748b"
        for name in ordered["model_name"]
    ]

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Hold-Out Test R² (Higher is Better)", "5-Fold CV & Hold-Out RMSE (Lower is Better)"),
        horizontal_spacing=0.14,
    )

    fig.add_trace(
        go.Bar(
            y=ordered["model_name"],
            x=ordered["r2"],
            orientation="h",
            marker_color=colors,
            text=ordered["r2"].map(lambda v: f"{v:.4f}"),
            textposition="outside",
            name="Test R²",
            hovertemplate="%{y}<br>Test R²: %{x:.4f}<extra></extra>",
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Bar(
            y=ordered["model_name"],
            x=ordered["cv_rmse_mean"],
            orientation="h",
            name="5-Fold CV RMSE",
            marker_color="#3b82f6",
            error_x=dict(type="data", array=ordered["cv_rmse_std"], visible=True, thickness=1.2),
            hovertemplate="%{y}<br>CV RMSE: %{x:.4f}<extra></extra>",
        ),
        row=1,
        col=2,
    )
    fig.add_trace(
        go.Bar(
            y=ordered["model_name"],
            x=ordered["rmse"],
            orientation="h",
            name="Hold-Out Test RMSE",
            marker_color="#f59e0b",
            hovertemplate="%{y}<br>Test RMSE: %{x:.4f}<extra></extra>",
        ),
        row=1,
        col=2,
    )

    fig.update_yaxes(autorange="reversed", row=1, col=1)
    fig.update_yaxes(autorange="reversed", showticklabels=False, row=1, col=2)
    fig.update_xaxes(range=[0, 1.02], title_text="Test R²", row=1, col=1)
    fig.update_xaxes(title_text="RMSE (mg/m³)", row=1, col=2)
    fig.update_layout(
        height=440,
        barmode="group",
        legend=dict(orientation="h", yanchor="bottom", y=1.08, xanchor="right", x=1),
        margin=dict(l=20, r=20, t=70, b=20),
    )
    return fig


def make_test_tracking_chart(pred_df: pd.DataFrame) -> go.Figure:
    """Plot chronological hold-out actual vs predicted CO(GT) with outage markers."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=pred_df["datetime_dt"],
            y=pred_df["y_true"],
            mode="lines",
            name="Actual CO(GT)",
            line=dict(color="#1e293b", width=1.6),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=pred_df["datetime_dt"],
            y=pred_df["y_pred"],
            mode="lines",
            name="Predicted CO(GT)",
            line=dict(color="#0ea5e9", width=1.5),
        )
    )

    outages = pred_df[pred_df["sensor_board_outage_flag"] == 1]
    if not outages.empty:
        fig.add_trace(
            go.Scatter(
                x=outages["datetime_dt"],
                y=outages["y_pred"],
                mode="markers",
                name="Sensor Outage Fallback (n=76)",
                marker=dict(color="#dc2626", size=7, symbol="diamond"),
            )
        )

    fig.update_layout(
        title="Chronological Hold-Out Tracking (1,535 Unseen Hours: Jan 29 – Apr 04, 2005)",
        xaxis_title="Timestamp",
        yaxis_title="CO(GT) (mg/m³)",
        hovermode="x unified",
        height=410,
        xaxis=dict(rangeslider=dict(visible=True)),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=20, r=20, t=60, b=20),
    )
    return fig


def make_actual_vs_pred_scatter(pred_df: pd.DataFrame) -> go.Figure:
    """Plot actual vs predicted scatter colored by operating condition."""
    plot_df = pred_df.copy()
    plot_df["Condition"] = np.where(
        plot_df["sensor_board_outage_flag"] == 1,
        "Sensor Outage Fallback",
        np.where(plot_df["is_rush_hour"] == 1, "Rush Hour (Normal)", "Non-Rush (Normal)"),
    )
    max_val = float(max(plot_df["y_true"].max(), plot_df["y_pred"].max()) + 0.3)

    fig = px.scatter(
        plot_df,
        x="y_true",
        y="y_pred",
        color="Condition",
        color_discrete_map={
            "Non-Rush (Normal)": "#64748b",
            "Rush Hour (Normal)": "#0ea5e9",
            "Sensor Outage Fallback": "#dc2626",
        },
        opacity=0.7,
        hover_data=["datetime", "abs_error"],
        title="Hold-Out Actual vs Predicted Scatter",
        labels={"y_true": "Actual CO(GT) (mg/m³)", "y_pred": "Predicted CO(GT) (mg/m³)"},
    )
    fig.add_trace(
        go.Scatter(
            x=[0, max_val],
            y=[0, max_val],
            mode="lines",
            name="Ideal y = x",
            line=dict(color="#0f172a", dash="dash", width=1.5),
        )
    )
    fig.update_layout(height=380, margin=dict(l=20, r=20, t=55, b=20))
    return fig


def make_regime_breakdown_chart(regimes: List[Dict[str, Any]]) -> go.Figure:
    """Plot RMSE, MAE, and R2 across operating regimes."""
    reg_df = pd.DataFrame(regimes)

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("RMSE & MAE by Regime (mg/m³)", "Explained Variance (R²) by Regime"),
        horizontal_spacing=0.14,
    )
    fig.add_trace(
        go.Bar(
            y=reg_df["regime"],
            x=reg_df["rmse"],
            orientation="h",
            name="RMSE",
            marker_color="#ef4444",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(
            y=reg_df["regime"],
            x=reg_df["mae"],
            orientation="h",
            name="MAE",
            marker_color="#3b82f6",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(
            y=reg_df["regime"],
            x=reg_df["r2"],
            orientation="h",
            name="R²",
            marker_color=["#0f766e" if v >= 0.8 else "#f59e0b" if v >= 0 else "#dc2626" for v in reg_df["r2"]],
            text=reg_df["r2"].map(lambda v: f"{v:.3f}"),
            textposition="outside",
        ),
        row=1,
        col=2,
    )

    fig.update_yaxes(autorange="reversed", row=1, col=1)
    fig.update_yaxes(autorange="reversed", showticklabels=False, row=1, col=2)
    fig.update_xaxes(title_text="Error (mg/m³)", row=1, col=1)
    fig.update_xaxes(title_text="R²", row=1, col=2)
    fig.update_layout(
        height=430,
        barmode="group",
        legend=dict(orientation="h", yanchor="bottom", y=1.08, xanchor="right", x=1),
        margin=dict(l=20, r=20, t=70, b=20),
    )
    return fig


def make_permutation_importance_chart(perm_items: List[Dict[str, Any]]) -> go.Figure:
    """Plot Top 15 hold-out permutation importances with standard deviation error bars."""
    perm_df = pd.DataFrame(perm_items).sort_values("rmse_increase_mean", ascending=True)
    fig = go.Figure(
        go.Bar(
            x=perm_df["rmse_increase_mean"],
            y=perm_df["feature"],
            orientation="h",
            marker_color="#0f766e",
            error_x=dict(type="data", array=perm_df["rmse_increase_std"], visible=True, thickness=1.3),
            text=perm_df["rmse_increase_mean"].map(lambda v: f"+{v:.4f}"),
            textposition="outside",
            hovertemplate="%{y}<br>Mean RMSE Increase: +%{x:.5f} mg/m³<extra></extra>",
        )
    )
    fig.update_layout(
        title="Top 15 Hold-Out Permutation Importances (Mean RMSE Increase ± SD, 10 Repeats)",
        xaxis_title="Mean Increase in Test RMSE When Shuffled (mg/m³)",
        yaxis_title="Feature",
        height=470,
        margin=dict(l=20, r=40, t=55, b=20),
    )
    return fig


# ---------------------------------------------------------------------------
# Preset State Management for Tab 1
# ---------------------------------------------------------------------------
def _apply_preset_to_session(row_dict: Dict[str, Any], outage_mode: bool) -> None:
    """Update Tab 1 widget session_state keys cleanly via callback."""
    for field in [
        "PT08.S1(CO)",
        "C6H6(GT)",
        "PT08.S2(NMHC)",
        "NOx(GT)",
        "PT08.S3(NOx)",
        "NO2(GT)",
        "PT08.S4(NO2)",
        "PT08.S5(O3)",
        "T",
        "RH",
        "AH",
        "temperature_2m",
        "relative_humidity_2m",
        "dew_point_2m",
        "apparent_temperature",
        "precipitation",
        "surface_pressure",
        "wind_speed_10m",
        "wind_direction_10m",
        "wind_gusts_10m",
        "cloud_cover",
        "weather_code",
        "hour",
        "month",
        "day_of_week",
    ]:
        val = row_dict.get(field)
        if val is not None and not pd.isna(val):
            st.session_state[f"live_{field}"] = (
                int(round(float(val)))
                if field in {"hour", "month", "day_of_week", "weather_code"}
                else float(val)
            )
    st.session_state["live_outage_toggle"] = outage_mode


def _init_live_session_state(defaults: Dict[str, Any]) -> None:
    """Initialize Tab 1 widget session_state keys once."""
    if "live_initialized" in st.session_state:
        return
    _apply_preset_to_session(defaults, outage_mode=False)
    st.session_state["live_initialized"] = True


# ---------------------------------------------------------------------------
# Tab Renderers
# ---------------------------------------------------------------------------
def render_live_predictor_tab(
    model: Any,
    df: pd.DataFrame,
    meta: Dict[str, Any],
) -> None:
    """Tab 1: Live CO(GT) Predictor with Sensor Board Outage Simulation."""
    defaults = meta["defaults"]
    bounds = meta["bounds"]
    feature_columns = meta["feature_columns"]
    _init_live_session_state(defaults)

    st.subheader("Live CO(GT) Inference & Sensor Outage Simulator")
    st.caption(
        "Adjust onboard chemical sensor readings, Open-Meteo meteorological inputs, and timestamp "
        "parameters, or simulate a 9-channel sensor board outage to observe automatic weather + NOx fallback."
    )

    # Preset scenarios from real hold-out rows / training medians
    test_slice = df.iloc[TRAIN_ROW_COUNT:]
    rush_high_candidates = test_slice[(test_slice["is_rush_hour"] == 1) & (test_slice[TARGET] >= 4.0) & (test_slice["sensor_board_outage_flag"] == 0)]
    clean_breeze_candidates = test_slice[(test_slice["wind_speed_10m"] >= 14.0) & (test_slice[TARGET] < 1.2) & (test_slice["sensor_board_outage_flag"] == 0)]
    outage_candidates = test_slice[test_slice["sensor_board_outage_flag"] == 1]

    rush_sample = (rush_high_candidates.iloc[0] if not rush_high_candidates.empty else test_slice.iloc[0]).to_dict()
    breeze_sample = (clean_breeze_candidates.iloc[0] if not clean_breeze_candidates.empty else test_slice.iloc[-1]).to_dict()
    outage_sample = (outage_candidates.iloc[0] if not outage_candidates.empty else defaults)
    if not isinstance(outage_sample, dict):
        outage_sample = outage_sample.to_dict()

    p_col1, p_col2, p_col3, p_col4, p_col5 = st.columns([1.1, 1.1, 1.1, 1.2, 1.5])
    with p_col1:
        st.button(
            "Median Baseline",
            width="stretch",
            on_click=_apply_preset_to_session,
            args=(defaults, False),
        )
    with p_col2:
        st.button(
            "Rush Hour Peak",
            width="stretch",
            on_click=_apply_preset_to_session,
            args=(rush_sample, False),
        )
    with p_col3:
        st.button(
            "Clean Windy Hour",
            width="stretch",
            on_click=_apply_preset_to_session,
            args=(breeze_sample, False),
        )
    with p_col4:
        st.button(
            "Real Outage Sample",
            width="stretch",
            on_click=_apply_preset_to_session,
            args=(outage_sample, True),
        )
    with p_col5:
        simulate_outage = st.toggle(
            "Simulate Sensor Board Outage",
            key="live_outage_toggle",
            help=(
                "Sets all 9 onboard sensor channels (PT08.S1–S5, C6H6, T, RH, AH) plus "
                "temp_gradient & humidity_gradient to NaN and sensor_board_outage_flag = 1."
            ),
        )

    if simulate_outage:
        st.warning(
            "**Sensor Board Outage Active (`sensor_board_outage_flag = 1`)**: The 9 onboard channels "
            "(`PT08.S1(CO)`, `C6H6(GT)`, `PT08.S2(NMHC)`, `PT08.S3(NOx)`, `PT08.S4(NO2)`, `PT08.S5(O3)`, "
            "`T`, `RH`, `AH`) plus `temp_gradient` and `humidity_gradient` are set to `NaN`. "
            "Prediction automatically falls back to `T_fused = temperature_2m`, `RH_fused = relative_humidity_2m`, "
            "`NOx(GT)` / `NO2(GT)`, Open-Meteo weather, and temporal encodings.",
            icon="⚠️",
        )

    col_chem, col_wx, col_out = st.columns([1.1, 1.1, 1.15], gap="large")

    def _slider_bounds(col_name: str, pad_min: Optional[float] = None, pad_max: Optional[float] = None) -> Tuple[float, float]:
        lo, _, hi = bounds[col_name]
        if pad_min is not None:
            lo = min(lo, pad_min)
        if pad_max is not None:
            hi = max(hi, pad_max)
        return float(np.floor(lo * 100.0) / 100.0), float(np.ceil(hi * 100.0) / 100.0)

    with col_chem:
        st.markdown("#### 1. Chemical & Onboard Sensors")
        st.caption("Onboard array (disabled automatically during Sensor Board Outage):")
        s1_min, s1_max = _slider_bounds("PT08.S1(CO)")
        pt08_s1 = st.slider("PT08.S1(CO) [Tin Oxide]", s1_min, s1_max, step=5.0, key="live_PT08.S1(CO)", disabled=simulate_outage)

        c6_min, c6_max = _slider_bounds("C6H6(GT)", 0.0)
        c6h6 = st.slider("C6H6(GT) [Benzene µg/m³]", c6_min, c6_max, step=0.2, key="live_C6H6(GT)", disabled=simulate_outage)

        s2_min, s2_max = _slider_bounds("PT08.S2(NMHC)")
        pt08_s2 = st.slider("PT08.S2(NMHC) [Titania]", s2_min, s2_max, step=5.0, key="live_PT08.S2(NMHC)", disabled=simulate_outage)

        s3_min, s3_max = _slider_bounds("PT08.S3(NOx)")
        pt08_s3 = st.slider("PT08.S3(NOx) [Tungsten Oxide]", s3_min, s3_max, step=5.0, key="live_PT08.S3(NOx)", disabled=simulate_outage)

        s4_min, s4_max = _slider_bounds("PT08.S4(NO2)")
        pt08_s4 = st.slider("PT08.S4(NO2) [Tungsten Oxide]", s4_min, s4_max, step=5.0, key="live_PT08.S4(NO2)", disabled=simulate_outage)

        s5_min, s5_max = _slider_bounds("PT08.S5(O3)")
        pt08_s5 = st.slider("PT08.S5(O3) [Indium Oxide]", s5_min, s5_max, step=5.0, key="live_PT08.S5(O3)", disabled=simulate_outage)

        t_col, rh_col, ah_col = st.columns(3)
        with t_col:
            t_min, t_max = _slider_bounds("T", -5.0, 45.0)
            onboard_t = st.number_input("Onboard T (°C)", t_min, t_max, step=0.5, key="live_T", disabled=simulate_outage)
        with rh_col:
            rh_min, rh_max = _slider_bounds("RH", 0.0, 100.0)
            onboard_rh = st.number_input("Onboard RH (%)", rh_min, rh_max, step=1.0, key="live_RH", disabled=simulate_outage)
        with ah_col:
            ah_min, ah_max = _slider_bounds("AH", 0.0)
            onboard_ah = st.number_input("Onboard AH", ah_min, ah_max, step=0.05, key="live_AH", disabled=simulate_outage)

        st.markdown("**Reference Gas Analyzers (Active in Outage Fallback)**")
        nox_min, nox_max = _slider_bounds("NOx(GT)", 0.0)
        nox_gt = st.slider("NOx(GT) (ppb)", nox_min, nox_max, step=5.0, key="live_NOx(GT)")
        no2_min, no2_max = _slider_bounds("NO2(GT)", 0.0)
        no2_gt = st.slider("NO2(GT) (µg/m³)", no2_min, no2_max, step=2.0, key="live_NO2(GT)")

    with col_wx:
        st.markdown("#### 2. Open-Meteo Weather & Timestamp")
        wx1, wx2 = st.columns(2)
        with wx1:
            t2m_min, t2m_max = _slider_bounds("temperature_2m", -5.0, 42.0)
            temp_2m = st.slider("temperature_2m (°C)", t2m_min, t2m_max, step=0.5, key="live_temperature_2m")

            dp_min, dp_max = _slider_bounds("dew_point_2m", -15.0, 30.0)
            dew_point_2m = st.slider("dew_point_2m (°C)", dp_min, dp_max, step=0.5, key="live_dew_point_2m")

            sp_min, sp_max = _slider_bounds("surface_pressure", 975.0, 1035.0)
            surface_pressure = st.slider("surface_pressure (hPa)", sp_min, sp_max, step=0.5, key="live_surface_pressure")

            ws_min, ws_max = _slider_bounds("wind_speed_10m", 0.0, 35.0)
            wind_speed_10m = st.slider("wind_speed_10m (km/h)", ws_min, ws_max, step=0.5, key="live_wind_speed_10m")

            pr_min, pr_max = _slider_bounds("precipitation", 0.0, 10.0)
            precipitation = st.number_input("precipitation (mm)", pr_min, pr_max, step=0.1, key="live_precipitation")

            cc_min, cc_max = _slider_bounds("cloud_cover", 0.0, 100.0)
            cloud_cover = st.slider("cloud_cover (%)", cc_min, cc_max, step=5.0, key="live_cloud_cover")

        with wx2:
            rh2m_min, rh2m_max = _slider_bounds("relative_humidity_2m", 5.0, 100.0)
            rh_2m = st.slider("relative_humidity_2m (%)", rh2m_min, rh2m_max, step=1.0, key="live_relative_humidity_2m")

            at_min, at_max = _slider_bounds("apparent_temperature", -10.0, 42.0)
            apparent_temp = st.slider("apparent_temperature (°C)", at_min, at_max, step=0.5, key="live_apparent_temperature")

            wd_min, wd_max = _slider_bounds("wind_direction_10m", 0.0, 360.0)
            wind_dir_10m = st.slider("wind_direction_10m (°)", wd_min, wd_max, step=5.0, key="live_wind_direction_10m")

            wg_min, wg_max = _slider_bounds("wind_gusts_10m", 0.0, 75.0)
            wind_gusts_10m = st.slider("wind_gusts_10m (km/h)", wg_min, wg_max, step=0.5, key="live_wind_gusts_10m")

            wc_min, wc_max = _slider_bounds("weather_code", 0.0, 99.0)
            weather_code = st.number_input("WMO weather_code", int(wc_min), int(wc_max), step=1, key="live_weather_code")

        st.markdown("**Timestamp Inputs**")
        ts1, ts2, ts3 = st.columns(3)
        with ts1:
            hour = st.slider("Hour (0–23)", 0, 23, step=1, key="live_hour")
        with ts2:
            month = st.selectbox(
                "Month",
                options=list(range(1, 13)),
                format_func=lambda m: MONTH_LABELS[m - 1],
                key="live_month",
            )
        with ts3:
            day_of_week = st.selectbox(
                "Day of Week",
                options=list(range(7)),
                format_func=lambda d: DAY_LABELS[d],
                key="live_day_of_week",
            )

        with st.expander("Secondary Rolling & Daily Defaults (Auto-Filled from Training Medians)", expanded=False):
            daily_weather = st.selectbox(
                "daily_dominant_weather",
                options=meta["weather_categories"],
                index=meta["weather_categories"].index(defaults["daily_dominant_weather"])
                if defaults["daily_dominant_weather"] in meta["weather_categories"]
                else 0,
            )
            t24_override = st.number_input(
                "temperature_2m_rolling_24h (°C)",
                min_value=-5.0,
                max_value=40.0,
                value=float(defaults["temperature_2m_rolling_24h"]),
                step=0.5,
            )
            w24_override = st.number_input(
                "wind_speed_10m_rolling_24h (km/h)",
                min_value=0.0,
                max_value=35.0,
                value=float(defaults["wind_speed_10m_rolling_24h"]),
                step=0.5,
            )
            p24_override = st.number_input(
                "surface_pressure_rolling_24h (hPa)",
                min_value=980.0,
                max_value=1035.0,
                value=float(defaults["surface_pressure_rolling_24h"]),
                step=0.5,
            )

    user_inputs: Dict[str, Any] = {
        "PT08.S1(CO)": pt08_s1,
        "C6H6(GT)": c6h6,
        "PT08.S2(NMHC)": pt08_s2,
        "NOx(GT)": nox_gt,
        "PT08.S3(NOx)": pt08_s3,
        "NO2(GT)": no2_gt,
        "PT08.S4(NO2)": pt08_s4,
        "PT08.S5(O3)": pt08_s5,
        "T": onboard_t,
        "RH": onboard_rh,
        "AH": onboard_ah,
        "temperature_2m": temp_2m,
        "relative_humidity_2m": rh_2m,
        "dew_point_2m": dew_point_2m,
        "apparent_temperature": apparent_temp,
        "precipitation": precipitation,
        "surface_pressure": surface_pressure,
        "wind_speed_10m": wind_speed_10m,
        "wind_direction_10m": wind_dir_10m,
        "wind_gusts_10m": wind_gusts_10m,
        "cloud_cover": cloud_cover,
        "weather_code": weather_code,
        "hour": hour,
        "month": month,
        "day_of_week": day_of_week,
        "daily_dominant_weather": daily_weather,
        "temperature_2m_rolling_24h": t24_override,
        "wind_speed_10m_rolling_24h": w24_override,
        "surface_pressure_rolling_24h": p24_override,
    }

    input_df = build_feature_dataframe(
        user_inputs=user_inputs,
        training_defaults=defaults,
        feature_columns=feature_columns,
        simulate_outage=simulate_outage,
    )
    pred_co = float(model.predict(input_df)[0])
    level_label, level_color, level_desc = classify_co_level(pred_co)

    with col_out:
        st.markdown("#### 3. Prediction & Air Quality Status")
        mode_text = "Sensor Board Outage (Weather Fallback)" if simulate_outage else "Normal (All Onboard Sensors Active)"
        mode_bg = "#fef2f2" if simulate_outage else "#f0fdf4"
        mode_border = "#fecaca" if simulate_outage else "#bbf7d0"
        mode_fg = "#991b1b" if simulate_outage else "#166534"

        st.markdown(
            f"""
            <div style="padding:14px 16px;border-radius:12px;border:1px solid {level_color}55;background:{level_color}18;margin-bottom:10px;">
                <div style="font-size:0.85rem;opacity:0.8;font-weight:600;">ESTIMATED CARBON MONOXIDE (CO(GT))</div>
                <div style="display:flex;align-items:baseline;gap:12px;margin-top:4px;">
                    <span style="font-size:2.3rem;font-weight:800;">{pred_co:.2f}</span>
                    <span style="font-size:1.05rem;font-weight:600;opacity:0.85;">mg/m³</span>
                    <span style="margin-left:auto;padding:4px 12px;border-radius:999px;background:{level_color};color:#fff;font-weight:700;font-size:0.9rem;">
                        {level_label}
                    </span>
                </div>
                <div style="font-size:0.84rem;opacity:0.88;margin-top:6px;">{level_desc}</div>
            </div>
            <div style="padding:8px 12px;border-radius:8px;border:1px solid {mode_border};background:{mode_bg};color:{mode_fg};font-size:0.84rem;font-weight:600;margin-bottom:8px;">
                Operating Mode: {mode_text}
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.plotly_chart(make_co_gauge(pred_co), width="stretch")

        # Computed physical & calendar summary
        r0 = input_df.iloc[0]
        season_map = {1: "Winter", 2: "Spring", 3: "Summer", 4: "Autumn"}
        m1, m2 = st.columns(2)
        m1.metric("T_fused / RH_fused", f"{r0['T_fused']:.1f} °C / {r0['RH_fused']:.0f} %")
        m2.metric("Stagnation Index", f"{r0['stagnation_index']:.1f}")
        m3, m4 = st.columns(2)
        m3.metric("Traffic Regime", "Rush Hour" if r0["is_rush_hour"] == 1 else "Non-Rush")
        m4.metric("Calendar Context", f"{season_map[int(r0['season'])]} · {'Weekend' if r0['is_weekend'] == 1 else 'Weekday'}")

    with st.expander("Inspect Constructed 66-Column Model Input Vector", expanded=False):
        st.caption(f"Exact schema shape: `{input_df.shape[0]} row x {input_df.shape[1]} columns` (matching `best_co_model.joblib.feature_names_in_`).")
        st.dataframe(input_df, width="stretch")


def render_batch_tab(model: Any, df: pd.DataFrame, meta: Dict[str, Any]) -> None:
    """Tab 2: Batch CSV Prediction with 24-row sample download, upload, chart & download."""
    feature_columns = meta["feature_columns"]
    defaults = meta["defaults"]

    st.subheader("Batch CSV Prediction")
    st.caption(
        "Download the 24-hour hold-out sample CSV (66 feature columns), or upload your own CSV matching "
        "the feature schema (or a slice of `final_dataset.csv`) to generate batch CO(GT) forecasts."
    )

    # 24-row representative hold-out sample (first 24 consecutive test hours starting at 07:00)
    sample_24_full = df.iloc[TRAIN_ROW_COUNT : TRAIN_ROW_COUNT + 24].copy()
    sample_24_features = sample_24_full[feature_columns]

    dl_col, info_col = st.columns([1.2, 2.8])
    with dl_col:
        st.download_button(
            label="Download 24-Row Sample CSV",
            data=sample_24_features.to_csv(index=False).encode("utf-8"),
            file_name="rome_air_quality_sample_24h.csv",
            mime="text/csv",
            width="stretch",
        )
    with info_col:
        st.info(
            "The sample contains 24 consecutive hold-out hours (`2005-01-29 07:00` → `2005-01-30 06:00`) "
            "across all 66 expected feature columns. Any omitted columns in custom CSVs are automatically filled from training medians.",
            icon="ℹ️",
        )

    uploaded_file = st.file_uploader(
        "Upload CSV for Batch CO(GT) Prediction",
        type=["csv"],
        help="Accepts 66-column feature CSVs or slices exported from data/final/final_dataset.csv.",
    )

    if uploaded_file is None:
        st.markdown("##### Preview of 24-Row Sample Input")
        st.dataframe(sample_24_features.head(8), width="stretch")
        return

    try:
        raw_upload = pd.read_csv(uploaded_file)
    except Exception as exc:
        st.error(f"Could not read uploaded CSV: {exc}")
        return

    if raw_upload.empty:
        st.warning("Uploaded CSV has 0 rows.")
        return

    X_batch, dt_series, y_true_series = prepare_batch_features(raw_upload, defaults, feature_columns)
    preds = model.predict(X_batch)

    results_df = raw_upload.copy()
    results_df["Predicted_CO(GT)"] = np.round(preds, 4)
    results_df["Air_Quality_Level"] = [classify_co_level(float(v))[0] for v in preds]

    # Batch KPIs
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Rows Scored", f"{len(results_df):,}")
    k2.metric("Mean Predicted CO(GT)", f"{float(np.mean(preds)):.2f} mg/m³")
    k3.metric("Peak Predicted CO(GT)", f"{float(np.max(preds)):.2f} mg/m³")
    outage_count = int((X_batch["sensor_board_outage_flag"] == 1).sum()) if "sensor_board_outage_flag" in X_batch.columns else 0
    k4.metric("Outage-Fallback Rows", f"{outage_count:,}")

    if y_true_series is not None and y_true_series.notna().all():
        mae_val = float(np.mean(np.abs(y_true_series - preds)))
        rmse_val = float(np.sqrt(np.mean((y_true_series - preds) ** 2)))
        ss_res = float(np.sum((y_true_series - preds) ** 2))
        ss_tot = float(np.sum((y_true_series - np.mean(y_true_series)) ** 2))
        r2_val = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else float("nan")
        st.success(
            f"Ground-truth `CO(GT)` detected in uploaded file — Batch Metrics: "
            f"**MAE = {mae_val:.4f}**, **RMSE = {rmse_val:.4f}**, **R² = {r2_val:.4f}**"
        )

    # Predictions chart
    x_axis = dt_series if dt_series is not None else pd.Series(range(1, len(results_df) + 1), name="Row")
    chart_col, cat_col = st.columns([2.2, 1.0])

    with chart_col:
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=x_axis,
                y=results_df["Predicted_CO(GT)"],
                mode="lines+markers",
                name="Predicted CO(GT)",
                line=dict(color="#0ea5e9", width=2),
                marker=dict(size=6),
            )
        )
        if y_true_series is not None and y_true_series.notna().any():
            fig.add_trace(
                go.Scatter(
                    x=x_axis,
                    y=y_true_series,
                    mode="lines+markers",
                    name="Actual CO(GT)",
                    line=dict(color="#1e293b", width=1.6, dash="dot"),
                    marker=dict(size=5),
                )
            )
        fig.add_hrect(y0=0, y1=1.5, fillcolor="rgba(22, 163, 74, 0.08)", line_width=0)
        fig.add_hrect(y0=1.5, y1=3.5, fillcolor="rgba(217, 119, 6, 0.08)", line_width=0)
        fig.add_hline(y=1.5, line_dash="dash", line_color="#16a34a", annotation_text="Good/Moderate (1.5)")
        fig.add_hline(y=3.5, line_dash="dash", line_color="#dc2626", annotation_text="Moderate/High (3.5)")
        fig.update_layout(
            title="Batch CO(GT) Predictions",
            xaxis_title="Timestamp" if dt_series is not None else "Row Index",
            yaxis_title="CO(GT) (mg/m³)",
            height=380,
            margin=dict(l=20, r=20, t=50, b=20),
        )
        st.plotly_chart(fig, width="stretch")

    with cat_col:
        counts = (
            results_df["Air_Quality_Level"]
            .value_counts()
            .reindex(["Good", "Moderate", "High"], fill_value=0)
            .reset_index()
        )
        counts.columns = ["Level", "Hours"]
        bar_fig = px.bar(
            counts,
            x="Level",
            y="Hours",
            color="Level",
            color_discrete_map={"Good": "#16a34a", "Moderate": "#d97706", "High": "#dc2626"},
            text="Hours",
            title="Air Quality Distribution",
        )
        bar_fig.update_layout(showlegend=False, height=380, margin=dict(l=20, r=20, t=50, b=20))
        st.plotly_chart(bar_fig, width="stretch")

    st.download_button(
        label="Download Predictions CSV",
        data=results_df.to_csv(index=False).encode("utf-8"),
        file_name="co_batch_predictions.csv",
        mime="text/csv",
    )
    st.dataframe(results_df, width="stretch")


def render_evaluation_tab(
    comp_df: pd.DataFrame,
    eval_report: Dict[str, Any],
    pred_df: pd.DataFrame,
) -> None:
    """Tab 3: Interactive Model & Evaluation Dashboard."""
    st.subheader("Model & Hold-Out Evaluation Dashboard")
    best_metrics = eval_report["best_model_test_metrics"]
    best_name = eval_report["best_model_name"]
    best_row = comp_df[comp_df["model_name"] == best_name].iloc[0]

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Winning Model", best_name)
    k2.metric("5-Fold CV RMSE", f"{best_row['cv_rmse_mean']:.4f}")
    k3.metric("Hold-Out Test R²", f"{best_metrics['r2']:.4f}")
    k4.metric("Hold-Out Test RMSE", f"{best_metrics['rmse']:.4f} mg/m³")
    k5.metric("Hold-Out Test MAE", f"{best_metrics['mae']:.4f} mg/m³")

    st.caption(
        f"Chronological Split — Train: `{eval_report['train_rows']:,}` hours (`{eval_report['train_range']}`) | "
        f"Hold-Out Test: `{eval_report['test_rows']:,}` hours (`{eval_report['test_range']}`)."
    )

    # 1. 9-Model Benchmark Comparison
    st.markdown("#### 1. 9-Model Chronological Benchmark Comparison")
    st.plotly_chart(make_model_comparison_chart(comp_df), width="stretch")
    with st.expander("View Full 9-Model Benchmark Table", expanded=False):
        st.dataframe(comp_df, width="stretch")

    # 2. Chronological Test Tracking & Scatter
    st.markdown("#### 2. Chronological Hold-Out Test Tracking")
    st.plotly_chart(make_test_tracking_chart(pred_df), width="stretch")

    sc_col, res_col = st.columns(2)
    with sc_col:
        st.plotly_chart(make_actual_vs_pred_scatter(pred_df), width="stretch")
    with res_col:
        res_fig = px.histogram(
            pred_df,
            x="residual",
            nbins=50,
            title="Hold-Out Residual Distribution (y_true − y_pred)",
            labels={"residual": "Residual (mg/m³)"},
            color_discrete_sequence=["#0f766e"],
        )
        res_fig.add_vline(x=0, line_dash="dash", line_color="#dc2626")
        res_fig.update_layout(height=380, margin=dict(l=20, r=20, t=55, b=20))
        st.plotly_chart(res_fig, width="stretch")

    # 3. Operating Regime Breakdown & 4. Top 15 Permutation Importances
    reg_col, perm_col = st.columns(2)
    with reg_col:
        st.markdown("#### 3. Operating Regime Robustness")
        st.plotly_chart(make_regime_breakdown_chart(eval_report["regime_breakdown"]), width="stretch")
    with perm_col:
        st.markdown("#### 4. Top 15 Permutation Importances")
        st.plotly_chart(
            make_permutation_importance_chart(eval_report["top_15_permutation_importance"]),
            width="stretch",
        )

    with st.expander("View Operating Regime Breakdown Table", expanded=False):
        st.dataframe(pd.DataFrame(eval_report["regime_breakdown"]), width="stretch")


def render_overview_tab(
    eval_report: Dict[str, Any],
    figures: List[Path],
) -> None:
    """Tab 4: CRISP-DM Project Overview, Team Contributions & Key Figures Gallery."""
    st.subheader("CRISP-DM Project Overview — Rome Urban Air Quality")
    st.markdown(
        "End-to-end **CRISP-DM** pipeline predicting hourly ground-level **Carbon Monoxide (`CO(GT)` in mg/m³)** "
        "in Rome, Italy by fusing street-level chemical multisensors (UCI Air Quality, March 2004 – April 2005), "
        "Open-Meteo ERA5 hourly meteorological reanalysis, and Timeanddate daily weather observations."
    )

    # Headline architecture metrics
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Final Dataset Shape", f"{eval_report['dataset_shape'][0]:,} × {eval_report['dataset_shape'][1]}")
    c2.metric("3-Stage Integration R²", "0.8169 → 0.8447 → 0.8664")
    c3.metric("Best Model Test R² / RMSE", f"{eval_report['best_model_test_metrics']['r2']:.4f} / {eval_report['best_model_test_metrics']['rmse']:.4f}")
    c4.metric("76-Hour Outage Fallback R²", "0.8515")

    st.markdown("#### Team Contributions & CRISP-DM Phases")
    team_rows = [
        {
            "Member": "Sama Amr (سما)",
            "CRISP-DM Focus": "Phases 1–3: Primary Dataset & Initial EDA",
            "Key Engineering & Findings": (
                "Cleaned AirQualityUCI (`-200` → `NaN`), unified ISO `datetime`, dropped 1,683 missing-target rows "
                "leaving `7,674 × 16` valid hourly records, and audited `NMHC(GT)` at `88.40%` missingness for removal."
            ),
            "Deliverables": "`src/primary_cleaning.py`, `primary_cleaned.csv`, `missing_values_report.csv`",
        },
        {
            "Member": "Kareem Soliman (كريم)",
            "CRISP-DM Focus": "Phase 3: Web Scraping & Daily Weather",
            "Key Engineering & Findings": (
                "Audited `robots.txt` on Timeanddate.com, discovered the September 2009 historical archive boundary, "
                "scraped 14 months (`Mar 2010 – Apr 2011`, `1,685` sub-daily records), and calibrated `355` daily summaries "
                "via `seasonal_calendar_proxy` for a 100% `date` join match."
            ),
            "Deliverables": "`src/scraping.py`, `scraped_weather.csv`, `scraped_cleaned.csv`",
        },
        {
            "Member": "Ahmed Wael (أحمد)",
            "CRISP-DM Focus": "Phase 3: Open-Meteo API & Fusion",
            "Key Engineering & Findings": (
                "Ingested `9,384` gap-free hourly ERA5 records for Rome (`Europe/Rome`, 0 nulls), validated `T` vs "
                "`temperature_2m` (`r = 0.9508`), imputed 330 onboard `T`/`RH` gaps, and proved a `7.68%` RMSE drop "
                "when adding Open-Meteo meteorology."
            ),
            "Deliverables": "`src/api.py`, `api_cleaned.csv`, `primary_api_fused.csv`",
        },
        {
            "Member": "Mahmoud Alkhateeb (الخطيب)",
            "CRISP-DM Focus": "Phase 3: Integration & Feature Engineering",
            "Key Engineering & Findings": (
                "Computed causal past-only rolling weather windows and wind `u/v` vectors on the continuous API grid, "
                "executed 100%-matched hourly + daily Left Joins (`7,674 × 69`), enforced anti-leakage checks, and verified "
                "3-stage chronological gains (`R²: 0.8169 → 0.8447 → 0.8664`)."
            ),
            "Deliverables": "`src/integration.py`, `final_dataset.csv`, `integration_audit_report.json`",
        },
        {
            "Member": "Abdelrahman (عبد الرحمن)",
            "CRISP-DM Focus": "Phases 4–6: Modeling, Evaluation & Deployment",
            "Key Engineering & Findings": (
                "Evaluated 9 regression models with leak-free `ColumnTransformer` pipelines under 5-fold `TimeSeriesSplit`; "
                "tuned `ExtraTrees (Tuned)` (`CV RMSE = 0.4991`, `Test R² = 0.8858`, `RMSE = 0.4544`, `MAE = 0.2923`, "
                "`Rush Hour R² = 0.9042`, `76-hour Outage R² = 0.8515`)."
            ),
            "Deliverables": "`src/modeling.py`, `best_co_model.joblib`, `modeling_evaluation_report.json`, `app/app.py`",
        },
    ]
    st.dataframe(pd.DataFrame(team_rows), width="stretch", hide_index=True)

    # Key Figures Gallery
    st.markdown("#### Key Project Figures Gallery (`reports/figures/`)")
    if not figures:
        st.info("No PNG figures found in `reports/figures/`.")
        return

    phase_options = [
        "All Figures",
        "Sama Amr (Phase 2)",
        "Kareem Soliman (Phase 3)",
        "Ahmed Wael (Phase 3)",
        "Mahmoud Alkhateeb (Phase 3)",
        "Abdelrahman (Phase 4-5)",
    ]
    selected_owner = st.selectbox("Filter Gallery by Contributor / Phase", phase_options)

    filtered_figs: List[Path] = []
    for fig_path in figures:
        owner_tag, _ = FIGURE_METADATA.get(fig_path.name, ("Project Figure", fig_path.stem.replace("_", " ").title()))
        if selected_owner == "All Figures":
            filtered_figs.append(fig_path)
        elif selected_owner == "Abdelrahman (Phase 4-5)" and owner_tag.startswith("Abdelrahman"):
            filtered_figs.append(fig_path)
        elif owner_tag == selected_owner:
            filtered_figs.append(fig_path)

    st.caption(f"Showing {len(filtered_figs)} of {len(figures)} figures.")
    for idx in range(0, len(filtered_figs), 2):
        row_cols = st.columns(2)
        for offset in range(2):
            if idx + offset < len(filtered_figs):
                fig_path = filtered_figs[idx + offset]
                owner_tag, desc = FIGURE_METADATA.get(
                    fig_path.name, ("Project Figure", fig_path.stem.replace("_", " ").title())
                )
                with row_cols[offset]:
                    st.image(str(fig_path), caption=f"[{owner_tag}] {desc}", width="stretch")


# ---------------------------------------------------------------------------
# Main Application Entrypoint
# ---------------------------------------------------------------------------
def main() -> None:
    """Configure Streamlit page, load cached artifacts, and render 4 application tabs."""
    st.set_page_config(
        page_title="Rome Air Quality — CO(GT) Predictor",
        page_icon="🌫️",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.markdown(
        """
        <style>
            .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
            div[data-testid="stMetric"] {
                background-color: rgba(148, 163, 184, 0.10);
                border: 1px solid rgba(148, 163, 184, 0.28);
                padding: 10px 14px;
                border-radius: 10px;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.title("🌫️ Rome CO(GT) AI")
        st.caption("DEPI Graduation Project · CRISP-DM Deployment")
        st.markdown("---")
        st.markdown("**Production Pipeline**")
        st.markdown(
            "- Model: `ExtraTrees (Tuned)`\n"
            "- Features: `66` (65 numeric + 1 categorical)\n"
            "- Hold-Out Test R²: **`0.8858`**\n"
            "- Hold-Out RMSE: **`0.4544 mg/m³`**\n"
            "- Outage Fallback R²: **`0.8515`** (76 hrs)"
        )
        st.markdown("---")
        st.markdown("**CO(GT) Severity Thresholds**")
        st.markdown(
            "- 🟢 **Good**: `< 1.5 mg/m³`\n"
            "- 🟠 **Moderate**: `1.5 – 3.5 mg/m³`\n"
            "- 🔴 **High**: `>= 3.5 mg/m³`"
        )
        st.markdown("---")
        st.caption("Data: UCI Air Quality (Rome) + Open-Meteo ERA5 + Timeanddate.com")
        st.markdown("---")
        st.markdown("**Live Cloud Deployment**")
        st.markdown(f"[Open Streamlit Cloud App](https://air-pollution-level-prediction-bdvpx49zmaahuttwxnn2dh.streamlit.app/)")

    st.title("Rome Urban Air Pollution — Live CO(GT) Prediction System")
    st.caption(
        "Multi-source chemical sensor + meteorological inference platform (`ExtraTrees (Tuned)` · `7,674 × 69` integrated dataset)."
    )

    model = load_model()
    df = load_final_dataset()
    meta = load_training_metadata()
    comp_df = load_model_comparison()
    eval_report = load_eval_report()
    pred_df = load_test_predictions()
    figures = list_report_figures()

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "🎛️ Live CO(GT) Predictor",
            "📂 Batch CSV Prediction",
            "📊 Model & Evaluation Dashboard",
            "🧭 CRISP-DM Project Overview",
        ]
    )

    with tab1:
        render_live_predictor_tab(model, df, meta)
    with tab2:
        render_batch_tab(model, df, meta)
    with tab3:
        render_evaluation_tab(comp_df, eval_report, pred_df)
    with tab4:
        render_overview_tab(eval_report, figures)


if __name__ == "__main__":
    main()
