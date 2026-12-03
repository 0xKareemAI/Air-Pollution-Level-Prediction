"""
Mahmoud Alkhateeb's Data Integration & Feature Engineering Module for the Air Pollution Level Prediction project.

Inputs:
    data/processed/primary_cleaned.csv  (Sama Amr's cleaned hourly sensor dataset, 7,674 rows)
    data/processed/api_cleaned.csv      (Ahmed Wael's cleaned hourly Open-Meteo reanalysis, 9,384 rows)
    data/processed/scraped_cleaned.csv  (Kareem Soliman's cleaned daily Timeanddate weather, 355 days)

Outputs:
    data/final/final_dataset.csv
    data/final/integration_audit_report.json
    reports/figures/integration_match_audit.png
    reports/figures/temporal_co_patterns.png
    reports/figures/engineered_features_correlation.png
    reports/figures/integration_benchmark_comparison.png

Run from the project root:
    python -m src.integration
"""

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

# Project Paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
FINAL_DIR = PROJECT_ROOT / "data" / "final"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"

PRIMARY_PATH = PROCESSED_DIR / "primary_cleaned.csv"
API_PATH = PROCESSED_DIR / "api_cleaned.csv"
SCRAPED_PATH = PROCESSED_DIR / "scraped_cleaned.csv"

FINAL_DATASET_PATH = FINAL_DIR / "final_dataset.csv"
AUDIT_REPORT_PATH = FINAL_DIR / "integration_audit_report.json"

TARGET = "CO(GT)"

PRIMARY_SENSOR_FEATURES = [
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
]

SCRAPED_COLUMN_RENAME_MAP = {
    "temp_mean_c": "daily_temp_mean_c",
    "temp_min_c": "daily_temp_min_c",
    "temp_max_c": "daily_temp_max_c",
    "humidity_pct": "daily_humidity_pct",
    "pressure_mbar": "daily_pressure_mbar",
    "wind_speed_kmh": "daily_wind_speed_kmh",
    "wind_speed_max_kmh": "daily_wind_speed_max_kmh",
    "precipitation_indicator": "daily_precipitation_indicator",
    "dominant_weather": "daily_dominant_weather",
}


# =====================================================================
# 1. Source Loading & Key Standardization
# =====================================================================

def load_cleaned_sources(
    primary_path: Path = PRIMARY_PATH,
    api_path: Path = API_PATH,
    scraped_path: Path = SCRAPED_PATH,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Load the three cleaned datasets and standardize join keys.

    Ensures `datetime` (%Y-%m-%d %H:%M:%S) and `date` (%Y-%m-%d) are clean strings
    and verifies key uniqueness on the right-hand tables prior to Left Joins.
    """
    for p in (primary_path, api_path, scraped_path):
        if not p.exists():
            raise FileNotFoundError(f"Required processed dataset not found: {p}")

    primary_df = pd.read_csv(primary_path)
    api_df = pd.read_csv(api_path)
    scraped_df = pd.read_csv(scraped_path)

    primary_df["datetime"] = pd.to_datetime(primary_df["datetime"]).dt.strftime("%Y-%m-%d %H:%M:%S")
    api_df["datetime"] = pd.to_datetime(api_df["datetime"]).dt.strftime("%Y-%m-%d %H:%M:%S")
    scraped_df["date"] = pd.to_datetime(scraped_df["date"]).dt.strftime("%Y-%m-%d")

    if primary_df["datetime"].duplicated().any():
        raise ValueError("Duplicate timestamps found in primary_cleaned.csv.")
    if api_df["datetime"].duplicated().any():
        raise ValueError("Duplicate timestamps found in api_cleaned.csv.")
    if scraped_df["date"].duplicated().any():
        raise ValueError("Duplicate dates found in scraped_cleaned.csv.")

    logger.info(
        "Loaded sources — Primary: %s, API: %s, Scraped: %s",
        primary_df.shape, api_df.shape, scraped_df.shape,
    )
    return primary_df, api_df, scraped_df


# =====================================================================
# 2. Pre-Join Exogenous Feature Engineering
# =====================================================================

def engineer_api_temporal_features(api_df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute causal past-only rolling/lag weather features and wind vectors on
    the continuous 1-hour API grid BEFORE joining onto primary_cleaned.csv.

    Computing rolling windows here avoids shifting across the 187 missing-target
    time gaps present in primary_cleaned.csv.
    """
    df = api_df.copy()
    df["_dt"] = pd.to_datetime(df["datetime"])
    df = df.sort_values("_dt").reset_index(drop=True)

    # Verify strict 1-hour spacing on the API grid
    diffs = df["_dt"].diff().dropna()
    if not (diffs == pd.Timedelta(hours=1)).all():
        raise ValueError("API grid is not strictly continuous at 1-hour intervals.")

    # Causal past-only rolling windows & lags (exogenous weather only)
    df["wind_speed_10m_rolling_6h"] = df["wind_speed_10m"].rolling(6, min_periods=1).mean().round(2)
    df["wind_speed_10m_rolling_24h"] = df["wind_speed_10m"].rolling(24, min_periods=1).mean().round(2)
    df["precipitation_sum_6h"] = df["precipitation"].rolling(6, min_periods=1).sum().round(2)
    df["precipitation_sum_24h"] = df["precipitation"].rolling(24, min_periods=1).sum().round(2)
    df["surface_pressure_change_3h"] = (df["surface_pressure"] - df["surface_pressure"].shift(3)).round(2)
    df["surface_pressure_rolling_24h"] = df["surface_pressure"].rolling(24, min_periods=1).mean().round(2)
    df["temperature_2m_diff_1h"] = (df["temperature_2m"] - df["temperature_2m"].shift(1)).round(2)
    df["temperature_2m_rolling_24h"] = df["temperature_2m"].rolling(24, min_periods=1).mean().round(2)

    # Cyclical wind direction + meteorological u/v wind vector components
    wind_rad = np.deg2rad(df["wind_direction_10m"])
    df["wind_dir_sin"] = np.sin(wind_rad).round(4)
    df["wind_dir_cos"] = np.cos(wind_rad).round(4)
    df["wind_u"] = (-df["wind_speed_10m"] * df["wind_dir_sin"]).round(2)
    df["wind_v"] = (-df["wind_speed_10m"] * df["wind_dir_cos"]).round(2)

    # Drop redundant `rain` column (liquid precipitation depth is captured by `precipitation`)
    df = df.drop(columns=["_dt", "rain"], errors="ignore")
    return df


def prepare_scraped_daily_features(scraped_df: pd.DataFrame) -> pd.DataFrame:
    """
    Select modeling features from scraped_cleaned.csv, exclude provenance prose
    columns, apply `daily_` prefixes, and compute daily diurnal temperature range.
    """
    keep_cols = ["date"] + list(SCRAPED_COLUMN_RENAME_MAP.keys())
    df = scraped_df[keep_cols].rename(columns=SCRAPED_COLUMN_RENAME_MAP).copy()
    df["daily_temp_range_c"] = (df["daily_temp_max_c"] - df["daily_temp_min_c"]).round(2)
    return df


# =====================================================================
# 3. Multi-Source Left Joins & Audit
# =====================================================================

def integrate_sources(
    primary_df: pd.DataFrame,
    api_feat_df: pd.DataFrame,
    scraped_feat_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Drop NMHC(GT) (88.40% missing) and redundant raw Date/Time strings, then execute:
      Stage 1: Left Join Primary + API on `datetime` (1:1).
      Stage 2: Left Join Stage-1 + Scraped on `date` (N:1).
    """
    base = primary_df.copy()
    initial_rows = len(base)

    # Drop NMHC(GT) per Sama Amr's missingness audit (88.40% missing) and raw string Date/Time
    cols_to_drop = [c for c in ["NMHC(GT)", "Date", "Time"] if c in base.columns]
    base = base.drop(columns=cols_to_drop)

    # Stage 1: Hourly Left Join on `datetime`
    stage1 = base.merge(api_feat_df, on="datetime", how="left", validate="one_to_one")
    api_unmatched = int(stage1["temperature_2m"].isna().sum())
    api_match_rate = round(((len(stage1) - api_unmatched) / len(stage1)) * 100, 2)

    # Stage 2: Extract `date` from `datetime` and execute Daily Left Join on `date`
    stage1["date"] = pd.to_datetime(stage1["datetime"]).dt.strftime("%Y-%m-%d")
    stage2 = stage1.merge(scraped_feat_df, on="date", how="left", validate="many_to_one")
    scraped_unmatched = int(stage2["daily_temp_mean_c"].isna().sum())
    scraped_match_rate = round(((len(stage2) - scraped_unmatched) / len(stage2)) * 100, 2)

    join_audit = {
        "primary_rows_input": initial_rows,
        "rows_after_hourly_api_join": len(stage1),
        "rows_after_daily_scraped_join": len(stage2),
        "row_multiplication_occurred": len(stage2) != initial_rows,
        "dropped_columns": cols_to_drop,
        "hourly_api_matched_rows": int(len(stage1) - api_unmatched),
        "hourly_api_unmatched_rows": api_unmatched,
        "hourly_api_match_rate_pct": api_match_rate,
        "daily_scraped_matched_rows": int(len(stage2) - scraped_unmatched),
        "daily_scraped_unmatched_rows": scraped_unmatched,
        "daily_scraped_match_rate_pct": scraped_match_rate,
    }
    logger.info(
        "Joins complete — Rows: %d | API match: %.2f%% | Scraped match: %.2f%%",
        len(stage2), api_match_rate, scraped_match_rate,
    )
    return stage2, join_audit


# =====================================================================
# 4. Cross-Source Fusion & Temporal Feature Engineering
# =====================================================================

def _map_season(month: int) -> int:
    """Map month (1-12) to meteorological season: 1=Winter, 2=Spring, 3=Summer, 4=Autumn."""
    if month in (12, 1, 2):
        return 1
    if month in (3, 4, 5):
        return 2
    if month in (6, 7, 8):
        return 3
    return 4


def engineer_integrated_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create cross-source fused features, microclimate gradients, and cyclical
    calendar encodings without touching or deriving anything from TARGET CO(GT).
    """
    out = df.copy()

    # Cross-source fusion & outage indicator
    out["sensor_board_outage_flag"] = out["T"].isna().astype(int)
    out["T_fused"] = out["T"].fillna(out["temperature_2m"]).round(2)
    out["RH_fused"] = out["RH"].fillna(out["relative_humidity_2m"]).round(2)
    out["temp_gradient"] = (out["T"] - out["temperature_2m"]).round(2)
    out["humidity_gradient"] = (out["RH"] - out["relative_humidity_2m"]).round(2)
    out["dew_point_spread"] = (out["temperature_2m"] - out["dew_point_2m"]).round(2)
    out["stagnation_index"] = (out["surface_pressure"] / (out["wind_speed_10m"] + 1.0)).round(2)
    out["is_raining"] = (out["precipitation"] > 0).astype(int)

    # Calendar & cyclical time features from `datetime`
    dt = pd.to_datetime(out["datetime"])
    out["year"] = dt.dt.year
    out["month"] = dt.dt.month
    out["day"] = dt.dt.day
    out["hour"] = dt.dt.hour
    out["day_of_week"] = dt.dt.dayofweek
    out["is_weekend"] = (out["day_of_week"] >= 5).astype(int)
    out["is_rush_hour"] = out["hour"].isin([7, 8, 9, 17, 18, 19, 20]).astype(int)
    out["season"] = out["month"].apply(_map_season)

    out["hour_sin"] = np.sin(2 * np.pi * out["hour"] / 24.0).round(4)
    out["hour_cos"] = np.cos(2 * np.pi * out["hour"] / 24.0).round(4)
    out["dow_sin"] = np.sin(2 * np.pi * out["day_of_week"] / 7.0).round(4)
    out["dow_cos"] = np.cos(2 * np.pi * out["day_of_week"] / 7.0).round(4)
    out["month_sin"] = np.sin(2 * np.pi * out["month"] / 12.0).round(4)
    out["month_cos"] = np.cos(2 * np.pi * out["month"] / 12.0).round(4)

    # Chronological ordering with `datetime` and `date` first, followed by TARGET
    out = out.sort_values("datetime").reset_index(drop=True)
    lead_cols = ["datetime", "date", TARGET]
    other_cols = [c for c in out.columns if c not in lead_cols]
    out = out[lead_cols + other_cols]
    return out


# =====================================================================
# 5. Final Validation & Anti-Leakage Checks
# =====================================================================

def validate_final_dataset(
    final_df: pd.DataFrame,
    expected_rows: int,
    api_cols: List[str],
    scraped_cols: List[str],
) -> Dict[str, Any]:
    """
    Enforce structural, temporal, missingness, and anti-leakage assertions
    on the final integrated dataset before handing off to modeling.
    """
    dt_series = pd.to_datetime(final_df["datetime"])

    assert len(final_df) == expected_rows, f"Row count mismatch: {len(final_df)} != {expected_rows}"
    assert int(final_df["datetime"].duplicated().sum()) == 0, "Duplicate datetime rows detected!"
    assert dt_series.is_monotonic_increasing, "Dataset is not sorted chronologically!"
    assert int(final_df[TARGET].isna().sum()) == 0, "Missing values found in target CO(GT)!"
    assert "NMHC(GT)" not in final_df.columns, "NMHC(GT) should have been dropped!"

    zero_null_required = (
        ["datetime", "date", TARGET, "T_fused", "RH_fused", "sensor_board_outage_flag",
         "dew_point_spread", "stagnation_index", "is_raining", "hour", "hour_sin", "hour_cos",
         "dow_sin", "dow_cos", "month_sin", "month_cos", "is_rush_hour", "is_weekend", "season"]
        + [c for c in api_cols if c != "datetime"]
        + [c for c in scraped_cols if c != "date"]
    )
    for col in zero_null_required:
        null_cnt = int(final_df[col].isna().sum())
        assert null_cnt == 0, f"Unexpected nulls ({null_cnt}) in column {col}"

    # Anti-leakage check: no engineered column may derive from CO(GT)
    suspicious = [
        c for c in final_df.columns
        if c not in (TARGET, "PT08.S1(CO)") and ("co(gt)" in c.lower() or "target" in c.lower())
    ]
    assert not suspicious, f"Potential target-leakage columns detected: {suspicious}"

    missing_summary = {
        col: int(final_df[col].isna().sum())
        for col in final_df.columns
        if final_df[col].isna().sum() > 0
    }

    report = {
        "final_shape": list(final_df.shape),
        "datetime_min": str(final_df["datetime"].min()),
        "datetime_max": str(final_df["datetime"].max()),
        "is_chronological": bool(dt_series.is_monotonic_increasing),
        "duplicate_datetime_rows": 0,
        "target_missing_count": 0,
        "nmhc_dropped": True,
        "merge_induced_nulls": 0,
        "leakage_columns_detected": [],
        "retained_sensor_nulls_for_train_imputation": missing_summary,
    }
    logger.info("Validation passed — Final shape: %s | Retained sensor nulls: %d cols",
                final_df.shape, len(missing_summary))
    return report


# =====================================================================
# 6. Three-Stage Chronological Benchmark
# =====================================================================

def benchmark_integration_value(
    final_df: pd.DataFrame,
    api_feat_cols: List[str],
) -> Dict[str, Any]:
    """
    Evaluate 3 feature stages on a strict chronological 80/20 split using a
    leak-free sklearn Pipeline (median imputation fit on train split only).
    """
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.impute import SimpleImputer
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    from sklearn.pipeline import Pipeline

    split_idx = int(len(final_df) * 0.8)
    train_df = final_df.iloc[:split_idx]
    test_df = final_df.iloc[split_idx:]
    y_train, y_test = train_df[TARGET], test_df[TARGET]

    stage1_cols = [c for c in PRIMARY_SENSOR_FEATURES if c in final_df.columns]
    raw_api_base = [
        c for c in [
            "temperature_2m", "relative_humidity_2m", "dew_point_2m",
            "apparent_temperature", "precipitation", "surface_pressure",
            "wind_speed_10m", "wind_direction_10m", "wind_gusts_10m",
            "cloud_cover", "weather_code",
        ]
        if c in final_df.columns
    ]
    stage2_cols = stage1_cols + raw_api_base

    exclude_cols = {"datetime", "date", TARGET, "daily_dominant_weather"}
    stage3_cols = [
        c for c in final_df.select_dtypes(include=[np.number]).columns
        if c not in exclude_cols
    ]

    stages = {
        "Stage 1: Primary Sensors Only": stage1_cols,
        "Stage 2: Primary + Hourly API": stage2_cols,
        "Stage 3: Final Integrated & Engineered": stage3_cols,
    }

    metrics = {}
    final_importances = {}
    for label, cols in stages.items():
        pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("rf", RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)),
        ])
        pipe.fit(train_df[cols], y_train)
        preds = pipe.predict(test_df[cols])
        metrics[label] = {
            "num_features": len(cols),
            "r2": round(float(r2_score(y_test, preds)), 4),
            "rmse": round(float(np.sqrt(mean_squared_error(y_test, preds))), 4),
            "mae": round(float(mean_absolute_error(y_test, preds)), 4),
        }
        if label.startswith("Stage 3"):
            imp = pd.Series(pipe.named_steps["rf"].feature_importances_, index=cols)
            final_importances = imp.sort_values(ascending=False).round(5).to_dict()

    # Correlations of engineered features (non-raw-sensor) with TARGET
    engineered_only = [
        c for c in stage3_cols
        if c not in stage1_cols and c in final_df.columns
    ]
    eng_corr = (
        final_df[[TARGET] + engineered_only]
        .corr()[TARGET]
        .drop(TARGET)
        .dropna()
        .sort_values()
        .round(4)
        .to_dict()
    )

    return {
        "chronological_split_train_rows": len(train_df),
        "chronological_split_test_rows": len(test_df),
        "stages": metrics,
        "engineered_correlations_with_target": eng_corr,
        "top_feature_importances": dict(list(final_importances.items())[:15]),
    }


# =====================================================================
# 7. Visualizations
# =====================================================================

def make_integration_plots(
    final_df: pd.DataFrame,
    primary_df: pd.DataFrame,
    join_audit: Dict[str, Any],
    benchmark_results: Dict[str, Any],
    output_dir: Path = FIGURES_DIR,
) -> None:
    """Save 4 diagnostic figures documenting joins, temporal patterns, correlations, and benchmark."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    output_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    # 1. Integration Match Rate & Missingness Audit
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    match_df = pd.DataFrame({
        "Source": ["Primary Base", "Hourly API\n(key: datetime)", "Daily Scraped\n(key: date)"],
        "Match Rate (%)": [
            100.0,
            join_audit["hourly_api_match_rate_pct"],
            join_audit["daily_scraped_match_rate_pct"],
        ],
    })
    sns.barplot(
        data=match_df, x="Source", y="Match Rate (%)", hue="Source",
        palette=["#4c72b0", "#55a868", "#dd8452"], ax=axes[0], legend=False,
    )
    axes[0].set_ylim(0, 112)
    axes[0].set_title("Multi-Source Left Join Coverage (7,674 Rows Preserved)", fontweight="bold")
    for idx, val in enumerate(match_df["Match Rate (%)"]):
        axes[0].text(idx, val + 2, f"{val:.1f}%", ha="center", fontweight="bold")

    # Missingness before vs after for key columns
    cols_check = ["NMHC(GT)", "T", "RH", "NO2(GT)", "PT08.S1(CO)"]
    before_pct = [round(primary_df[c].isna().mean() * 100, 2) for c in cols_check]
    after_pct = [
        0.0 if c == "NMHC(GT)" else (
            round(final_df["T_fused"].isna().mean() * 100, 2) if c == "T" else (
                round(final_df["RH_fused"].isna().mean() * 100, 2) if c == "RH"
                else round(final_df[c].isna().mean() * 100, 2)
            )
        )
        for c in cols_check
    ]
    labels = ["NMHC(GT)\n(Dropped)", "T -> T_fused\n(API Imputed)", "RH -> RH_fused\n(API Imputed)",
              "NO2(GT)\n(Train-Impute)", "PT08.S1\n(Train-Impute)"]
    x_pos = np.arange(len(labels))
    width = 0.36
    axes[1].bar(x_pos - width / 2, before_pct, width, label="Before Integration", color="#c44e52")
    axes[1].bar(x_pos + width / 2, after_pct, width, label="After Integration", color="#55a868")
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(labels, fontsize=9)
    axes[1].set_ylabel("Missing Values (%)")
    axes[1].set_title("Missingness Resolution & Governance", fontweight="bold")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(output_dir / "integration_match_audit.png", dpi=150)
    plt.close(fig)

    # 2. Temporal CO(GT) Patterns (Hour of Day & Day of Week)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    hourly_co = final_df.groupby("hour")[TARGET].agg(["mean", "std"]).reset_index()
    axes[0].plot(hourly_co["hour"], hourly_co["mean"], marker="o", color="#2b5c8f", lw=2)
    axes[0].fill_between(
        hourly_co["hour"],
        np.maximum(0, hourly_co["mean"] - hourly_co["std"]),
        hourly_co["mean"] + hourly_co["std"],
        alpha=0.18, color="#2b5c8f",
    )
    axes[0].axvspan(7, 9, color="#dd8452", alpha=0.18, label="Morning Rush (7–9h)")
    axes[0].axvspan(17, 20, color="#c44e52", alpha=0.15, label="Evening Rush (17–20h)")
    axes[0].set_xticks(range(0, 24, 2))
    axes[0].set_title("Diurnal CO(GT) Cycle by Hour of Day", fontweight="bold")
    axes[0].set_xlabel("Hour of Day (Europe/Rome)")
    axes[0].set_ylabel("Mean CO(GT) (mg/m³)")
    axes[0].legend()

    dow_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    dow_co = final_df.groupby("day_of_week")[TARGET].mean().reset_index()
    dow_co["day_name"] = dow_co["day_of_week"].map(lambda d: dow_names[d])
    dow_co["period"] = dow_co["day_of_week"].map(lambda d: "Weekend" if d >= 5 else "Weekday")
    sns.barplot(
        data=dow_co, x="day_name", y=TARGET, hue="period",
        palette={"Weekday": "#4c72b0", "Weekend": "#55a868"}, ax=axes[1],
    )
    axes[1].set_title("Weekly CO(GT) Profile: Weekday Traffic vs. Weekend", fontweight="bold")
    axes[1].set_xlabel("Day of Week")
    axes[1].set_ylabel("Mean CO(GT) (mg/m³)")

    fig.tight_layout()
    fig.savefig(output_dir / "temporal_co_patterns.png", dpi=150)
    plt.close(fig)

    # 3. Correlation of Engineered & Exogenous Features with Target CO(GT)
    corr_dict = benchmark_results["engineered_correlations_with_target"]
    corr_s = pd.Series(corr_dict)
    top_corr = pd.concat([corr_s.head(8), corr_s.tail(8)]).drop_duplicates().sort_values()

    fig, ax = plt.subplots(figsize=(10, 6))
    bar_colors = ["#c44e52" if v < 0 else "#2b5c8f" for v in top_corr.values]
    ax.barh(top_corr.index, top_corr.values, color=bar_colors, alpha=0.88)
    ax.axvline(0, color="grey", lw=0.9, ls="--")
    ax.set_title("Top Engineered & Exogenous Feature Correlations with CO(GT)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Pearson Correlation Coefficient (r)")
    fig.tight_layout()
    fig.savefig(output_dir / "engineered_features_correlation.png", dpi=150)
    plt.close(fig)

    # 4. 3-Stage Integration Benchmark Comparison
    stages_data = benchmark_results["stages"]
    bench_df = pd.DataFrame([
        {"Stage": k.replace(": ", ":\n"), "R2": v["r2"], "RMSE": v["rmse"]}
        for k, v in stages_data.items()
    ])

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.barplot(
        data=bench_df, x="Stage", y="R2", hue="Stage",
        palette=["#8c8c8c", "#4c72b0", "#55a868"], ax=axes[0], legend=False,
    )
    axes[0].set_ylim(0.75, max(bench_df["R2"]) + 0.04)
    axes[0].set_title("Chronological Test R² Across Integration Stages", fontweight="bold")
    axes[0].set_ylabel("Test R² Score (Higher is Better)")
    for idx, val in enumerate(bench_df["R2"]):
        axes[0].text(idx, val + 0.004, f"{val:.4f}", ha="center", fontweight="bold")

    sns.barplot(
        data=bench_df, x="Stage", y="RMSE", hue="Stage",
        palette=["#8c8c8c", "#4c72b0", "#55a868"], ax=axes[1], legend=False,
    )
    axes[1].set_ylim(0, max(bench_df["RMSE"]) + 0.1)
    axes[1].set_title("Chronological Test RMSE Across Integration Stages", fontweight="bold")
    axes[1].set_ylabel("Test RMSE in mg/m³ (Lower is Better)")
    for idx, val in enumerate(bench_df["RMSE"]):
        axes[1].text(idx, val + 0.015, f"{val:.4f}", ha="center", fontweight="bold")

    fig.tight_layout()
    fig.savefig(output_dir / "integration_benchmark_comparison.png", dpi=150)
    plt.close(fig)

    logger.info("Integration figures saved to %s", output_dir)


# =====================================================================
# 8. End-to-End Pipeline Execution
# =====================================================================

def run_pipeline() -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Execute Mahmoud Alkhateeb's full multi-source integration and feature engineering pipeline."""
    FINAL_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 75)
    print("AIR POLLUTION PREDICTION PROJECT — MULTI-SOURCE DATA INTEGRATION")
    print("Module Owner: Mahmoud Alkhateeb (الخطيب)")
    print("=" * 75)

    # 1. Load cleaned sources
    primary_df, api_df, scraped_df = load_cleaned_sources()

    # 2. Pre-join exogenous temporal engineering on gap-free API & daily scraped prep
    api_feat_df = engineer_api_temporal_features(api_df)
    scraped_feat_df = prepare_scraped_daily_features(scraped_df)

    # 3. Two-stage Left Join
    merged_df, join_audit = integrate_sources(primary_df, api_feat_df, scraped_feat_df)

    # 4. Cross-source fusion & cyclical/calendar engineering
    final_df = engineer_integrated_features(merged_df)

    # 5. Validate final dataset (assertions + anti-leakage)
    validation_report = validate_final_dataset(
        final_df,
        expected_rows=len(primary_df),
        api_cols=list(api_feat_df.columns),
        scraped_cols=list(scraped_feat_df.columns),
    )

    # 6. Chronological 3-stage benchmark
    benchmark_results = benchmark_integration_value(final_df, list(api_feat_df.columns))

    # 7. Save final dataset and audit JSON
    final_df.to_csv(FINAL_DATASET_PATH, index=False)
    full_audit = {
        "join_audit": join_audit,
        "validation_report": validation_report,
        "benchmark_results": benchmark_results,
    }
    with open(AUDIT_REPORT_PATH, "w", encoding="utf-8") as fp:
        json.dump(full_audit, fp, indent=2)

    # 8. Generate visual diagnostics
    make_integration_plots(final_df, primary_df, join_audit, benchmark_results, FIGURES_DIR)

    print(f"\n[1] Primary rows input: {join_audit['primary_rows_input']}")
    print(f"[2] Stage 1 Left Join (datetime) match rate: {join_audit['hourly_api_match_rate_pct']:.2f}%")
    print(f"[3] Stage 2 Left Join (date) match rate:     {join_audit['daily_scraped_match_rate_pct']:.2f}%")
    print(f"[4] Final dataset saved to: {FINAL_DATASET_PATH} (Shape: {final_df.shape})")
    print(f"[5] Audit report saved to:  {AUDIT_REPORT_PATH}")
    print("\n[6] 3-Stage Chronological Benchmark (Train-only Imputation):")
    for stage, vals in benchmark_results["stages"].items():
        print(f"    - {stage}: R2={vals['r2']:.4f}, RMSE={vals['rmse']:.4f}, MAE={vals['mae']:.4f} ({vals['num_features']} features)")
    print("=" * 75)

    return final_df, full_audit


if __name__ == "__main__":
    run_pipeline()
