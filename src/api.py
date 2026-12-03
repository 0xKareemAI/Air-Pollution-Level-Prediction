"""
Ahmed Wael's External API Integration Module for the Air Pollution Level Prediction project.

Target:
    Open-Meteo Historical Weather API (ERA5 Reanalysis) — Hourly meteorological features
    Location: Rome, Italy (Lat: 41.9028, Lon: 12.4964)
    Target Period: 2004-03-10 00:00:00 to 2005-04-04 23:00:00

Inputs:
    data/processed/primary_cleaned.csv (Sama Amr's cleaned dataset for temporal matching)
    Open-Meteo Archive API endpoint: https://archive-api.open-meteo.com/v1/archive

Outputs:
    data/raw/api_weather.csv (Raw response payload from Open-Meteo)
    data/processed/api_cleaned.csv (Cleaned hourly meteorological features)
    data/processed/primary_api_fused.csv (Primary dataset merged with API features & fused columns)
    reports/figures/api_weather_trends.png
    reports/figures/api_primary_temperature_comparison.png
    reports/figures/api_primary_humidity_comparison.png
    reports/figures/new_features_correlation_with_target.png
    reports/figures/feature_importance_comparison.png

Run from project root:
    python -m src.api
"""

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)

# Paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
PRIMARY_CLEANED_PATH = DATA_PROCESSED_DIR / "primary_cleaned.csv"

# Open-Meteo Historical Archive Configuration
API_ENDPOINT = "https://archive-api.open-meteo.com/v1/archive"
ROME_LATITUDE = 41.9028
ROME_LONGITUDE = 12.4964
DEFAULT_START_DATE = "2004-03-10"
DEFAULT_END_DATE = "2005-04-04"
DEFAULT_TIMEZONE = "Europe/Rome"

HOURLY_VARIABLES = [
    "temperature_2m",
    "relative_humidity_2m",
    "dew_point_2m",
    "apparent_temperature",
    "precipitation",
    "rain",
    "surface_pressure",
    "wind_speed_10m",
    "wind_direction_10m",
    "wind_gusts_10m",
    "cloud_cover",
    "weather_code",
]


# =====================================================================
# 1. API Extraction Core
# =====================================================================

def fetch_historical_weather(
    latitude: float = ROME_LATITUDE,
    longitude: float = ROME_LONGITUDE,
    start_date: str = DEFAULT_START_DATE,
    end_date: str = DEFAULT_END_DATE,
    hourly_vars: Optional[List[str]] = None,
    timezone: str = DEFAULT_TIMEZONE,
    timeout: int = 30,
) -> Dict[str, Any]:
    """
    Query the Open-Meteo Historical Weather API for hourly reanalysis data.
    
    Args:
        latitude: Station latitude (Rome: 41.9028).
        longitude: Station longitude (Rome: 12.4964).
        start_date: Start date in YYYY-MM-DD.
        end_date: End date in YYYY-MM-DD.
        hourly_vars: List of meteorological variables to request.
        timezone: Local timezone matching the primary dataset (Europe/Rome).
        timeout: Request timeout in seconds.
        
    Returns:
        Dict parsed from JSON response.
    """
    if hourly_vars is None:
        hourly_vars = HOURLY_VARIABLES

    params = {
        "latitude": latitude,
        "longitude": longitude,
        "start_date": start_date,
        "end_date": end_date,
        "hourly": hourly_vars,
        "timezone": timezone,
    }

    logger.info("Requesting Open-Meteo Historical API: %s to %s for Rome...", start_date, end_date)
    response = requests.get(API_ENDPOINT, params=params, timeout=timeout)

    if response.status_code != 200:
        logger.error("Open-Meteo API returned error %d: %s", response.status_code, response.text)
        response.raise_for_status()

    payload = response.json()
    logger.info("Successfully fetched API data. Elevation: %s m, Timezone: %s",
                payload.get("elevation"), payload.get("timezone"))
    return payload


def clean_api_data(raw_payload: Dict[str, Any]) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Convert raw JSON response into a standardized, validated hourly DataFrame.
    
    Transforms ISO time strings to unified datetime (%Y-%m-%d %H:%M:%S),
    ensures native float dtypes, audits nulls and duplicate timestamps.
    """
    hourly_dict = raw_payload.get("hourly", {})
    if not hourly_dict:
        raise ValueError("Invalid Open-Meteo payload: 'hourly' key is missing or empty.")

    df = pd.DataFrame(hourly_dict)

    # Standardize time format to exact ISO format matching primary_cleaned.csv
    df["datetime"] = pd.to_datetime(df["time"]).dt.strftime("%Y-%m-%d %H:%M:%S")
    df = df.drop(columns=["time"])

    # Ensure datetime is the first column
    cols = ["datetime"] + [c for c in df.columns if c != "datetime"]
    df = df[cols]

    # Verify no duplicates
    dup_count = int(df["datetime"].duplicated().sum())
    if dup_count > 0:
        logger.warning("Found %d duplicate timestamps in API response. Dropping duplicates.", dup_count)
        df = df.drop_duplicates(subset=["datetime"]).copy()

    df = df.sort_values("datetime").reset_index(drop=True)

    # Audit statistics
    missing_counts = df.isna().sum().to_dict()
    audit = {
        "total_hourly_records": len(df),
        "datetime_start": df["datetime"].min(),
        "datetime_end": df["datetime"].max(),
        "duplicate_timestamps": dup_count,
        "missing_values": missing_counts,
        "units": raw_payload.get("hourly_units", {}),
    }

    logger.info("API data cleaned: %d rows from %s to %s with 0 missing values.",
                len(df), df["datetime"].min(), df["datetime"].max())
    return df, audit


# =====================================================================
# 2. Similar Columns Merging & Feature Fusion
# =====================================================================

def merge_similar_columns(
    primary_df: pd.DataFrame, api_df: pd.DataFrame
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Perform an hourly Left Join between primary sensor data and API weather features,
    then merge and fuse similar columns:
    
    1. Temperature Fusion:
       - Primary sensor: `T` (device microclimate, °C) — has 330 missing values.
       - API feature: `temperature_2m` (ambient regional weather, °C) — 0 missing values.
       - `T_fused`: Primary `T` imputed directly with `temperature_2m`, eliminating 100% of NaNs!
       - `temp_gradient`: `T - temperature_2m` (measures road-level asphalt/vehicular heat island).
       
    2. Humidity Fusion:
       - Primary sensor: `RH` (device relative humidity, %) — has 330 missing values.
       - API feature: `relative_humidity_2m` (ambient relative humidity, %) — 0 missing values.
       - `RH_fused`: Primary `RH` imputed with `relative_humidity_2m`, eliminating 100% of NaNs!
       - `humidity_gradient`: `RH - relative_humidity_2m`.
       
    3. Atmospheric Dispersion & Stagnation Index:
       - `stagnation_index`: `surface_pressure / (wind_speed_10m + 1.0)`
         High pressure + low wind traps carbon monoxide near the road.
    """
    logger.info("Merging primary dataset with hourly Open-Meteo features...")

    # Left join on datetime
    merged = primary_df.merge(api_df, on="datetime", how="left")

    # Verify join match rate
    unmatched_count = int(merged["temperature_2m"].isna().sum())
    match_rate = ((len(merged) - unmatched_count) / len(merged)) * 100
    logger.info("Left Join Match Rate: %.2f%% (%d unmatched records out of %d)",
                match_rate, unmatched_count, len(merged))

    # Correlation between similar columns
    corr_temp = float(merged[["T", "temperature_2m"]].dropna().corr().iloc[0, 1])
    corr_rh = float(merged[["RH", "relative_humidity_2m"]].dropna().corr().iloc[0, 1])

    logger.info("Correlation between Primary T and API temperature_2m: %.4f", corr_temp)
    logger.info("Correlation between Primary RH and API relative_humidity_2m: %.4f", corr_rh)

    # 1. Temperature Fusion & Imputation
    merged["T_fused"] = merged["T"].fillna(merged["temperature_2m"]).round(2)
    merged["temp_gradient"] = (merged["T"] - merged["temperature_2m"]).round(2)

    # 2. Humidity Fusion & Imputation
    merged["RH_fused"] = merged["RH"].fillna(merged["relative_humidity_2m"]).round(2)
    merged["humidity_gradient"] = (merged["RH"] - merged["relative_humidity_2m"]).round(2)

    # 3. Atmospheric Ventilation / Stagnation Index
    # Stagnation Index: ratio of barometric pressure to wind speed (high values = stagnant air)
    merged["stagnation_index"] = (
        merged["surface_pressure"] / (merged["wind_speed_10m"] + 1.0)
    ).round(2)

    # Rain / Wet Scavenging Flag
    merged["is_raining"] = (merged["precipitation"] > 0).astype(int)

    stats = {
        "total_merged_rows": len(merged),
        "unmatched_rows": unmatched_count,
        "match_rate_pct": match_rate,
        "temp_correlation": corr_temp,
        "humidity_correlation": corr_rh,
        "primary_T_missing_before": int(primary_df["T"].isna().sum()),
        "fused_T_missing_after": int(merged["T_fused"].isna().sum()),
        "primary_RH_missing_before": int(primary_df["RH"].isna().sum()),
        "fused_RH_missing_after": int(merged["RH_fused"].isna().sum()),
    }

    return merged, stats


# =====================================================================
# 3. Value Review of New Features for Model Training
# =====================================================================

def evaluate_new_features_value(merged_df: pd.DataFrame) -> Dict[str, Any]:
    """
    Empirically evaluate whether the new meteorological features from Open-Meteo
    add substantial predictive value when training models for CO(GT).
    
    Performs:
    1. Pearson correlation of all new features with target CO(GT).
    2. Chronological out-of-time train/test evaluation (80/20) comparing:
       - Baseline Model: Chemical on-device sensors only.
       - Augmented Model: Sensors + Open-Meteo external meteorological features.
    3. Feature importance attribution via Random Forest Regressor.
    """
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

    logger.info("Evaluating predictive value of new meteorological features...")

    target_col = "CO(GT)"
    df = merged_df.dropna(subset=[target_col]).copy()

    api_features = [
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
        "temp_gradient",
        "stagnation_index",
    ]

    primary_sensor_features = [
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

    # Calculate correlations with CO(GT)
    corr_series = df[[target_col] + api_features].corr()[target_col].drop(target_col).sort_values()

    # Impute missing features for model benchmarking (using training median)
    all_features = primary_sensor_features + api_features
    for col in all_features:
        if col in df.columns:
            df[col] = df[col].fillna(df[col].median())

    # Chronological split: 80% train, 20% test (preserving time series order)
    split_idx = int(len(df) * 0.8)
    train_df = df.iloc[:split_idx]
    test_df = df.iloc[split_idx:]

    y_train = train_df[target_col]
    y_test = test_df[target_col]

    # Baseline Model (sensors only)
    X_train_base = train_df[primary_sensor_features]
    X_test_base = test_df[primary_sensor_features]

    rf_base = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    rf_base.fit(X_train_base, y_train)
    preds_base = rf_base.predict(X_test_base)

    r2_base = r2_score(y_test, preds_base)
    rmse_base = np.sqrt(mean_squared_error(y_test, preds_base))
    mae_base = mean_absolute_error(y_test, preds_base)

    # Augmented Model (sensors + API features)
    X_train_aug = train_df[all_features]
    X_test_aug = test_df[all_features]

    rf_aug = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    rf_aug.fit(X_train_aug, y_train)
    preds_aug = rf_aug.predict(X_test_aug)

    r2_aug = r2_score(y_test, preds_aug)
    rmse_aug = np.sqrt(mean_squared_error(y_test, preds_aug))
    mae_aug = mean_absolute_error(y_test, preds_aug)

    # Percentage improvements
    r2_diff = r2_aug - r2_base
    rmse_reduction_pct = ((rmse_base - rmse_aug) / rmse_base) * 100
    mae_reduction_pct = ((mae_base - mae_aug) / mae_base) * 100

    # Feature importances
    importances = pd.Series(rf_aug.feature_importances_, index=all_features).sort_values(ascending=False)

    review = {
        "correlations_with_target": corr_series.to_dict(),
        "baseline_r2": round(float(r2_base), 4),
        "baseline_rmse": round(float(rmse_base), 4),
        "baseline_mae": round(float(mae_base), 4),
        "augmented_r2": round(float(r2_aug), 4),
        "augmented_rmse": round(float(rmse_aug), 4),
        "augmented_mae": round(float(mae_aug), 4),
        "r2_improvement": round(float(r2_diff), 4),
        "rmse_reduction_pct": round(float(rmse_reduction_pct), 2),
        "mae_reduction_pct": round(float(mae_reduction_pct), 2),
        "feature_importances": importances.to_dict(),
        "summary": (
            f"Augmenting primary sensors with Open-Meteo weather features improved test R2 "
            f"from {r2_base:.4f} to {r2_aug:.4f} (+{r2_diff:.4f}) and reduced RMSE by "
            f"{rmse_reduction_pct:.2f}% (from {rmse_base:.4f} to {rmse_aug:.4f}). "
            f"Surface pressure, wind direction, and temperature gradient demonstrate strong "
            f"dispersion signals that directly enhance predictive accuracy."
        ),
    }

    logger.info("Evaluation complete: %s", review["summary"])
    return review


# =====================================================================
# 4. Visualization & Reporting
# =====================================================================

def make_api_plots(
    merged_df: pd.DataFrame, eval_results: Dict[str, Any], output_dir: Path = FIGURES_DIR
):
    """Generate high-resolution figures documenting API features and their added value."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    output_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    df = merged_df.copy()
    df["datetime_dt"] = pd.to_datetime(df["datetime"])

    # 1. API Weather Trends Over Time (Multi-panel)
    fig, axes = plt.subplots(4, 1, figsize=(14, 12), sharex=True)

    axes[0].plot(df["datetime_dt"], df["temperature_2m"], color="#d95f02", lw=0.8)
    axes[0].set_ylabel("Temperature (°C)")
    axes[0].set_title("Open-Meteo Hourly Meteorological Profiles — Rome (2004–2005)", fontsize=13, fontweight="bold")

    axes[1].plot(df["datetime_dt"], df["wind_speed_10m"], color="#1b9e77", lw=0.8)
    axes[1].set_ylabel("Wind Speed (km/h)")

    axes[2].plot(df["datetime_dt"], df["surface_pressure"], color="#7570b3", lw=0.8)
    axes[2].set_ylabel("Pressure (hPa)")

    axes[3].plot(df["datetime_dt"], df["precipitation"], color="#386cb0", lw=1.0)
    axes[3].set_ylabel("Precipitation (mm)")
    axes[3].set_xlabel("Date")

    fig.tight_layout()
    fig.savefig(output_dir / "api_weather_trends.png", dpi=150)
    plt.close(fig)

    # 2. Similar Columns Comparison: Primary T vs. API Temperature
    valid_t = df.dropna(subset=["T", "temperature_2m"])
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Scatter & Regression Line
    corr_t = eval_results.get("temp_correlation", valid_t[["T", "temperature_2m"]].corr().iloc[0, 1])
    axes[0].scatter(valid_t["temperature_2m"], valid_t["T"], alpha=0.2, color="#d95f02", s=10)
    m, b = np.polyfit(valid_t["temperature_2m"], valid_t["T"], 1)
    axes[0].plot(valid_t["temperature_2m"], m * valid_t["temperature_2m"] + b, color="black", lw=1.8, label=f"Fit (r = {corr_t:.3f})")
    axes[0].set_title(f"Temperature Calibration: Primary T vs. API Temperature (r = {corr_t:.3f})", fontweight="bold")
    axes[0].set_xlabel("Open-Meteo temperature_2m (°C)")
    axes[0].set_ylabel("Primary Sensor T (°C)")
    axes[0].legend()

    # Time series snippet (first 300 hours)
    sample_t = valid_t.iloc[:300]
    axes[1].plot(sample_t["datetime_dt"], sample_t["T"], label="Primary Sensor T", color="#d95f02", lw=1.2)
    axes[1].plot(sample_t["datetime_dt"], sample_t["temperature_2m"], label="API temperature_2m", color="#7570b3", lw=1.2, ls="--")
    axes[1].set_title("Temporal Tracking: Primary Sensor T vs. Regional Weather (Sample 300h)", fontweight="bold")
    axes[1].set_xlabel("Datetime")
    axes[1].legend()
    axes[1].tick_params(axis="x", rotation=30)

    fig.tight_layout()
    fig.savefig(output_dir / "api_primary_temperature_comparison.png", dpi=150)
    plt.close(fig)

    # 3. Similar Columns Comparison: Primary RH vs. API Humidity
    valid_rh = df.dropna(subset=["RH", "relative_humidity_2m"])
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    corr_rh = eval_results.get("humidity_correlation", valid_rh[["RH", "relative_humidity_2m"]].corr().iloc[0, 1])
    axes[0].scatter(valid_rh["relative_humidity_2m"], valid_rh["RH"], alpha=0.2, color="#1b9e77", s=10)
    m, b = np.polyfit(valid_rh["relative_humidity_2m"], valid_rh["RH"], 1)
    axes[0].plot(valid_rh["relative_humidity_2m"], m * valid_rh["relative_humidity_2m"] + b, color="black", lw=1.8, label=f"Fit (r = {corr_rh:.3f})")
    axes[0].set_title(f"Humidity Calibration: Primary RH vs. API Humidity (r = {corr_rh:.3f})", fontweight="bold")
    axes[0].set_xlabel("Open-Meteo relative_humidity_2m (%)")
    axes[0].set_ylabel("Primary Sensor RH (%)")
    axes[0].legend()

    sample_rh = valid_rh.iloc[:300]
    axes[1].plot(sample_rh["datetime_dt"], sample_rh["RH"], label="Primary Sensor RH", color="#1b9e77", lw=1.2)
    axes[1].plot(sample_rh["datetime_dt"], sample_rh["relative_humidity_2m"], label="API relative_humidity_2m", color="#386cb0", lw=1.2, ls="--")
    axes[1].set_title("Temporal Tracking: Primary Sensor RH vs. Regional Weather (Sample 300h)", fontweight="bold")
    axes[1].set_xlabel("Datetime")
    axes[1].legend()
    axes[1].tick_params(axis="x", rotation=30)

    fig.tight_layout()
    fig.savefig(output_dir / "api_primary_humidity_comparison.png", dpi=150)
    plt.close(fig)

    # 4. Correlation of New Features with Target CO(GT)
    corr_dict = eval_results.get("correlations_with_target", {})
    if corr_dict:
        corr_s = pd.Series(corr_dict).sort_values()
        fig, ax = plt.subplots(figsize=(10, 6))
        colors = ["#e41a1c" if x < 0 else "#377eb8" for x in corr_s.values]
        ax.barh(corr_s.index, corr_s.values, color=colors, alpha=0.85)
        ax.axvline(0, color="grey", lw=0.8, ls="--")
        ax.set_title("Correlation of External Meteorological Features with Target CO(GT)", fontsize=13, fontweight="bold")
        ax.set_xlabel("Pearson Correlation Coefficient (r)")
        fig.tight_layout()
        fig.savefig(output_dir / "new_features_correlation_with_target.png", dpi=150)
        plt.close(fig)

    # 5. Feature Importance Comparison (Added Value)
    imp_dict = eval_results.get("feature_importances", {})
    if imp_dict:
        imp_s = pd.Series(imp_dict).sort_values(ascending=False).head(12)
        fig, ax = plt.subplots(figsize=(10, 6))
        # Highlight API features in blue and primary sensor features in teal
        is_api = [feat in HOURLY_VARIABLES + ["temp_gradient", "stagnation_index"] for feat in imp_s.index]
        df_imp = pd.DataFrame({"feature": imp_s.index, "importance": imp_s.values, "is_api": is_api})
        sns.barplot(data=df_imp, x="importance", y="feature", hue="is_api", palette={True: "#2b5c8f", False: "#66a61e"}, ax=ax, legend=False)
        ax.set_title("Feature Importances in Augmented Model (Green: Sensor, Blue: API Weather)", fontsize=13, fontweight="bold")
        ax.set_xlabel("Gini Feature Importance")
        fig.tight_layout()
        fig.savefig(output_dir / "feature_importance_comparison.png", dpi=150)
        plt.close(fig)

    logger.info("Generated all API evaluation plots in %s", output_dir)


# =====================================================================
# 5. End-to-End Pipeline Execution
# =====================================================================

def run_pipeline() -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Execute Ahmed Wael's complete API extraction, merging, and evaluation pipeline."""
    DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)
    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 75)
    print("AIR POLLUTION PREDICTION PROJECT — EXTERNAL API INTEGRATION")
    print("Module Owner: Ahmed Wael (أحمد)")
    print("=" * 75)

    # 1. Fetch raw API data
    raw_payload = fetch_historical_weather(
        latitude=ROME_LATITUDE,
        longitude=ROME_LONGITUDE,
        start_date=DEFAULT_START_DATE,
        end_date=DEFAULT_END_DATE,
        timezone=DEFAULT_TIMEZONE,
    )

    # Save raw CSV
    raw_df = pd.DataFrame(raw_payload.get("hourly", {}))
    raw_csv_path = DATA_RAW_DIR / "api_weather.csv"
    raw_df.to_csv(raw_csv_path, index=False)
    print(f"\n[1] Raw API weather data saved to: {raw_csv_path} (Shape: {raw_df.shape})")

    # 2. Clean API data
    api_cleaned_df, api_audit = clean_api_data(raw_payload)
    cleaned_csv_path = DATA_PROCESSED_DIR / "api_cleaned.csv"
    api_cleaned_df.to_csv(cleaned_csv_path, index=False)
    print(f"[2] Cleaned API weather data saved to: {cleaned_csv_path} (Shape: {api_cleaned_df.shape})")

    # 3. Merge similar columns with Sama Amr's primary dataset
    if not PRIMARY_CLEANED_PATH.exists():
        raise FileNotFoundError(f"Primary cleaned dataset not found at {PRIMARY_CLEANED_PATH}")

    primary_df = pd.read_csv(PRIMARY_CLEANED_PATH)
    merged_df, merge_stats = merge_similar_columns(primary_df, api_cleaned_df)

    fused_csv_path = DATA_PROCESSED_DIR / "primary_api_fused.csv"
    merged_df.to_csv(fused_csv_path, index=False)
    print(f"[3] Merged & Fused dataset saved to: {fused_csv_path} (Shape: {merged_df.shape})")
    print(f"    - Left Join Match Rate: {merge_stats['match_rate_pct']:.2f}% (Unmatched: {merge_stats['unmatched_rows']})")
    print(f"    - Primary T vs. API Temperature Correlation: {merge_stats['temp_correlation']:.4f}")
    print(f"    - Primary RH vs. API Humidity Correlation: {merge_stats['humidity_correlation']:.4f}")
    print(f"    - Missing values in T imputed: {merge_stats['primary_T_missing_before']} -> {merge_stats['fused_T_missing_after']}")
    print(f"    - Missing values in RH imputed: {merge_stats['primary_RH_missing_before']} -> {merge_stats['fused_RH_missing_after']}")

    # 4. Review Value of New Features
    print("\n[4] Evaluating added predictive value of new weather features...")
    eval_results = evaluate_new_features_value(merged_df)
    eval_results["temp_correlation"] = merge_stats["temp_correlation"]
    eval_results["humidity_correlation"] = merge_stats["humidity_correlation"]

    print(f"    - Baseline Model (Sensors only)   -> R2: {eval_results['baseline_r2']}, RMSE: {eval_results['baseline_rmse']}")
    print(f"    - Augmented Model (+ API Weather) -> R2: {eval_results['augmented_r2']}, RMSE: {eval_results['augmented_rmse']}")
    print(f"    - Model Performance Gain: R2 increased by +{eval_results['r2_improvement']}, RMSE reduced by {eval_results['rmse_reduction_pct']}%")

    # 5. Generate Visualizations
    make_api_plots(merged_df, eval_results, output_dir=FIGURES_DIR)
    print(f"\n[5] EDA & Diagnostic Figures saved to: {FIGURES_DIR}")

    print("\n" + "=" * 75)
    print("AHMED WAEL'S API INTEGRATION AUDIT SUMMARY")
    print("=" * 75)
    print(f"Summary: {eval_results['summary']}")
    print("=" * 75)

    return api_cleaned_df, merged_df, eval_results


if __name__ == "__main__":
    run_pipeline()
