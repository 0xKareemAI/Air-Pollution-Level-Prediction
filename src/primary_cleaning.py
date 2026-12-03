"""
Sama Amr's primary-dataset workflow for the Air Pollution Level Prediction project.

Input:
    data/raw/air_quality.csv

Outputs:
    data/processed/primary_cleaned.csv
    data/processed/missing_values_report.csv
    reports/figures/target_distribution.png
    reports/figures/feature_distributions.png
    reports/figures/correlation_heatmap.png

Run from the project root:
    python -m src.primary_cleaning
"""

from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = PROJECT_ROOT / "data" / "raw" / "air_quality.csv"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"

TARGET = "CO(GT)"
DATETIME_FORMAT = "%d/%m/%Y %H.%M.%S"


def load_raw_data(path: Path = RAW_PATH) -> pd.DataFrame:
    """Read the original UCI file without changing the raw source."""
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}\n"
            "Put AirQualityUCI.csv in data/raw/ and name it air_quality.csv."
        )

    # UCI file is semicolon-separated and uses commas as decimal marks.
    df = pd.read_csv(path, sep=";", decimal=",", encoding="utf-8-sig")

    # The supplied CSV contains fully empty trailing rows and empty unnamed columns.
    df = df.dropna(how="all").copy()
    unnamed = [c for c in df.columns if str(c).startswith("Unnamed")]
    if unnamed:
        df = df.drop(columns=unnamed)

    return df


def clean_primary_data(df: pd.DataFrame):
    """Standardize types, missing markers, and datetime; return data + reports."""
    df = df.copy()

    required = {"Date", "Time", TARGET}
    missing_required = required - set(df.columns)
    if missing_required:
        raise ValueError(f"Missing expected columns: {sorted(missing_required)}")

    # Convert sensor/measurement columns to numeric. decimal=',' handles the
    # source's decimal commas; this also safely handles values read as strings.
    numeric_columns = [c for c in df.columns if c not in ("Date", "Time")]
    for col in numeric_columns:
        if not pd.api.types.is_numeric_dtype(df[col]):
            df[col] = (
                df[col].astype("string")
                .str.replace(",", ".", regex=False)
                .pipe(pd.to_numeric, errors="coerce")
            )

    # In this dataset, -200 is the documented missing-value marker.
    minus_200_counts = (df[numeric_columns] == -200).sum()
    df[numeric_columns] = df[numeric_columns].replace(-200, float("nan"))
    # Keep measurement columns numeric after replacing the missing marker.
    for col in numeric_columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Parse Date + Time into one hourly timestamp.
    date_time_text = (
        df["Date"].astype("string").str.strip()
        + " "
        + df["Time"].astype("string").str.strip()
    )
    df["datetime"] = pd.to_datetime(
        date_time_text, format=DATETIME_FORMAT, errors="coerce"
    )

    invalid_datetime_rows = int(df["datetime"].isna().sum())
    df = df.dropna(subset=["datetime"]).copy()
    df = df.sort_values("datetime").reset_index(drop=True)

    # Keep Date and Time for traceability, but make datetime the join key.
    # Remove rows with missing target: imputing the target would create made-up
    # labels. Predictor NaNs are retained for train-only imputation downstream,
    # avoiding leakage from using the full time series before train/test split.
    missing_target_rows = int(df[TARGET].isna().sum())
    df = df.dropna(subset=[TARGET]).copy()

    missing_report = pd.DataFrame({
        "column": df.columns,
        "missing_count_after_cleaning": [int(df[c].isna().sum()) for c in df.columns],
        "missing_percent_after_cleaning": [
            round(float(df[c].isna().mean() * 100), 3) for c in df.columns
        ],
    }).sort_values("missing_count_after_cleaning", ascending=False)

    audit = {
        "rows_after_removing_fully_empty_rows": None,
        "invalid_datetime_rows_removed": invalid_datetime_rows,
        "rows_with_missing_target_removed": missing_target_rows,
        "duplicate_datetime_rows": int(df["datetime"].duplicated().sum()),
        "minus_200_counts_by_column": minus_200_counts[minus_200_counts > 0].to_dict(),
    }
    return df, missing_report, audit


def make_eda_plots(df: pd.DataFrame):
    """Save initial EDA figures. Agg backend avoids opening GUI windows."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # 1) Target distribution
    fig, ax = plt.subplots(figsize=(8, 5))
    df[TARGET].dropna().hist(bins=40, ax=ax)
    ax.set_title("Distribution of CO(GT)")
    ax.set_xlabel("CO(GT)")
    ax.set_ylabel("Frequency")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "target_distribution.png", dpi=150)
    plt.close(fig)

    # 2) Selected environmental / sensor feature distributions
    candidates = ["T", "RH", "AH", "C6H6(GT)", "NOx(GT)", "NO2(GT)"]
    available = [c for c in candidates if c in df.columns]
    if available:
        axes_count = len(available)
        fig, axes = plt.subplots(axes_count, 1, figsize=(8, 3 * axes_count))
        if axes_count == 1:
            axes = [axes]
        for ax, col in zip(axes, available):
            df[col].dropna().hist(bins=35, ax=ax)
            ax.set_title(f"Distribution of {col}")
            ax.set_xlabel(col)
            ax.set_ylabel("Frequency")
        fig.tight_layout()
        fig.savefig(FIGURES_DIR / "feature_distributions.png", dpi=150)
        plt.close(fig)

    # 3) Correlation heatmap (numeric columns only)
    numeric = df.select_dtypes(include="number")
    corr = numeric.corr()
    fig, ax = plt.subplots(figsize=(12, 9))
    image = ax.imshow(corr, aspect="auto", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr.columns)))
    ax.set_yticks(range(len(corr.columns)))
    ax.set_xticklabels(corr.columns, rotation=90, fontsize=8)
    ax.set_yticklabels(corr.columns, fontsize=8)
    ax.set_title("Correlation Matrix — Primary Dataset")
    fig.colorbar(image, ax=ax, label="Correlation")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "correlation_heatmap.png", dpi=150)
    plt.close(fig)


def run_pipeline():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    raw = load_raw_data()
    rows_after_empty_drop = len(raw)

    cleaned, missing_report, audit = clean_primary_data(raw)
    audit["rows_after_removing_fully_empty_rows"] = rows_after_empty_drop

    cleaned_path = PROCESSED_DIR / "primary_cleaned.csv"
    report_path = PROCESSED_DIR / "missing_values_report.csv"

    cleaned.to_csv(cleaned_path, index=False)
    missing_report.to_csv(report_path, index=False)

    make_eda_plots(cleaned)

    print("PRIMARY DATASET WORKFLOW COMPLETED")
    print(f"Raw rows after empty-row removal: {rows_after_empty_drop}")
    print(f"Cleaned shape: {cleaned.shape}")
    print(f"Date range: {cleaned['datetime'].min()} -> {cleaned['datetime'].max()}")
    print(f"Target: {TARGET}")
    print(f"Target missing rows removed: {audit['rows_with_missing_target_removed']}")
    print(f"Duplicate datetime rows: {audit['duplicate_datetime_rows']}")
    print(f"Cleaned CSV: {cleaned_path}")
    print(f"Missing report: {report_path}")
    print(f"Figures folder: {FIGURES_DIR}")
    print("\nMissing-value report:")
    print(missing_report.to_string(index=False))
    print("\nAudit details:")
    print(audit)


if __name__ == "__main__":
    run_pipeline()

