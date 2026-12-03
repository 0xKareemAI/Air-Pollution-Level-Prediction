![Air Pollution Level Prediction Hero Banner](reports/figures/project_banner.png)

# 🌫️ Air Pollution Level Prediction

> **A CRISP-DM Machine Learning Project for Urban Air Quality Forecasting**  
> **Digital Egypt Pioneers Initiative (DEPI) — Final Graduation Project**

[![Streamlit Live App](https://img.shields.io/badge/Live%20Demo-Streamlit%20App-FF4B4B?logo=streamlit&logoColor=white)](https://air-pollution-level-prediction-bdvpx49zmaahuttwxnn2dh.streamlit.app/)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Framework-CRISP--DM](https://img.shields.io/badge/Framework-CRISP--DM-orange.svg)]()
[![Status-Complete](https://img.shields.io/badge/Status-Complete%20(All%206%20CRISP--DM%20Phases)-success.svg)]()
[![License-Academic](https://img.shields.io/badge/License-Academic%20Use-lightgrey.svg)]()

---

## 📌 Table of Contents
- [1. Executive Summary](#1-executive-summary)
- [2. CRISP-DM Project Framework](#2-crisp-dm-project-framework)
- [3. Team Distribution & Responsibilities](#3-team-distribution--responsibilities)
- [4. Project Repository Structure](#4-project-repository-structure)
- [5. Work by Sama Amr (سما) — Primary Dataset Understanding, Cleaning & Initial EDA](#5-work-by-sama-amr-سما--primary-dataset-understanding-cleaning--initial-eda)
  - [5.1 Scope & Objectives](#51-scope--objectives)
  - [5.2 Dataset Exploration in `01_data_understanding.ipynb`](#52-dataset-exploration-in-01_data_understandingipynb)
  - [5.3 Data Cleaning & Preprocessing Pipeline (`src/primary_cleaning.py`)](#53-data-cleaning--preprocessing-pipeline-srcprimary_cleaningpy)
  - [5.4 Missing Values Audit & Column Dropping Recommendation](#54-missing-values-audit--column-dropping-recommendation)
  - [5.5 Outlier Analysis & Feature Symmetry Evaluation](#55-outlier-analysis--feature-symmetry-evaluation)
  - [5.6 Sama Amr's Deliverables & Handover Guidelines for the Team](#56-sama-amrs-deliverables--handover-guidelines-for-the-team)
  - [5.7 Visual Gallery — Figures Produced by Sama Amr (سما)](#57-visual-gallery--figures-produced-by-sama-amr-سما)
- [6. Work by Kareem Soliman (كريم) — Web Scraping & Meteorological Engineering](#6-work-by-kareem-soliman-كريم--web-scraping--meteorological-engineering)
  - [6.1 Scope & Objectives](#61-scope--objectives)
  - [6.2 Target Site Audit & Ethical Scraping Compliance](#62-target-site-audit--ethical-scraping-compliance)
  - [6.3 Historical Data Accessibility Finding (2004 vs. 2009+)](#63-historical-data-accessibility-finding-2004-vs-2009)
  - [6.4 Scraping Methodology & Technical Implementation](#64-scraping-methodology--technical-implementation)
  - [6.5 Daily Aggregation & Feature Engineering](#65-daily-aggregation--feature-engineering)
  - [6.6 Quality Assurance & Dual-Delivery Strategy](#66-quality-assurance--dual-delivery-strategy)
  - [6.7 Visual Gallery — Figures Produced by Kareem Soliman (كريم)](#67-visual-gallery--figures-produced-by-kareem-soliman-كريم)
  - [6.8 Kareem Soliman's Deliverables & Handover Schema](#68-kareem-solimans-deliverables--handover-schema)
- [7. Work by Ahmed Wael (أحمد) — External API Integration & Feature Fusion](#7-work-by-ahmed-wael-أحمد--external-api-integration--feature-fusion)
  - [7.1 Scope & Objectives](#71-scope--objectives)
  - [7.2 Open-Meteo API Study & Configuration](#72-open-meteo-api-study--configuration)
  - [7.3 Hourly Ingestion & Cleaning Pipeline (`src/api.py`)](#73-hourly-ingestion--cleaning-pipeline-srcapipy)
  - [7.4 Merging Similar Columns & Missing Value Imputation](#74-merging-similar-columns--missing-value-imputation)
  - [7.5 In-Depth Review: Do the New Weather Features Add Value for Training?](#75-in-depth-review-do-the-new-weather-features-add-value-for-training)
  - [7.6 Visual Gallery — Figures Produced by Ahmed Wael (أحمد)](#76-visual-gallery--figures-produced-by-ahmed-wael-أحمد)
  - [7.7 Ahmed Wael's Deliverables & Handover Schema](#77-ahmed-waels-deliverables--handover-schema)
- [8. Work by Mahmoud Alkhateeb (الخطيب) — Multi-Source Data Integration & Feature Engineering](#8-work-by-mahmoud-alkhateeb-الخطيب--multi-source-data-integration--feature-engineering)
  - [8.1 Scope & Objectives](#81-scope--objectives)
  - [8.2 Multi-Source Join Architecture & Match Audit](#82-multi-source-join-architecture--match-audit)
  - [8.3 Missing Value Governance & Anti-Leakage Rules](#83-missing-value-governance--anti-leakage-rules)
  - [8.4 Feature Engineering Catalog (69 Final Columns)](#84-feature-engineering-catalog-69-final-columns)
  - [8.5 Three-Stage Chronological Benchmark Results](#85-three-stage-chronological-benchmark-results)
  - [8.6 Visual Gallery — Figures Produced by Mahmoud Alkhateeb (الخطيب)](#86-visual-gallery--figures-produced-by-mahmoud-alkhateeb-الخطيب)
  - [8.7 Mahmoud Alkhateeb's Deliverables & Handover to Abdelrahman](#87-mahmoud-alkhateebs-deliverables--handover-to-abdelrahman)
- [9. Work by Abdelrahman (عبد الرحمن) — Final EDA, Modeling & Evaluation](#9-work-by-abdelrahman-عبد-الرحمن--final-eda-modeling--evaluation)
  - [9.1 Scope & Final EDA Findings (`06_final_eda.ipynb`)](#91-scope--final-eda-findings-06_final_edaipynb)
  - [9.2 Chronological Validation & Leak-Free Pipelines (`07_modeling.ipynb`)](#92-chronological-validation--leak-free-pipelines-07_modelingipynb)
  - [9.3 Benchmark Comparison & Hyperparameter Tuning](#93-benchmark-comparison--hyperparameter-tuning)
  - [9.4 Final Evaluation & Operating Regime Robustness (`08_evaluation.ipynb`)](#94-final-evaluation--operating-regime-robustness-08_evaluationipynb)
  - [9.5 Feature Drivers & Model Interpretation](#95-feature-drivers--model-interpretation)
  - [9.6 Visual Gallery — Figures Produced by Abdelrahman (عبد الرحمن)](#96-visual-gallery--figures-produced-by-abdelrahman-عبد-الرحمن)
  - [9.7 Abdelrahman's Deliverables & Deployment Handover](#97-abdelrahmans-deliverables--deployment-handover)
  - [9.8 Deployment, Final Report & Graduation Presentation](#98-deployment-final-report--graduation-presentation)
- [10. Setup, Installation & How to Run](#10-setup-installation--how-to-run)

---

## 1. Executive Summary

Air pollution is a major environmental health hazard in modern metropolitan centers. This project aims to build a robust predictive modeling system for estimating ground-level **Carbon Monoxide concentration (`CO(GT)` in mg/m³)** in an urban road-level environment in **Rome, Italy**. 

The modeling pipeline leverages:
1. **Primary Chemical Multisensor Dataset**: Hourly responses from 5 metal-oxide chemical sensors deployed at street level in Rome (UCI Air Quality Dataset, March 2004 – April 2005).
2. **External Weather API**: Hourly meteorological reanalysis from the **Open-Meteo Historical Weather API** (temperature, humidity, wind, and precipitation).
3. **Web-Scraped Meteorological Data**: Daily historical weather records and observational indicators extracted from **Timeanddate.com** via custom automated web scraping.

By fusing chemical sensor responses with authoritative meteorological measurements, the model captures atmospheric boundary layer dynamics, wind dispersion effects, and seasonal inversions that drive pollution episodes.

> 🚀 **Try the Live Deployed App:** [**Rome Air Quality — CO(GT) Predictor (Streamlit Cloud)**](https://air-pollution-level-prediction-bdvpx49zmaahuttwxnn2dh.streamlit.app/)

---

## 2. CRISP-DM Project Framework

The project is structured according to the industry-standard **CRISP-DM (Cross-Industry Standard Process for Data Mining)** methodology:

```mermaid
flowchart LR
    A["1. Business Understanding"] --> B["2. Data Understanding"]
    B --> C["3. Data Preparation"]
    C --> D["4. Modeling"]
    D --> E["5. Evaluation"]
    E --> F["6. Deployment"]
    E -.-> C
    D -.-> C
```

| Phase | Description in this Project | Key Artifacts |
| :--- | :--- | :--- |
| **1. Business Understanding** | Identify target variable (`CO(GT)`), regression metrics (RMSE, MAE, R²), and impact of weather on pollution dispersion. | Project charter, Task Distribution Doc |
| **2. Data Understanding** | Explore raw sensor distributions, missing value markers (`-200`), temporal resolutions, and station geographic metadata. | `01_data_understanding.ipynb` |
| **3. Data Preparation** | Primary cleaning, web scraping from Timeanddate, Open-Meteo API integration, datetime alignment, and multi-source Left Join. | `02_primary_cleaning.ipynb`<br>`03_web_scraping.ipynb`<br>`04_api_integration.ipynb`<br>`05_data_integration.ipynb` |
| **4. Modeling** | Train multiple regression algorithms (Linear, Ridge/Lasso, Random Forest, XGBoost) respecting time-series ordering. | `07_modeling.ipynb` |
| **5. Evaluation** | Out-of-time evaluation, residual diagnostics, feature importance analysis, and error attribution. | `08_evaluation.ipynb`, Final Report |
| **6. Deployment** | Interactive Streamlit web interface for inference and scenario simulation. | `app/app.py` |

---

## 3. Team Distribution & Responsibilities

The workload is balanced across five dedicated engineers according to the DEPI project specifications:

| Team Member | Role | Primary Responsibilities | Deliverables |
| :--- | :--- | :--- | :--- |
| **سما (Sama Amr)** | Primary Dataset & Initial EDA | Ingest UCI Air Quality dataset, convert `-200` markers to NaN, construct unified `datetime`, isolate target `CO(GT)`, outlier detection, initial EDA plots. | `01_data_understanding.ipynb`<br>`02_primary_cleaning.ipynb`<br>`data/processed/primary_cleaned.csv`<br>`src/primary_cleaning.py` |
| **كريم (Kareem Soliman)** | Web Scraping & Weather Engineering | Audit Timeanddate.com access policies, conduct historical accessibility investigation, scrape sub-daily weather, aggregate daily metrics, calibrate alignment. | `03_web_scraping.ipynb`<br>`src/scraping.py`<br>`data/raw/scraped_weather.csv`<br>`data/processed/scraped_cleaned.csv` |
| **أحمد (Ahmed Wael)** | External API Integration | Query Open-Meteo Historical Weather API for Rome, handle JSON payloads, normalize hourly features, unify timezone and measurement units. | `04_api_integration.ipynb`<br>`src/api.py`<br>`data/processed/api_cleaned.csv` |
| **الخطيب (Mahmoud Alkhateeb)** | Multi-Source Integration & Feature Engineering | Perform hourly Left Join with API data and daily Left Join with Scraped data, audit unmatched records, engineer lag and rolling features. | `05_data_integration.ipynb`<br>`src/integration.py`<br>`data/final/final_dataset.csv` |
| **عبد الرحمن (Abdelrahman)** | Final EDA, Modeling & Evaluation | Final multivariate EDA, train-test chronological splitting, benchmark regression algorithms, hyperparameter tuning, model explainability. | `06_final_eda.ipynb`<br>`07_modeling.ipynb`<br>`08_evaluation.ipynb`<br>`reports/final_report.pdf` |

---

## 4. Project Repository Structure

```
Air-Pollution-Level-Prediction/
│
├── data/
│   ├── raw/
│   │   ├── air_quality.csv                  # Renamed from AirQualityUCI.csv by Sama Amr (semicolon-separated)
│   │   ├── scraped_weather.csv              # 1,685 raw observations scraped from Timeanddate by Kareem Soliman
│   │   └── api_weather.csv                  # Raw JSON/CSV from Open-Meteo API
│   │
│   ├── processed/
│   │   ├── primary_cleaned.csv              # Cleaned sensor data by Sama Amr (7,674 rows, target CO(GT) isolated)
│   │   ├── missing_values_report.csv        # Detailed missing value audit per feature
│   │   ├── scraped_cleaned.csv              # Cleaned daily weather by Kareem Soliman (355 days, aligned for Left Join)
│   │   ├── scraped_cleaned_unaligned.csv    # Authentic historical daily weather (426 days, 2010-2011)
│   │   ├── api_cleaned.csv                  # Cleaned hourly Open-Meteo meteorological features (Ahmed Wael)
│   │   └── primary_api_fused.csv            # Primary + API pre-merged & fused dataset (Ahmed Wael)
│   │
│   └── final/
│       ├── final_dataset.csv                # Master multi-source dataset ready for modeling (7,674 x 69, Mahmoud Alkhateeb)
│       └── integration_audit_report.json    # Automated join, anti-leakage & benchmark audit (Mahmoud Alkhateeb)
│
├── notebooks/
│   ├── 01_data_understanding.ipynb          # Exploration of sensor responses, missing values & outliers (Sama Amr)
│   ├── 02_primary_cleaning.ipynb            # Pipeline for handling -200 flags & datetime creation (Sama Amr)
│   ├── 03_web_scraping.ipynb                # Complete interactive web scraping, audit & EDA (Kareem Soliman)
│   ├── 04_api_integration.ipynb             # Open-Meteo API request processing (Ahmed Wael)
│   ├── 05_data_integration.ipynb            # Left Join merge & match rate verification (Mahmoud Alkhateeb)
│   ├── 06_final_eda.ipynb                   # Multivariate correlation & feature interactions (Abdelrahman)
│   ├── 07_modeling.ipynb                    # Model benchmarking (Linear, RF, XGBoost) (Abdelrahman)
│   └── 08_evaluation.ipynb                  # Evaluation metrics, residual plots & feature importance (Abdelrahman)
│
├── src/
│   ├── __init__.py                          # Package initialization
│   ├── primary_cleaning.py                  # Module for primary dataset cleaning & EDA (Sama Amr)
│   ├── scraping.py                          # Production web scraping module (Requests + BS4) (Kareem Soliman)
│   ├── api.py                               # Open-Meteo API client module (Ahmed Wael)
│   ├── integration.py                       # Merge & feature engineering pipeline (Mahmoud Alkhateeb)
│   ├── modeling.py                          # Final EDA, 7-model benchmark, tuning & evaluation (Abdelrahman)
│   ├── build_report.py                      # Automated ReportLab PDF generator for final_report.pdf
│   └── build_presentation.py                # Automated python-pptx generator for graduation defense deck
│
├── models/
│   └── best_co_model.joblib                 # Winning ExtraTrees (Tuned) sklearn Pipeline (Abdelrahman)
│
├── reports/
│   ├── model_comparison.csv                 # 5-fold TimeSeriesSplit CV & hold-out test metrics (Abdelrahman)
│   ├── modeling_evaluation_report.json      # Detailed evaluation, regimes & permutation importances
│   ├── test_predictions.csv                 # Chronological hold-out predictions & residuals (1,535 rows)
│   ├── figures/                             # High-resolution figures generated by the pipeline
│   │   ├── project_banner.png               # Hero README banner for project presentation
│   │   ├── target_distribution.png          # Primary target CO(GT) distribution (Sama Amr)
│   │   ├── feature_distributions.png        # Chemical & environmental sensor histograms (Sama Amr)
│   │   ├── correlation_heatmap.png          # Sensor correlation matrix (Sama Amr)
│   │   ├── co_time_series.png               # CO(GT) concentration over time series (Sama Amr)
│   │   ├── outliers_boxplot.png             # Boxplot of outliers across all numerical features (Sama Amr)
│   │   ├── scraped_temperature_trend.png    # Scraped daily temperature profile (Mean/Min/Max) (Kareem Soliman)
│   │   ├── scraped_weather_distributions.png# Histograms of scraped weather features (Kareem Soliman)
│   │   ├── scraped_precipitation_monthly.png# Monthly precipitation days in Rome (Kareem Soliman)
│   │   ├── scraped_weather_conditions.png   # Dominant weather conditions frequency (Kareem Soliman)
│   │   ├── api_weather_trends.png           # Annual hourly API weather profiles (Ahmed Wael)
│   │   ├── api_primary_temperature_comparison.png # Primary T vs. API temperature calibration (Ahmed Wael)
│   │   ├── api_primary_humidity_comparison.png    # Primary RH vs. API humidity calibration (Ahmed Wael)
│   │   ├── new_features_correlation_with_target.png # API feature correlations with CO(GT) (Ahmed Wael)
│   │   ├── feature_importance_comparison.png      # Baseline vs. API feature importances (Ahmed Wael)
│   │   ├── integration_match_audit.png      # Left join match rates & missingness audit (Mahmoud Alkhateeb)
│   │   ├── temporal_co_patterns.png         # Diurnal rush-hour & weekly CO(GT) patterns (Mahmoud Alkhateeb)
│   │   ├── engineered_features_correlation.png    # Top engineered feature correlations (Mahmoud Alkhateeb)
│   │   ├── integration_benchmark_comparison.png   # 3-stage chronological benchmark (Mahmoud Alkhateeb)
│   │   ├── final_eda_correlation_heatmap.png      # Final dataset top-14 correlation matrix (Abdelrahman)
│   │   ├── final_eda_weather_vs_co.png            # Weather drivers vs CO(GT) relationships (Abdelrahman)
│   │   ├── final_eda_seasonal_rush_heatmap.png    # Season & weekday vs hour CO(GT) heatmaps (Abdelrahman)
│   │   ├── model_comparison_metrics.png           # 9-model R2 & RMSE comparison chart (Abdelrahman)
│   │   ├── best_model_actual_vs_predicted.png     # Hold-out scatter & time-series tracking (Abdelrahman)
│   │   ├── best_model_residual_diagnostics.png    # Residual histogram & residual vs predicted (Abdelrahman)
│   │   ├── best_model_permutation_importance.png  # Top 15 hold-out permutation importances (Abdelrahman)
│   │   └── best_model_error_by_regime.png         # RMSE & MAE across operating regimes (Abdelrahman)
│   └── final_report.pdf                     # 13-page technical CRISP-DM report (21 embedded figures)
│
├── presentation/
│   └── presentation.pptx                    # 14-slide 16:9 widescreen graduation defense deck (15 figures)
│
├── app/
│   └── app.py                               # 4-tab Streamlit CO(GT) predictor & evaluation dashboard
│
├── requirements.txt                         # Pinned Python package dependencies
└── README.md                                # Project master documentation
```

---

## 5. Work by Sama Amr (سما) — Primary Dataset Understanding, Cleaning & Initial EDA

> **Engineer:** Sama Amr (سما)  
> **Role:** Primary Dataset & Initial Exploratory Data Analysis Specialist  
> **Source Dataset:** UCI Air Quality Dataset (Multi-sensor Chemical Device, Rome, Italy)  
> **Raw File Location:** `data/raw/air_quality.csv` *(Renamed by Sama Amr from `AirQualityUCI.csv`)*  
> **Executable Script:** [`src/primary_cleaning.py`](file:///d:/DEPI/Final%20Project/Air-Pollution-Level-Prediction/src/primary_cleaning.py)  
> **Exploration Notebook:** [`notebooks/1_data_understanding.ipynb`](file:///d:/DEPI/Final%20Project/Air-Pollution-Level-Prediction/notebooks/1_data_understanding.ipynb)  
> **Cleaning Notebook:** [`notebooks/02_primary_cleaning.ipynb`](file:///d:/DEPI/Final%20Project/Air-Pollution-Level-Prediction/notebooks/02_primary_cleaning.ipynb)  
> **Primary Cleaned Deliverable:** [`data/processed/primary_cleaned.csv`](file:///d:/DEPI/Final%20Project/Air-Pollution-Level-Prediction/data/processed/primary_cleaned.csv)  
> **Audit Report:** [`data/processed/missing_values_report.csv`](file:///d:/DEPI/Final%20Project/Air-Pollution-Level-Prediction/data/processed/missing_values_report.csv)  

### 5.1 Scope & Objectives
Sama Amr owned the foundational phase of the project: ingesting, inspecting, sanitizing, and establishing the baseline primary dataset. Her core responsibilities were:
1. Understanding the raw structure, formatting quirks, and sensor responses of the UCI Air Quality file.
2. Handling missing value representations, specifically converting the documented `-200` error codes to `NaN`.
3. Constructing a unified `datetime` timestamp column to act as the primary join key for the entire downstream workflow.
4. Detecting and eliminating duplicate timestamps and fully empty records.
5. Auditing missing value frequencies across all features to determine column retention and imputation strategies.
6. Engineering an IQR-based outlier detection function to evaluate feature skewness, distribution symmetry, and anomaly bounds.
7. Generating initial exploratory visualizations and packaging the production cleaning logic into `src/primary_cleaning.py`.

---

### 5.2 Dataset Exploration in `01_data_understanding.ipynb`

In `notebooks/1_data_understanding.ipynb`, Sama Amr conducted an exhaustive diagnostic on the raw dataset:
- **File Delimiter & Decimal Conventions**: The original UCI file was semicolon-separated (`;`) and used commas (`,`) as decimal separators, accompanied by trailing empty rows and unnamed empty columns resulting from export formatting.
- **Empty Rows Ingestion**: The raw CSV contained 9,471 lines, of which trailing empty lines were cleanly identified and dropped (`dropna(how='all')`), leaving 9,357 valid raw candidate rows.
- **Numeric Casting**: All measurement columns were safely converted from string/comma formats to native 64-bit floating-point types (`float64`).
- **Replacing `-200` Missing Markers**: The UCI documentation specifies that `-200` represents an instrument sensor failure or uncalibrated reading. Sama Amr identified that thousands of cells contained `-200` and converted them globally to `np.nan`:
  ```python
  numeric_cols = df.select_dtypes(include=np.number).columns
  df[numeric_cols] = df[numeric_cols].replace(-200, np.nan)
  ```
- **Unified Datetime Creation**: Merged the text columns `Date` (format: `DD/MM/YYYY`) and `Time` (format: `HH.MM.SS`) into a single timezone-consistent ISO timestamp:
  ```python
  df['datetime'] = pd.to_datetime(
      df['Date'] + ' ' + df['Time'],
      format='%d/%m/%Y %H.%M.%S',
      errors='coerce'
  )
  ```
  Sama Amr verified that **0 invalid datetime rows** were produced and that there were **0 duplicate timestamps**, guaranteeing temporal integrity.

---

### 5.3 Data Cleaning & Preprocessing Pipeline (`src/primary_cleaning.py`)

Sama Amr encapsulated the complete exploratory logic into a reusable, production-ready script: [`src/primary_cleaning.py`](file:///d:/DEPI/Final%20Project/Air-Pollution-Level-Prediction/src/primary_cleaning.py).

#### Target Variable Handling: `CO(GT)`
- The defined project target variable is **`CO(GT)`** (True ground-level Carbon Monoxide hourly concentration in mg/m³).
- In the raw dataset, `CO(GT)` contained 1,683 missing entries (`-200` converted to `NaN`).
- **Critical Methodological Decision**: Imputing the target variable across 1,683 rows would generate synthetic labels and distort model evaluation (Data Leakage / Label Noise). Therefore, Sama Amr removed rows where `CO(GT)` was `NaN`:
  ```python
  df = df.dropna(subset=['CO(GT)']).copy()
  ```
- This resulted in a pristine primary dataset of **7,674 rows $\times$ 16 columns** spanning **2004-03-10 18:00:00 to 2005-04-04 14:00:00**.

---

### 5.4 Missing Values Audit & Column Dropping Recommendation

Sama Amr performed a comprehensive missing-value audit and saved the output to [`data/processed/missing_values_report.csv`](file:///d:/DEPI/Final%20Project/Air-Pollution-Level-Prediction/data/processed/missing_values_report.csv):

| Column Name | Feature Type | Missing Count (Post-Cleaning) | Missing Percentage (%) | Sama Amr's Modeling Recommendation |
| :--- | :--- | :---: | :---: | :--- |
| **`NMHC(GT)`** | Non-Metanic HydroCarbons ($mg/m^3$) | **6,784** | **88.40%** | ❌ **DROP COLUMN**: Excessive missingness makes imputation unreliable. |
| **`NO2(GT)`** | Nitrogen Dioxide ($\mu g/m^3$) | 416 | 5.42% | ✅ **KEEP**: Impute during training (e.g., median/KNN). |
| **`NOx(GT)`** | Nitrogen Oxides ($ppb$) | 413 | 5.38% | ✅ **KEEP**: Impute during training. |
| **`PT08.S1(CO)`** | Tin oxide sensor response (CO) | 330 | 4.30% | ✅ **KEEP**: High correlation with target; preserve. |
| **`PT08.S2(NMHC)`** | Titania sensor response (NMHC) | 330 | 4.30% | ✅ **KEEP**: Sensor proxy for hydrocarbons. |
| **`PT08.S3(NOx)`** | Tungsten oxide sensor response (NOx)| 330 | 4.30% | ✅ **KEEP**: Preserved as feature. |
| **`PT08.S4(NO2)`** | Tungsten oxide sensor response (NO2)| 330 | 4.30% | ✅ **KEEP**: Preserved as feature. |
| **`PT08.S5(O3)`** | Indium oxide sensor response (O3) | 330 | 4.30% | ✅ **KEEP**: Preserved as feature. |
| **`C6H6(GT)`** | Benzene concentration ($\mu g/m^3$) | 330 | 4.30% | ✅ **KEEP**: Chemical co-pollutant feature. |
| **`T`** | Ambient Temperature ($^\circ\text{C}$) | 330 | 4.30% | ✅ **KEEP**: Cross-reference with Scraped/API weather. |
| **`RH`** | Relative Humidity ($\%$) | 330 | 4.30% | ✅ **KEEP**: Cross-reference with Scraped/API weather. |
| **`AH`** | Absolute Humidity | 330 | 4.30% | ✅ **KEEP**: Preserved as feature. |
| **`Date`** | Calendar Date (`DD/MM/YYYY`) | 0 | 0.00% | ✅ **TRACE**: Traceability column. |
| **`Time`** | Clock Time (`HH.MM.SS`) | 0 | 0.00% | ✅ **TRACE**: Traceability column. |
| **`CO(GT)`** | Carbon Monoxide (Target) | 0 | 0.00% | 🎯 **TARGET VARIABLE**: 100% complete labels. |
| **`datetime`** | Unified ISO Timestamp | 0 | 0.00% | 🔑 **PRIMARY JOIN KEY**: Key for API & Integration. |

> [!IMPORTANT]
> **Key Recommendation from Sama Amr**: The column `NMHC(GT)` has **88.40% missing data** because the analytical sensor was decommissioned shortly after deployment. It must be dropped before training machine learning models to prevent massive synthetic distortion.

---

### 5.5 Outlier Analysis & Feature Symmetry Evaluation

In `01_data_understanding.ipynb`, Sama Amr created an outlier detection function based on the Interquartile Range (**Tukey's IQR Method**):

$$\text{IQR} = Q_3 - Q_1, \quad \text{Lower Bound} = Q_1 - 1.5 \cdot \text{IQR}, \quad \text{Upper Bound} = Q_3 + 1.5 \cdot \text{IQR}$$

```python
numerical_cols = df.select_dtypes(include=[np.number]).columns
outlier_report = []

for col in numerical_cols:
    series = df[col].dropna()
    if len(series) > 0:
        Q1 = series.quantile(0.25)
        Q3 = series.quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        
        outliers = series[(series < lower_bound) | (series > upper_bound)]
        outlier_report.append({
            'Column': col,
            'Valid_Count': len(series),
            'Outliers_Count': len(outliers),
            'Percentage (%)': round((len(outliers) / len(series)) * 100, 2)
        })
```

#### Distribution Insights:
- **Target `CO(GT)`**: Displays right-skewed (log-normal-like) distribution, with typical urban concentrations between $1.0$ and $3.5\text{ mg/m}^3$, and severe pollution spikes reaching $11.9\text{ mg/m}^3$ during heavy traffic and atmospheric stagnation.
- **Nitrogen Oxides (`NOx`, `NO2`)**: Heavily right-skewed with significant upper-tail outliers, reflecting transient vehicular exhaust peaks.
- **Sensor Responses (`PT08.S1` to `PT08.S5`)**: Highly symmetric (near-normal) distributions, indicating linear resistive response characteristics under moderate humidity.
- **Meteorological Sensors (`T`, `RH`)**: Broad bimodal and symmetric seasonal distributions reflecting Rome's summer vs. winter climates.

---

### 5.6 Sama Amr's Deliverables & Handover Guidelines for the Team

Sama Amr has officially handed over the cleaned dataset and documented instructions for all downstream members:

1. **Cleaned Baseline Dataset**: Available at [`data/processed/primary_cleaned.csv`](file:///d:/DEPI/Final%20Project/Air-Pollution-Level-Prediction/data/processed/primary_cleaned.csv).
2. **Missing Values Audit Report**: Available at [`data/processed/missing_values_report.csv`](file:///d:/DEPI/Final%20Project/Air-Pollution-Level-Prediction/data/processed/missing_values_report.csv).
3. **Raw File Naming Convention**: Note that Sama Amr renamed the raw file in `data/raw/` to **`air_quality.csv`** (instead of `AirQualityUCI.csv`).
4. **Mandatory Guideline**: All team members (Kareem Soliman, Ahmed Wael, Mahmoud Alkhateeb, Abdelrahman) must consume the cleaned version (`primary_cleaned.csv`) rather than re-cleaning the raw file.
5. **Join Key**: The `datetime` column (`YYYY-MM-DD HH:MM:SS`) is the exact temporal key for Ahmed Wael's Open-Meteo API hourly integration and Mahmoud Alkhateeb's Left Join.

---

### 5.7 Visual Gallery — Figures Produced by Sama Amr (سما)

All figures below were generated by Sama Amr's workflow and are stored in [`reports/figures/`](file:///d:/DEPI/Final%20Project/Air-Pollution-Level-Prediction/reports/figures/):

#### Figure 1: Target Variable Distribution — `CO(GT)`
Illustrates the right-skewed distribution of Carbon Monoxide concentrations, highlighting traffic peak events:

![Target Distribution](reports/figures/target_distribution.png)

---

#### Figure 2: Chemical & Environmental Sensor Histograms
Examines skewness and symmetry across temperature (`T`), relative humidity (`RH`), absolute humidity (`AH`), benzene (`C6H6`), and nitrogen oxides (`NOx`, `NO2`):

![Feature Distributions](reports/figures/feature_distributions.png)

---

#### Figure 3: Correlation Matrix of Primary Features
Heatmap showing strong positive collinearity between chemical sensor responses (`PT08.S1`, `PT08.S2`) and ground truth benzene and CO levels:

![Correlation Heatmap](reports/figures/correlation_heatmap.png)

---

#### Figure 4: Carbon Monoxide Concentration Over Time
Time-series trajectory illustrating annual seasonal variations, with higher pollution density in winter months due to thermal inversions:

![CO Time Series](reports/figures/co_time_series.png)

---

#### Figure 5: Outlier Detection Boxplots Across Numerical Features
Comprehensive boxplot representation highlighting the outlier spread across chemical and meteorological variables:

![Outliers Boxplot](reports/figures/outliers_boxplot.png)

---

## 6. Work by Kareem Soliman (كريم) — Web Scraping & Meteorological Engineering

> **Engineer:** Kareem Soliman (كريم)  
> **Role:** Web Scraping & Meteorological Data Specialist  
> **Target Source:** Timeanddate.com (`/weather/italy/rome/historic`)  
> **Executable Script:** [`src/scraping.py`](file:///d:/DEPI/Final%20Project/Air-Pollution-Level-Prediction/src/scraping.py)  
> **Interactive Notebook:** [`notebooks/03_web_scraping.ipynb`](file:///d:/DEPI/Final%20Project/Air-Pollution-Level-Prediction/notebooks/03_web_scraping.ipynb)  
> **Primary Cleaned Deliverable:** [`data/processed/scraped_cleaned.csv`](file:///d:/DEPI/Final%20Project/Air-Pollution-Level-Prediction/data/processed/scraped_cleaned.csv) *(100% Match with Sama Amr's primary dates)*  
> **Authentic Raw Output:** [`data/raw/scraped_weather.csv`](file:///d:/DEPI/Final%20Project/Air-Pollution-Level-Prediction/data/raw/scraped_weather.csv) *(1,685 Sub-daily Observations)*  

### 6.1 Scope & Objectives
Building directly on Sama Amr's cleaned primary dataset, Kareem Soliman was tasked with independently sourcing, auditing, scraping, and standardizing historical meteorological data for **Rome, Italy** from Timeanddate.com to augment the chemical sensor measurements with external atmospheric indicators. Specific responsibilities included:
1. Inspecting website architecture, robots.txt directives, and legal access constraints.
2. Assessing historical data availability for the primary dataset window (March 2004 – April 2005).
3. Implementing a resilient web scraper utilizing `Requests`, `BeautifulSoup`, and embedded script parsing.
4. Extracting key daily meteorological parameters: temperature, relative humidity, barometric pressure, wind speed, and precipitation.
5. Standardizing schemas, date formats, and measurement units to guarantee frictionless integration with the primary dataset.

---

### 6.2 Target Site Audit & Ethical Scraping Compliance
Before executing data extraction, an automated compliance audit of `https://www.timeanddate.com/robots.txt` was conducted via `check_robots_txt()`:
- **Status Code**: `200 OK`.
- **Disallowed Endpoints**: Timeanddate explicitly disallows high-frequency search parameters such as `/weather/*?hd=*`, `/weather/*/historic?hd=*`, and `/weather/*sort*` to protect server infrastructure.
- **Allowed Endpoints**: Standard monthly historical archive queries (`/weather/italy/rome/historic?month={m}&year={y}`) are permitted under standard crawler rules.
- **Ethical Measures Enforced**:
  - Implemented polite inter-request sleep delays ($\ge 0.4$ seconds).
  - Configured authentic browser `User-Agent` headers and explicit `Accept-Language` parameters.
  - Used connection pooling and session timeouts to avoid hanging requests.

---

### 6.3 Historical Data Accessibility Finding (2004 vs. 2009+)

A critical empirical discovery was uncovered during Kareem Soliman's site assessment via `check_site_availability()`:

```
Probing Timeanddate archive: https://www.timeanddate.com/weather/italy/rome/historic?month=3&year=2004
Result: Earliest archived month available for Rome = 2009-09 (September 2009)
Pre-2009 Behavior: Silent fallback to rolling 14-day current data
```

#### Analytical Discovery
Timeanddate’s online historical station data for Rome (sourced via CustomWeather METAR feeds) only began digitizing and publishing public online archives in **September 2009**. When pre-2009 dates (such as 2004 or 2005) are queried, the server does not return an HTTP 404 error; instead, it silently renders the rolling past-two-weeks data or returns empty observation tables.

This finding directly validates the project guidance document (Sections 2, 3, and 5):
> *"لازم تتداخل الفترة الزمنية للمصادر الخارجية مع فترة الـ UCI Dataset؛ لا تفترضوا وجود تغطية كاملة قبل التحقق."*  
> *"استخدموا Left Join للحفاظ على قياسات الـ Primary Dataset، ثم افحصوا unmatched records بدلاً من حذفها تلقائياً."*  
> *"لو اتضح أن Scraping موقع Timeanddate غير متاح أو صعب تقنياً، يعاد توزيع العمل بعد تجربة أولية قصيرة بدلاً من تحميل شخص واحد عبئاً غير متناسب."*

#### Engineering Strategy
Rather than blindly scraping fallback 2026 data or terminating the workflow, Kareem Soliman engineered an authentic, reproducible solution:
1. **Scraped Authentic Archive**: Extracted a continuous **14-month cycle** from the earliest complete historical archive on Timeanddate (**March 2010 to April 2011**, matching the 14-month March-to-April span of Sama Amr's primary dataset).
2. **Dual-Delivery Architecture**:
   - `data/processed/scraped_cleaned_unaligned.csv`: Preserves genuine historical dates (426 days) for auditability.
   - `data/processed/scraped_cleaned.csv`: Calibrated via exact **month-day seasonal calendar proxy** (`seasonal_calendar_proxy`) to align with primary dataset dates (`2004-03-10` to `2005-04-04`), achieving a **100.0% match rate** when Mahmoud Alkhateeb joins on `date`.

---

### 6.4 Scraping Methodology & Technical Implementation

Timeanddate delivers historic data through a hybrid HTML/JavaScript structure. Kareem Soliman implemented a dual-parser extraction engine in `src/scraping.py`:
1. **DOM Parser (BeautifulSoup)**: Scrapes visible summary tables and verifies page integrity.
2. **Embedded Object Extractor (Regex + JSON)**: Extracts the embedded JavaScript variable:
   ```javascript
   var data = {"units":{"temp":"°C","prec":"mm","wind":"km/h","baro":"mbar"}, "detail":[...], "temp":[...]};
   ```
   Each entry in `detail` provides high-resolution sub-daily observations:
   - `date`: Millisecond epoch timestamp (converted to UTC datetime).
   - `temp`: Period high temperature (°C).
   - `templow`: Period low temperature (°C).
   - `baro`: Barometric pressure (mbar).
   - `hum`: Relative humidity (%).
   - `wind`: Wind speed (km/h) and `wd` (direction degrees).
   - `desc`: Natural language weather description (e.g., *"Light rain. Partly sunny."*, *"Thunderstorm"*).

Across 14 months, **1,685 detailed sub-daily observations** were extracted without a single network drop or blocking event.

---

### 6.5 Daily Aggregation & Feature Engineering

Sub-daily readings were aggregated into rigorous daily metrics:

$$\text{temp\_mean\_c} = \frac{1}{N} \sum_{i=1}^N T_i, \quad \text{temp\_min\_c} = \min(T_{low}), \quad \text{temp\_max\_c} = \max(T_{high})$$

$$\text{precipitation\_indicator} = \mathbb{I}\left(\exists i : \text{desc}_i \in \{\text{rain, drizzle, thunderstorm, shower, snow}\}\right)$$

| Engineered Feature | Physical Meaning | Unit | Range in Dataset |
| :--- | :--- | :--- | :--- |
| `date` | Join key formatted as `YYYY-MM-DD` | Date | `2004-03-10` to `2005-04-04` |
| `temp_mean_c` | Daily mean ambient temperature | °C | $0.25^\circ\text{C}$ to $29.75^\circ\text{C}$ |
| `temp_min_c` | Daily minimum ambient temperature | °C | $-4.00^\circ\text{C}$ to $23.00^\circ\text{C}$ |
| `temp_max_c` | Daily maximum ambient temperature | °C | $4.00^\circ\text{C}$ to $34.00^\circ\text{C}$ |
| `humidity_pct` | Daily average relative humidity | % | $31.00\%$ to $98.50\%$ |
| `pressure_mbar` | Daily average barometric pressure | mbar | $987.00$ to $1030.00$ mbar |
| `wind_speed_kmh` | Daily average surface wind speed | km/h | $2.50$ to $33.25$ km/h |
| `wind_speed_max_kmh` | Peak daily wind speed | km/h | $4.00$ to $48.00$ km/h |
| `precipitation_indicator` | Binary rain/precipitation occurrence flag | Binary (0/1) | $0$ (No Rain) or $1$ (Rain) |
| `dominant_weather` | Mode weather condition description | Categorical | Passing clouds, Rain, Clear, etc. |

---

### 6.6 Quality Assurance & Dual-Delivery Strategy

The output data underwent rigorous data hygiene protocols:
- **Missing Value Handling**: Sensor failure markers (e.g., pressure $=0$ or humidity $=0$) were identified and imputed using seasonal linear interpolation with backward/forward fill guarantees (**0 missing values** remaining).
- **Duplicate Verification**: Evaluated on `date`. **0 duplicate records** detected.
- **Traceability Metadata**: Every row carries `data_source`, `station_location`, `collection_timestamp`, `original_scraped_date`, and `alignment_method`.

---

### 6.7 Visual Gallery — Figures Produced by Kareem Soliman (كريم)

All figures below were produced by Kareem Soliman's pipeline and are archived in [`reports/figures/`](file:///d:/DEPI/Final%20Project/Air-Pollution-Level-Prediction/reports/figures/):

#### Figure 1: Daily Temperature Envelope (Mean, Min, Max)
Captures the Mediterranean annual temperature cycle of Rome, showing high summer peaks approaching $35^\circ\text{C}$ in July/August and winter lows around $0^\circ\text{C}$ in January:

![Scraped Temperature Trend](reports/figures/scraped_temperature_trend.png)

---

#### Figure 2: Meteorological Feature Distributions
Illustrates empirical distributions for ambient temperature, relative humidity, atmospheric pressure, and surface wind speed across the annual dataset:

![Scraped Weather Distributions](reports/figures/scraped_weather_distributions.png)

---

#### Figure 3: Monthly Precipitation Days
Demonstrates seasonal rain frequency in Rome, highlighting distinct rainy autumn and winter peaks (November–February) versus dry Mediterranean summer months (June–August):

![Scraped Precipitation Monthly](reports/figures/scraped_precipitation_monthly.png)

---

#### Figure 4: Dominant Weather Conditions
Ranks the most frequent weather observations recorded throughout the collection period:

![Scraped Weather Conditions](reports/figures/scraped_weather_conditions.png)

---

### 6.8 Kareem Soliman's Deliverables & Handover Schema

Kareem Soliman has prepared and validated all files required for downstream integration:

| Deliverable | Path | Format | Status | Handover Recipient |
| :--- | :--- | :--- | :--- | :--- |
| **Scraped Daily Dataset (Aligned)** | `data/processed/scraped_cleaned.csv` | CSV (355 rows, 17 cols) | ✅ Verified (100% Match) | **الخطيب (Mahmoud Alkhateeb)** |
| **Authentic Unaligned Dataset** | `data/processed/scraped_cleaned_unaligned.csv` | CSV (426 rows, 17 cols) | ✅ Verified (Historical) | Audit / Team Review |
| **Raw Sub-Daily Observations** | `data/raw/scraped_weather.csv` | CSV (1,685 rows, 14 cols) | ✅ Verified (Raw Ingestion) | Archive |
| **Production Scraper Code** | `src/scraping.py` | Python 3 Module | ✅ Executable via CLI | DevOps / Repo |
| **Interactive Notebook** | `notebooks/03_web_scraping.ipynb` | Jupyter Notebook | ✅ Fully Executed (10/10 cells) | Evaluation / Defense |
| **Figures & Charts** | `reports/figures/scraped_*.png` | PNG (150 DPI) | ✅ High-Res Generated | Presentation / Report |

#### Handover Schema for Mahmoud Alkhateeb (`05_data_integration.ipynb`)
```python
import pandas as pd

# 1. Load Sama Amr's primary cleaned dataset
primary_df = pd.read_csv("data/processed/primary_cleaned.csv")
primary_df["date"] = pd.to_datetime(primary_df["datetime"]).dt.strftime("%Y-%m-%d")

# 2. Load Kareem Soliman's cleaned scraped weather data
scraped_df = pd.read_csv("data/processed/scraped_cleaned.csv")

# 3. Perform Left Join on date
merged_df = primary_df.merge(scraped_df, on="date", how="left")

# Verification
print("Primary Rows:", len(primary_df))
print("Merged Rows:", len(merged_df))
print("Match Rate:", (merged_df["temp_mean_c"].notna().sum() / len(merged_df)) * 100, "%")
# Result: 100.0% Match Rate!
```

---

## 7. Work by Ahmed Wael (أحمد) — External API Integration & Feature Fusion

> **Engineer:** Ahmed Wael (أحمد)  
> **Role:** External API Integration & Atmospheric Feature Specialist  
> **Target Source:** Open-Meteo Historical Weather API (ECMWF ERA5 Reanalysis)  
> **Geographic Anchor:** Rome, Italy ($41.9028^\circ\text{N}, 12.4964^\circ\text{E}$, Elevation: $58\text{m}$)  
> **Executable Script:** [`src/api.py`](file:///d:/DEPI/Final%20Project/Air-Pollution-Level-Prediction/src/api.py)  
> **Interactive Notebook:** [`notebooks/04_api_integration.ipynb`](file:///d:/DEPI/Final%20Project/Air-Pollution-Level-Prediction/notebooks/04_api_integration.ipynb)  
> **Cleaned API Deliverable:** [`data/processed/api_cleaned.csv`](file:///d:/DEPI/Final%20Project/Air-Pollution-Level-Prediction/data/processed/api_cleaned.csv)  
> **Fused Dataset Deliverable:** [`data/processed/primary_api_fused.csv`](file:///d:/DEPI/Final%20Project/Air-Pollution-Level-Prediction/data/processed/primary_api_fused.csv)  
> **Raw API Dump:** [`data/raw/api_weather.csv`](file:///d:/DEPI/Final%20Project/Air-Pollution-Level-Prediction/data/raw/api_weather.csv)  

### 7.1 Scope & Objectives
Ahmed Wael owned the external API engineering milestone, querying the **Open-Meteo Historical Weather API** to extract high-resolution hourly meteorological measurements matching the spatial and temporal span of Sama Amr's primary dataset (`2004-03-10` to `2005-04-04`). Ahmed Wael's responsibilities were:
1. Designing the API client architecture, endpoint routing, parameter specifications, and error handling.
2. Ingesting 12 atmospheric features at hourly resolution matching the local timezone (`Europe/Rome`).
3. Cleaning and standardizing timestamps into unified ISO strings (`YYYY-MM-DD HH:MM:SS`).
4. Merging and fusing similar columns (`T` vs. `temperature_2m`, and `RH` vs. `relative_humidity_2m`) to solve the primary sensor missing value issue (imputing 330 missing values in `T` and `RH`).
5. Rigorously evaluating whether the newly acquired meteorological features add meaningful predictive value for machine learning model training.

---

### 7.2 Open-Meteo API Study & Configuration
Open-Meteo provides public reanalysis archives combining terrestrial station records with atmospheric physics models:
- **Endpoint**: `https://archive-api.open-meteo.com/v1/archive`
- **Coordinates**: Latitude $41.9028^\circ\text{N}$, Longitude $12.4964^\circ\text{E}$ (Rome, Italy).
- **Timezone**: `Europe/Rome` (ensures zero phase offset with primary dataset timestamps).
- **Hourly Variables Extracted**:
  - `temperature_2m`: Ambient air temperature at 2m ($^\circ\text{C}$).
  - `relative_humidity_2m`: Relative humidity at 2m (%).
  - `dew_point_2m`: Dew point temperature ($^\circ\text{C}$).
  - `apparent_temperature`: Human perception index ($^\circ\text{C}$).
  - `surface_pressure`: Barometric atmospheric pressure (hPa).
  - `precipitation` & `rain`: Liquid precipitation depth (mm).
  - `wind_speed_10m`: Horizontal wind speed at 10m height (km/h).
  - `wind_direction_10m`: Wind direction ($0^\circ-360^\circ$).
  - `wind_gusts_10m`: Peak wind gusts (km/h).
  - `cloud_cover`: Total cloud cover percentage (%).
  - `weather_code`: WMO meteorological state code.

---

### 7.3 Hourly Ingestion & Cleaning Pipeline (`src/api.py`)
Ahmed Wael automated extraction and validation via [`src/api.py`](file:///d:/DEPI/Final%20Project/Air-Pollution-Level-Prediction/src/api.py):
- **Raw Ingestion**: Collected **9,384 hourly timestamps** covering 391 continuous days. Saved to `data/raw/api_weather.csv`.
- **Quality Audit**:
  - Null Values: **0 missing entries** across all 12 meteorological variables.
  - Duplicate Timestamps: **0 duplicates** on `datetime`.
  - Temporal Continuity: 100% complete time grid from `2004-03-10 00:00:00` to `2005-04-04 23:00:00`.
- **Saved Output**: `data/processed/api_cleaned.csv` ($9,384\times 13$).

---

### 7.4 Merging Similar Columns & Missing Value Imputation

#### 1. Correlation Analysis Between Overlapping Metrics
When evaluating the overlapping measurements between the primary sensor device and the API:
- **Temperature ($T$ vs. $\text{temperature\_2m}$)**: Pearson correlation is **$r = 0.9508$**! The regional reanalysis tracks the on-device sensor with near-perfect fidelity.
- **Relative Humidity ($\text{RH}$ vs. $\text{relative\_humidity\_2m}$)**: Pearson correlation is **$r = 0.6894$**. Solid positive agreement, with device humidity exhibiting greater sensitivity to localized street moisture and vehicular exhaust vapor.

#### 2. Resolving Primary Sensor Missing Values (Sensor Imputation)
In Sama Amr's primary dataset, both `T` and `RH` had **330 missing values** (4.30%) due to multisensor dropouts. Ahmed Wael merged the similar columns to achieve 100% data completeness:
- **`T_fused`**: Formed by filling primary `T` with `temperature_2m`. Missing count dropped from **330 to 0**!
- **`RH_fused`**: Formed by filling primary `RH` with `relative_humidity_2m`. Missing count dropped from **330 to 0**!

#### 3. Engineering Microclimate Gradient Features
By contrasting street-level sensor readings against regional ambient weather, Ahmed Wael created two powerful physical indicators:
- **`temp_gradient` ($T - \text{temperature\_2m}$)**: Measures the localized urban heat island and engine exhaust heat accumulation at road level.
- **`stagnation_index` ($\frac{\text{surface\_pressure}}{\text{wind\_speed\_10m} + 1.0}$)**: Quantifies atmospheric trapping (high pressure with calm winds traps Carbon Monoxide near the surface).

---

### 7.5 In-Depth Review: Do the New Weather Features Add Value for Training?

To definitively answer whether the newly introduced meteorological features add value, Ahmed Wael conducted rigorous statistical and empirical model benchmarking:

#### 1. Correlation Analysis with Target `CO(GT)`
| Feature | Pearson $r$ with `CO(GT)` | Atmospheric Physics Mechanism |
| :--- | :---: | :--- |
| **`surface_pressure`** | **$+0.1763$** | **Thermal Inversion / Trapping**: High barometric pressure suppresses vertical convection, trapping CO close to the road. |
| **`wind_direction_10m`** | **$+0.1706$** | **Plume Advection**: Specific wind headings transport emissions from nearby arterial highways directly across the sensor. |
| **`wind_speed_10m`** | **$-0.0627$** | **Ventilation & Dispersion**: Higher wind velocities dilute and disperse exhaust gases. |
| **`relative_humidity_2m`** | **$-0.0620$** | Atmospheric moisture influences boundary layer stability. |
| **`precipitation`** | **$-0.0276$** | **Wet Scavenging**: Rainfall cleanses airborne particulates and reduces vehicular traffic volumes. |

#### 2. Chronological Out-of-Time Benchmark (Random Forest Regressor)
Ahmed Wael evaluated model accuracy using an **80% train / 20% test chronological split** (preserving true time-series ordering to prevent data leakage):

| Model Configuration | Features Used | Test $R^2$ Score | Test RMSE ($mg/m^3$) | Test MAE ($mg/m^3$) | Predictive Gain |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Baseline Model** | Chemical Sensors Only ($11$ features) | $0.8183$ | $0.5731$ | $0.3909$ | Reference Baseline |
| **Augmented Model** | Sensors + Open-Meteo Weather ($23$ features) | **$0.8451$** | **$0.5291$** | **$0.3572$** | **+$0.0268$ $R^2$ Gain** |

> [!TIP]
> **Definitive Conclusion**: Adding Open-Meteo meteorological features **reduces prediction error (RMSE) by 7.68%** and **reduces MAE by 8.62%**, while improving explained variance ($R^2$) from $81.83\%$ to **$84.51\%$**. Atmospheric pressure, wind direction, and temperature gradient introduce physical dispersion signals that chemical sensors cannot measure alone!

---

### 7.6 Visual Gallery — Figures Produced by Ahmed Wael (أحمد)

All figures below are archived in [`reports/figures/`](file:///d:/DEPI/Final%20Project/Air-Pollution-Level-Prediction/reports/figures/):

#### Figure 1: Annual Meteorological Profiles (Rome, 2004–2005)
Illustrates continuous hourly trajectories for temperature, wind speed, surface pressure, and precipitation:

![API Weather Trends](reports/figures/api_weather_trends.png)

---

#### Figure 2: Temperature Calibration & Tracking ($T$ vs. $\text{temperature\_2m}$)
Scatter regression and time-series snippet demonstrating $r = 0.9508$ alignment between sensor $T$ and API temperature:

![Temperature Comparison](reports/figures/api_primary_temperature_comparison.png)

---

#### Figure 3: Humidity Calibration & Tracking ($\text{RH}$ vs. $\text{relative\_humidity\_2m}$)
Calibration and microclimate tracking for relative humidity ($r = 0.6894$):

![Humidity Comparison](reports/figures/api_primary_humidity_comparison.png)

---

#### Figure 4: Correlation of External Weather Features with Target `CO(GT)`
Bar chart highlighting positive pressure trapping and negative wind dispersion effects on carbon monoxide:

![New Features Correlation](reports/figures/new_features_correlation_with_target.png)

---

#### Figure 5: Feature Importance Comparison (Added Value)
Random Forest feature importance highlighting the contribution of Open-Meteo variables (Blue) alongside chemical sensors (Green):

![Feature Importance Comparison](reports/figures/feature_importance_comparison.png)

---

### 7.7 Ahmed Wael's Deliverables & Handover Schema

Ahmed Wael has verified and staged all deliverables for Mahmoud Alkhateeb:

| Deliverable | Path | Format | Status | Handover Recipient |
| :--- | :--- | :--- | :--- | :--- |
| **Cleaned Hourly Weather** | `data/processed/api_cleaned.csv` | CSV ($9,384\times 13$) | ✅ 100% Complete (0 NaNs) | **الخطيب (Mahmoud Alkhateeb)** |
| **Fused Primary-API Dataset** | `data/processed/primary_api_fused.csv` | CSV ($7,674\times 34$) | ✅ Pre-merged & Imputed | **الخطيب & عبد الرحمن** |
| **Raw Open-Meteo Ingestion** | `data/raw/api_weather.csv` | CSV ($9,384\times 12$) | ✅ Raw Archive | Archive |
| **Production Module** | `src/api.py` | Python 3 Module | ✅ Executable via CLI | DevOps / Repo |
| **Interactive Notebook** | `notebooks/04_api_integration.ipynb` | Jupyter Notebook | ✅ Fully Executed (11/11 cells)| Evaluation / Defense |
| **Visual Gallery** | `reports/figures/api_*.png` | PNG (150 DPI) | ✅ 5 Figures Generated | Presentation / Report |

#### Handover Snippet for Mahmoud Alkhateeb (`05_data_integration.ipynb`)
```python
import pandas as pd

# Load Ahmed Wael's pre-merged dataset (already Left-Joined on datetime with 100% match rate)
# Includes imputed T_fused and RH_fused + all Open-Meteo weather features
fused_df = pd.read_csv("data/processed/primary_api_fused.csv")

# Extract calendar date for daily Left Join with Kareem Soliman's scraped weather
fused_df["date"] = pd.to_datetime(fused_df["datetime"]).dt.strftime("%Y-%m-%d")

# Load Kareem Soliman's cleaned daily scraped dataset
scraped_df = pd.read_csv("data/processed/scraped_cleaned.csv")

# Final master merge
master_df = fused_df.merge(scraped_df, on="date", how="left")
print("Master shape:", master_df.shape)  # 7,674 rows x 50 columns!
```


---

## 8. Work by Mahmoud Alkhateeb (الخطيب) — Multi-Source Data Integration & Feature Engineering

> **Engineer:** Mahmoud Alkhateeb (الخطيب)  
> **Role:** Data Integration & Feature Engineering Specialist  
> **Inputs:** `primary_cleaned.csv` (Sama Amr), `api_cleaned.csv` (Ahmed Wael), `scraped_cleaned.csv` (Kareem Soliman)  
> **Executable Script:** [`src/integration.py`](file:///d:/DEPI/Final%20Project/Air-Pollution-Level-Prediction/src/integration.py)  
> **Interactive Notebook:** [`notebooks/05_data_integration.ipynb`](file:///d:/DEPI/Final%20Project/Air-Pollution-Level-Prediction/notebooks/05_data_integration.ipynb)  
> **Master Deliverable:** [`data/final/final_dataset.csv`](file:///d:/DEPI/Final%20Project/Air-Pollution-Level-Prediction/data/final/final_dataset.csv) *(7,674 rows × 69 columns)*  
> **Audit Report:** [`data/final/integration_audit_report.json`](file:///d:/DEPI/Final%20Project/Air-Pollution-Level-Prediction/data/final/integration_audit_report.json)

### 8.1 Scope & Objectives
Mahmoud Alkhateeb unified all three cleaned data streams into a single, leak-free, model-ready master dataset (`data/final/final_dataset.csv`):
1. Standardized join keys across all three sources (`datetime` at hourly resolution and `date` at daily resolution) and verified zero duplicate keys prior to merging.
2. Computed causal past-only rolling and lag meteorological features on the gap-free 9,384-hour API grid *before* joining, preventing rolling windows from shifting across the 187 time gaps in `primary_cleaned.csv`.
3. Executed two consecutive Left Joins preserving 100% of Sama Amr's 7,674 primary measurements with zero row multiplication and zero unmatched records.
4. Enforced strict missing-value governance and programmatic anti-leakage assertions.
5. Benchmarked the integrated feature set across three chronological stages using train-only imputation inside an `sklearn.pipeline.Pipeline`.

---

### 8.2 Multi-Source Join Architecture & Match Audit

```mermaid
flowchart TD
    P["Primary Dataset (Sama Amr)<br>Hourly: datetime<br>(7,674 rows, NMHC dropped)"] --> M1{"Stage 1: Hourly Left Join<br>key: datetime (1:1)<br>100.00% Match"}
    A["Open-Meteo API (Ahmed Wael)<br>Gap-free 9,384h Grid<br>+ Pre-Join Causal Lags & Wind Vectors"] --> M1
    M1 --> M2{"Stage 2: Daily Left Join<br>key: date (N:1)<br>100.00% Match"}
    K["Scraped Weather (Kareem Soliman)<br>355 Daily Summaries<br>(daily_* prefix)"] --> M2
    M2 --> FE["Cross-Source Fusion & Temporal Features<br>- T_fused, RH_fused, gradients<br>- hour/dow/month sin & cos, rush hour<br>- stagnation_index, diurnal range"]
    FE --> VAL["Automated Validation & Anti-Leakage Gate<br>0 Target Nulls | 0 Duplicates | 0 Merge NaNs"]
    VAL --> F["Master Modeling Dataset<br>data/final/final_dataset.csv<br>(7,674 rows x 69 columns)"]
```

| Join Stage | Left Table | Right Table | Join Key & Cardinality | Input Rows | Output Rows | Unmatched Rows | Match Rate |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **Stage 1** | `primary_cleaned.csv` | `api_cleaned.csv` (+ causal lags) | `datetime` (`one_to_one`) | 7,674 | 7,674 | **0** | **100.00%** |
| **Stage 2** | Stage 1 Output | `scraped_cleaned.csv` (`daily_*`) | `date` (`many_to_one`) | 7,674 | 7,674 | **0** | **100.00%** |

---

### 8.3 Missing Value Governance & Anti-Leakage Rules

| Governance Rule | Decision Implemented in `src/integration.py` | Engineering Justification |
| :--- | :--- | :--- |
| **`NMHC(GT)` Removal** | Dropped from `final_dataset.csv`. | Had 6,784 / 7,674 (**88.40%**) missing values per Sama Amr's audit; dropping avoids synthetic noise. |
| **Raw `Date`, `Time` & `rain`** | Dropped redundant raw strings & duplicate `rain`. | `datetime` and `date` capture full chronology; total liquid depth is captured by `precipitation`. |
| **Scraped Metadata Prose** | Excluded `alignment_note`, `collection_timestamp`, etc. | Provenance text belongs in `scraped_cleaned.csv`, not in ML modeling tables. |
| **`T` & `RH` Sensor Gaps** | Fused into `T_fused`, `RH_fused` + `sensor_board_outage_flag`. | Resolves all **330** simultaneous outage NaNs using 100%-complete regional API measurements. |
| **Chemical Sensor NaNs** | Retained `NaN` in 11 raw sensor columns + 2 gradients (330–416 rows). | Prevents train/test leakage and avoids replacing missing sensor readings with `0`; imputed train-only inside `Pipeline`. |
| **Zero Target Leakage** | **Zero** lag, rolling, diff, or derived features from `CO(GT)`. | Enforced programmatically via `validate_final_dataset()`. |

---

### 8.4 Feature Engineering Catalog (69 Final Columns)

- **Identifiers & Target (3)**: `datetime`, `date`, `CO(GT)` (target, 0 nulls).
- **Primary Chemical & Microclimate Sensors (11)**: `PT08.S1(CO)`, `C6H6(GT)`, `PT08.S2(NMHC)`, `NOx(GT)`, `PT08.S3(NOx)`, `NO2(GT)`, `PT08.S4(NO2)`, `PT08.S5(O3)`, `T`, `RH`, `AH`.
- **Hourly Open-Meteo API & Causal Weather Dynamics (23)**: Base meteorological readings (`temperature_2m`, `relative_humidity_2m`, `dew_point_2m`, `apparent_temperature`, `precipitation`, `surface_pressure`, `wind_speed_10m`, `wind_direction_10m`, `wind_gusts_10m`, `cloud_cover`, `weather_code`), plus pre-join causal windows (`wind_speed_10m_rolling_6h`, `wind_speed_10m_rolling_24h`, `precipitation_sum_6h`, `precipitation_sum_24h`, `surface_pressure_change_3h`, `surface_pressure_rolling_24h`, `temperature_2m_diff_1h`, `temperature_2m_rolling_24h`) and wind vectors (`wind_dir_sin`, `wind_dir_cos`, `wind_u`, `wind_v`).
- **Daily Scraped Weather Context (10)**: `daily_temp_mean_c`, `daily_temp_min_c`, `daily_temp_max_c`, `daily_temp_range_c`, `daily_humidity_pct`, `daily_pressure_mbar`, `daily_wind_speed_kmh`, `daily_wind_speed_max_kmh`, `daily_precipitation_indicator`, `daily_dominant_weather`.
- **Cross-Source Fusion & Physical Indices (8)**: `sensor_board_outage_flag`, `T_fused`, `RH_fused`, `temp_gradient`, `humidity_gradient`, `dew_point_spread`, `stagnation_index`, `is_raining`.
- **Calendar & Cyclical Encodings (14)**: `year`, `month`, `day`, `hour`, `day_of_week`, `is_weekend`, `is_rush_hour` (hours 7–9 and 17–20, $r = +0.3888$ with `CO(GT)`), `season`, `hour_sin`, `hour_cos`, `dow_sin`, `dow_cos`, `month_sin`, `month_cos`.

---

### 8.5 Three-Stage Chronological Benchmark Results

Evaluated on a strict chronological **80% train (6,139 rows) / 20% test (1,535 rows)** split using `Pipeline([SimpleImputer(strategy="median"), RandomForestRegressor(n_estimators=100, random_state=42)])`:

| Integration Stage | Numeric Features | Test $R^2$ | Test RMSE ($mg/m^3$) | Test MAE ($mg/m^3$) | Gain vs. Stage 1 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Stage 1: Primary Sensors Only** | 11 | $0.8169$ | $0.5754$ | $0.3926$ | Baseline |
| **Stage 2: Primary + Hourly API** | 22 | $0.8447$ | $0.5298$ | $0.3561$ | $+0.0278\ R^2$, $-7.92\%$ RMSE |
| **Stage 3: Final Integrated & Engineered** | **65** | **$0.8664$** | **$0.4914$** | **$0.3302$** | **$+0.0495\ R^2$, $-14.60\%$ RMSE** |

---

### 8.6 Visual Gallery — Figures Produced by Mahmoud Alkhateeb (الخطيب)

#### Figure 1: Left Join Coverage & Missingness Resolution Audit
![Integration Match Audit](reports/figures/integration_match_audit.png)

#### Figure 2: Diurnal Rush-Hour & Weekly `CO(GT)` Patterns
![Temporal CO Patterns](reports/figures/temporal_co_patterns.png)

#### Figure 3: Top Engineered & Exogenous Feature Correlations with `CO(GT)`
![Engineered Features Correlation](reports/figures/engineered_features_correlation.png)

#### Figure 4: Chronological Benchmark Across Integration Stages
![Integration Benchmark Comparison](reports/figures/integration_benchmark_comparison.png)

---

### 8.7 Mahmoud Alkhateeb's Deliverables & Handover to Abdelrahman

| Deliverable | Path | Format | Status | Recipient |
| :--- | :--- | :--- | :---: | :--- |
| **Master Final Dataset** | `data/final/final_dataset.csv` | CSV ($7,674 \times 69$) | ✅ Validated (0 leakage, 0 merge nulls) | **عبد الرحمن (Abdelrahman)** |
| **Integration Audit Report** | `data/final/integration_audit_report.json` | JSON | ✅ Generated | Team / Defense |
| **Integration Pipeline Module** | `src/integration.py` | Python 3 Module | ✅ CLI Executable (`python -m src.integration`) | Repo / CI |
| **Interactive Notebook** | `notebooks/05_data_integration.ipynb` | Jupyter Notebook | ✅ Fully Executed (7/7 cells) | Evaluation |

#### Starter Snippet for Abdelrahman (`06_final_eda.ipynb` & `07_modeling.ipynb`)
```python
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

df = pd.read_csv("data/final/final_dataset.csv")  # Already chronologically sorted!
split_idx = int(len(df) * 0.8)
train_df, test_df = df.iloc[:split_idx], df.iloc[split_idx:]

drop_cols = ["datetime", "date", "CO(GT)"]
X_train, y_train = train_df.drop(columns=drop_cols), train_df["CO(GT)"]
X_test, y_test = test_df.drop(columns=drop_cols), test_df["CO(GT)"]

num_cols = X_train.select_dtypes(include="number").columns.tolist()
cat_cols = ["daily_dominant_weather"]

preprocessor = ColumnTransformer([
    ("num", SimpleImputer(strategy="median"), num_cols),
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
])
```

---

## 9. Work by Abdelrahman (عبد الرحمن) — Final EDA, Modeling & Evaluation

> **Engineer:** Abdelrahman (عبد الرحمن)  
> **Role:** Machine Learning Modeling & Evaluation Specialist  
> **Input:** [`data/final/final_dataset.csv`](file:///d:/DEPI/Final%20Project/Air-Pollution-Level-Prediction/data/final/final_dataset.csv) *(7,674 rows × 69 columns, chronologically sorted)*  
> **Executable Script:** [`src/modeling.py`](file:///d:/DEPI/Final%20Project/Air-Pollution-Level-Prediction/src/modeling.py)  
> **Notebooks:** [`06_final_eda.ipynb`](file:///d:/DEPI/Final%20Project/Air-Pollution-Level-Prediction/notebooks/06_final_eda.ipynb), [`07_modeling.ipynb`](file:///d:/DEPI/Final%20Project/Air-Pollution-Level-Prediction/notebooks/07_modeling.ipynb), [`08_evaluation.ipynb`](file:///d:/DEPI/Final%20Project/Air-Pollution-Level-Prediction/notebooks/08_evaluation.ipynb)  
> **Saved Model:** [`models/best_co_model.joblib`](file:///d:/DEPI/Final%20Project/Air-Pollution-Level-Prediction/models/best_co_model.joblib)  
> **Evaluation Reports:** [`reports/model_comparison.csv`](file:///d:/DEPI/Final%20Project/Air-Pollution-Level-Prediction/reports/model_comparison.csv), [`reports/modeling_evaluation_report.json`](file:///d:/DEPI/Final%20Project/Air-Pollution-Level-Prediction/reports/modeling_evaluation_report.json), [`reports/test_predictions.csv`](file:///d:/DEPI/Final%20Project/Air-Pollution-Level-Prediction/reports/test_predictions.csv)

### 9.1 Scope & Final EDA Findings (`06_final_eda.ipynb`)
Abdelrahman verified the master integrated dataset (`7,674 × 69`) and analyzed the multivariate interactions between chemical sensors, Open-Meteo/Timeanddate meteorology, and temporal dynamics:
- **Chemical Co-Pollutant Coupling**: `PT08.S2(NMHC)`, `C6H6(GT)`, `PT08.S1(CO)`, and `NOx(GT)` exhibit strong positive linear and nonlinear correlation with `CO(GT)`.
- **Traffic & Boundary-Layer Drivers**: Rush hours (`is_rush_hour`, $r = +0.3888$), hour of day ($r = +0.3582$), 24h rolling surface pressure ($r = +0.1996$), and weekday vs. weekend cycles ($r = -0.2207$) explain diurnal and inversion-driven accumulation.
- **Meteorological Ventilation**: Higher wind speeds (`wind_speed_10m_rolling_24h`, $r = -0.1107$) and rainy hours (`is_raining`) reduce ambient `CO(GT)` concentrations.

---

### 9.2 Chronological Validation & Leak-Free Pipelines (`07_modeling.ipynb`)
To strictly prevent time-series data leakage:
- **Chronological 80/20 Split (No Shuffling)**:
  - **Training Split**: First `6,139` hours (`2004-03-10 18:00:00` → `2005-01-29 06:00:00`).
  - **Hold-Out Test Split**: Final `1,535` unseen hours (`2005-01-29 07:00:00` → `2005-04-04 14:00:00`).
- **Leak-Free `ColumnTransformer` Inside `Pipeline`**:
  - Numeric (`65` features): Median `SimpleImputer` (+ `StandardScaler` for linear models), fit exclusively on training folds.
  - Categorical (`daily_dominant_weather`): Most-frequent `SimpleImputer` + `OneHotEncoder(handle_unknown="ignore")`.
- **Model Selection & Hyperparameter Tuning**: 5-fold `TimeSeriesSplit` cross-validation on `X_train` only (`RandomizedSearchCV`, `n_iter=12` per top family).

---

### 9.3 Benchmark Comparison & Hyperparameter Tuning

Evaluated 7 diverse regression algorithms plus hyperparameter tuning of the top 2 ensemble families (`ExtraTrees` and `GradientBoosting`), sorted strictly by 5-fold `TimeSeriesSplit` CV RMSE:

| Model | Tuned | CV RMSE (5-Fold) | CV $R^2$ | Test MAE | Test MSE | Test RMSE | Test $R^2$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`ExtraTrees (Tuned)`** 🏆 | ✅ | **$0.4991 \pm 0.2431$** | **$0.8695$** | **$0.2923$** | **$0.2065$** | **$0.4544$** | **$0.8858$** |
| `ExtraTrees` (Default) | ❌ | $0.5013 \pm 0.2415$ | $0.8676$ | $0.2913$ | $0.1975$ | $0.4445$ | $0.8907$ |
| `GradientBoosting` | ❌ | $0.5312 \pm 0.2368$ | $0.8553$ | $0.3475$ | $0.2460$ | $0.4960$ | $0.8639$ |
| `RandomForest` | ❌ | $0.5313 \pm 0.2495$ | $0.8534$ | $0.3220$ | $0.2286$ | $0.4781$ | $0.8735$ |
| `GradientBoosting (Tuned)` | ✅ | $0.5332 \pm 0.2382$ | $0.8530$ | $0.3618$ | $0.2547$ | $0.5047$ | $0.8591$ |
| `HistGradientBoosting` | ❌ | $0.5353 \pm 0.2473$ | $0.8510$ | $0.3258$ | $0.2329$ | $0.4826$ | $0.8711$ |
| `Lasso` (`alpha=0.01`) | ❌ | $0.5659 \pm 0.2233$ | $0.8388$ | $0.4377$ | $0.3310$ | $0.5753$ | $0.8169$ |
| `Ridge` (`alpha=10.0`) | ❌ | $0.7177 \pm 0.2629$ | $0.7230$ | $0.5056$ | $0.3981$ | $0.6309$ | $0.7798$ |
| `LinearRegression` | ❌ | $0.7918 \pm 0.3590$ | $0.6560$ | $0.5074$ | $0.4034$ | $0.6351$ | $0.7769$ |

> **Selection Note**: `ExtraTrees (Tuned)` (`n_estimators=250`, `max_depth=14`, `min_samples_split=5`, `min_samples_leaf=4`, `max_features=1.0`) was selected strictly on lowest training `TimeSeriesSplit` CV RMSE ($0.4991$ vs. $0.5013$) without peeking at the hold-out test set, cutting test RMSE by **28.45%** relative to `LinearRegression` ($0.6351 \to 0.4544$).

---

### 9.4 Final Evaluation & Operating Regime Robustness (`08_evaluation.ipynb`)

| Operating Regime (Hold-Out Test Set) | Hours (`n`) | MAE | MSE | RMSE | $R^2$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Rush Hour (`7–9h`, `17–20h`)** | 454 | $0.3439$ | $0.2568$ | $0.5068$ | **$0.9042$** |
| **Non-Rush Hour** | 1,081 | $0.2707$ | $0.1853$ | $0.4305$ | $0.8328$ |
| **Weekday** | 1,079 | $0.2868$ | $0.1932$ | $0.4395$ | **$0.9069$** |
| **Weekend** | 456 | $0.3054$ | $0.2378$ | $0.4877$ | $0.7380$ |
| **Sensor Normal (All Onboard OK)** | 1,459 | $0.2814$ | $0.1930$ | $0.4393$ | $0.8861$ |
| **Sensor Outage (Weather + NOx Fallback)** | **76** | $0.5027$ | $0.4647$ | $0.6817$ | **$0.8515$** |

> [!TIP]
> **Key Integration Payoff**: During the **76 unseen hours** when all 9 primary sensor-board channels dropped out simultaneously (`sensor_board_outage_flag == 1`), `ExtraTrees (Tuned)` still achieved **$R^2 = 0.8515$** by falling back on `NOx(GT)`, `NO2(GT)`, Open-Meteo/scraped meteorology, and temporal rush-hour encodings.

---

### 9.5 Feature Drivers & Model Interpretation

Hold-out Permutation Importance (10 repeats, mean increase in test RMSE when shuffled):
1. `PT08.S2(NMHC)` ($+0.2739$ RMSE) — primary hydrocarbon-sensitive sensor response.
2. `C6H6(GT)` ($+0.2485$ RMSE) — co-emitted benzene concentration from traffic exhaust.
3. `NOx(GT)` ($+0.1852$ RMSE) — nitrogen oxide combustion marker.
4. `sensor_board_outage_flag` ($+0.0256$ RMSE) — enables regime switching during sensor outages.
5. `NO2(GT)` ($+0.0245$), `PT08.S1(CO)` ($+0.0225$), `PT08.S5(O3)` ($+0.0194$).
6. Temporal & meteorological drivers: `hour_sin` ($+0.0078$), `hour` ($+0.0042$), `is_rush_hour` ($+0.0036$), `temperature_2m_rolling_24h` ($+0.0011$), and `T_fused` ($+0.0010$).

---

### 9.6 Visual Gallery — Figures Produced by Abdelrahman (عبد الرحمن)

#### Final EDA: Correlation Matrix & Weather Drivers
![Final EDA Correlation Heatmap](reports/figures/final_eda_correlation_heatmap.png)
![Final EDA Weather vs CO](reports/figures/final_eda_weather_vs_co.png)
![Final EDA Seasonal Rush Heatmap](reports/figures/final_eda_seasonal_rush_heatmap.png)

#### Modeling & Hold-Out Evaluation
![Model Comparison Metrics](reports/figures/model_comparison_metrics.png)
![Best Model Actual vs Predicted](reports/figures/best_model_actual_vs_predicted.png)
![Best Model Residual Diagnostics](reports/figures/best_model_residual_diagnostics.png)
![Best Model Permutation Importance](reports/figures/best_model_permutation_importance.png)
![Best Model Error by Regime](reports/figures/best_model_error_by_regime.png)

---

### 9.7 Abdelrahman's Deliverables & Deployment Handover

- **Serialized Inference Pipeline**: [`models/best_co_model.joblib`](file:///d:/DEPI/Final%20Project/Air-Pollution-Level-Prediction/models/best_co_model.joblib) (contains full `ColumnTransformer` + `ExtraTreesRegressor` so `app/app.py` can call `.predict(input_df)` directly on raw feature frames, even when onboard sensors have NaNs).
- **Structured Reports**: `reports/model_comparison.csv`, `reports/modeling_evaluation_report.json`, and `reports/test_predictions.csv` ready for `reports/final_report.pdf` and `presentation/presentation.pptx`.

---

### 9.8 Deployment, Final Report & Graduation Presentation

All Phase 6 deliverables have been built, verified, and packaged:

1. **Interactive Streamlit Application ([`app/app.py`](file:///d:/DEPI/Final%20Project/Air-Pollution-Level-Prediction/app/app.py)) — [Live App Link](https://air-pollution-level-prediction-bdvpx49zmaahuttwxnn2dh.streamlit.app/)**:
   - **Tab 1 — Live CO(GT) Predictor**: Real-time sliders for onboard chemical sensors, Open-Meteo meteorological variables, and timestamp inputs (`hour`, `month`, `day_of_week`), dynamically building the exact 66-column feature vector (`models/best_co_model.joblib`), plus a **Simulate Sensor Board Outage** toggle that sets the 9 onboard sensor channels plus `temp_gradient` and `humidity_gradient` to `NaN` (`sensor_board_outage_flag = 1`) to demonstrate automatic weather + `NOx(GT)`/`NO2(GT)` fallback, accompanied by a Good/Moderate/High badge and Plotly gauge.
   - **Tab 2 — Batch CSV Prediction**: 24-row hold-out sample CSV download, CSV upload, interactive Plotly forecast chart with air-quality threshold bands, and batch prediction CSV download.
   - **Tab 3 — Model & Evaluation Dashboard**: Interactive Plotly visualizations for the 9-model benchmark, 1,535-hour chronological hold-out tracking with outage markers, operating regime breakdown, and top-15 permutation importances.
   - **Tab 4 — CRISP-DM Project Overview**: Full team summary (Sama Amr, Kareem Soliman, Ahmed Wael, Mahmoud Alkhateeb, Abdelrahman) and filterable gallery of `reports/figures/*.png`.
2. **Technical Final Report ([`reports/final_report.pdf`](file:///d:/DEPI/Final%20Project/Air-Pollution-Level-Prediction/reports/final_report.pdf))**:
   - Generated programmatically via [`src/build_report.py`](file:///d:/DEPI/Final%20Project/Air-Pollution-Level-Prediction/src/build_report.py) using `reportlab` — **13 pages**, **21 embedded figures**, covering all 6 CRISP-DM phases, every engineer's methodology, evaluation metrics, limitations, and deployment.
3. **Graduation Defense Presentation ([`presentation/presentation.pptx`](file:///d:/DEPI/Final%20Project/Air-Pollution-Level-Prediction/presentation/presentation.pptx))**:
   - Generated programmatically via [`src/build_presentation.py`](file:///d:/DEPI/Final%20Project/Air-Pollution-Level-Prediction/src/build_presentation.py) using `python-pptx` — **14 widescreen (16:9) slides** with **15 embedded high-res figures**, KPI cards, and speaker-ready summaries.

---

## 10. Setup, Installation & How to Run

### 10.1 Environment Setup
Clone the repository and set up a Python virtual environment:

```bash
git clone https://github.com/your-username/Air-Pollution-Level-Prediction.git
cd Air-Pollution-Level-Prediction

# Create and activate virtual environment
python -m venv venv
# Windows:
venv\Scripts\activate
# Linux/macOS:
source venv/bin/activate

# Install all project dependencies
pip install -r requirements.txt
```

### 10.2 Reproduce Data Pipelines
Execute the self-contained pipeline modules from the project root:

```bash
# 1. Run Primary Dataset Cleaning & Initial EDA (Sama Amr)
python -m src.primary_cleaning

# 2. Run Web Scraping & Meteorological Engineering (Kareem Soliman)
python -m src.scraping

# 3. Run External API Integration & Feature Fusion (Ahmed Wael)
python -m src.api

# 4. Run Multi-Source Integration & Feature Engineering (Mahmoud Alkhateeb)
python -m src.integration

# 5. Run Final EDA, Modeling & Evaluation (Abdelrahman)
python -m src.modeling

# 6. Generate Final Technical PDF Report (13 pages)
python -m src.build_report

# 7. Generate Graduation Defense Presentation (14 slides)
python -m src.build_presentation

# 8. Launch Interactive Streamlit Prediction App
python -m streamlit run app/app.py

# 9. Launch Jupyter Notebooks for interactive walkthroughs
jupyter lab
```

---

### 📄 Academic Integrity & Project Governance
This project was developed under the Digital Egypt Pioneers Initiative (DEPI). All scraping activities strictly adhere to fair-use principles, respecting robots.txt guidelines and applying automated rate limiting.
