# Causal Analysis of Traffic Policy Impact on Air Pollution

This project provides an end-to-end causal inference workflow to estimate how traffic restriction policies affect urban PM2.5 pollution.

## What This Project Does
- Loads and validates city-level daily air quality data.
- Builds treatment/post/DiD features automatically from policy-active rows.
- Runs Difference-in-Differences (DiD) regression with weather and seasonal controls.
- Performs statistical checks:
  - Parallel trends test (pre-policy interaction)
  - Placebo DiD test in pre-policy period
  - Welch t-test for treated group pre vs post
- Produces multiple visualizations and model artifacts.
- Exports a markdown report summarizing effect size and significance.

## Project Structure
- `data/raw/`: Input CSV dataset.
- `data/processed/`: Processed analysis dataset.
- `outputs/figures/`: All generated charts.
- `outputs/tables/`: Model coefficients and summary tables.
- `outputs/report.md`: Human-readable analysis report.
- `scripts/generate_sample_data.py`: Creates a realistic sample dataset.
- `scripts/prepare_real_epa_dataset.py`: Builds analysis-ready CSV from real EPA PM2.5 + weather files.
- `scripts/run_causal_analysis.py`: Runs full causal analysis pipeline.

## Required Input Columns
Your CSV should contain:
- `date`
- `city`
- `treated` (1 for treatment city, 0 for control city)
- `policy_active` (1 when policy is active for that observation)
- `pm25`
- `temperature_c`
- `humidity_pct`
- `wind_mps`
- `rainfall_mm`

Optional columns (`month`, `year`, `weekday`) are auto-created if missing.

## Quick Start (Windows PowerShell)
From the `causal analysys` directory:

```powershell
python -m pip install -r requirements.txt
python scripts/generate_sample_data.py
python scripts/run_causal_analysis.py
```

## Run with Your Own Dataset
Put your CSV in `data/raw/` and run:

```powershell
python scripts/run_causal_analysis.py --input data/raw/your_file.csv
```

## Run End-to-End with Real EPA Data
If you downloaded EPA files (`daily_88101`, `daily_WIND`, `daily_TEMP`, `daily_RH_DP`) into `data/raw/`, run:

```powershell
python scripts/prepare_real_epa_dataset.py
python scripts/run_causal_analysis.py --input data/raw/epa_policy_analysis_dataset_2023.csv
```

Optional: choose your own treatment states and policy date:

```powershell
python scripts/prepare_real_epa_dataset.py --policy-start 2023-07-01 --treated-states "California,New York,New Jersey"
```

Note: this EPA bundle does not include daily rainfall in the downloaded files above. The prep script derives a humidity-based rainfall proxy (`rainfall_mm`) so the regression control set remains numerically stable.

## Main Outputs
- `outputs/tables/did_coefficients.csv`
- `outputs/tables/did_model_summary.txt`
- `outputs/tables/group_summary_stats.csv`
- `outputs/tables/event_study_coefficients.csv`
- `outputs/figures/daily_trends_by_group.png`
- `outputs/figures/pre_policy_parallel_trends.png`
- `outputs/figures/pm25_boxplot_by_period_group.png`
- `outputs/figures/pm25_distribution_hist.png`
- `outputs/figures/weather_correlation_heatmap.png`
- `outputs/figures/residuals_vs_fitted.png`
- `outputs/figures/event_study_dynamic_effect.png`
- `outputs/report.md`

## Interpretation Guide
- Focus on the `did` coefficient in the DiD model output.
- A negative and statistically significant `did` suggests policy-related PM2.5 reduction in treated cities relative to controls.
- Validate assumptions using parallel trends and placebo results before making strong causal claims.
