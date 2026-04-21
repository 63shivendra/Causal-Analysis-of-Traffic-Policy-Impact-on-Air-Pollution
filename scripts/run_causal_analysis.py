from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.formula.api as smf
from scipy import stats


REQUIRED_COLUMNS = {
    "date",
    "city",
    "treated",
    "policy_active",
    "pm25",
}

OPTIONAL_CONTROLS = ["temperature_c", "humidity_pct", "wind_mps", "rainfall_mm"]


def load_and_validate_data(input_csv: Path) -> pd.DataFrame:
    df = pd.read_csv(input_csv)
    missing_cols = REQUIRED_COLUMNS - set(df.columns)
    if missing_cols:
        raise ValueError(f"Input data is missing required columns: {sorted(missing_cols)}")

    df["date"] = pd.to_datetime(df["date"])
    df["city"] = df["city"].astype(str)
    df["treated"] = pd.to_numeric(df["treated"], errors="coerce").fillna(0).astype(int)
    df["policy_active"] = pd.to_numeric(df["policy_active"], errors="coerce").fillna(0).astype(int)

    for col in OPTIONAL_CONTROLS:
        if col not in df.columns:
            df[col] = np.nan

    numeric_cols = ["pm25"] + OPTIONAL_CONTROLS
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    for col in OPTIONAL_CONTROLS:
        if df[col].notna().any():
            df[col] = df[col].fillna(df[col].median())

    if "month" not in df.columns:
        df["month"] = df["date"].dt.month
    if "year" not in df.columns:
        df["year"] = df["date"].dt.year
    if "weekday" not in df.columns:
        df["weekday"] = df["date"].dt.day_name()

    return df


def prepare_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Timestamp]:
    first_policy_date = df.loc[df["policy_active"] == 1, "date"].min()
    if pd.isna(first_policy_date):
        raise ValueError("No policy-active rows found. Ensure 'policy_active' has 1s for treatment periods.")

    df = df.copy()
    df["post"] = (df["date"] >= first_policy_date).astype(int)
    df["did"] = df["treated"] * df["post"]
    df["days_from_policy"] = (df["date"] - first_policy_date).dt.days
    return df, first_policy_date


def get_available_controls(df: pd.DataFrame) -> list[str]:
    controls: list[str] = []
    for col in OPTIONAL_CONTROLS:
        if col in df.columns and df[col].notna().any() and df[col].nunique(dropna=True) > 1:
            controls.append(col)
    return controls


def join_terms(terms: list[str]) -> str:
    return " + ".join(terms) if terms else "1"


def event_week_term_name(week: int) -> str:
    return f"wk_m{abs(week)}" if week < 0 else f"wk_p{week}"


def run_did_model(df: pd.DataFrame):
    controls = get_available_controls(df)
    rhs_terms = ["treated", "post", "did", *controls, "C(city)", "C(month)", "C(year)"]
    formula = f"pm25 ~ {join_terms(rhs_terms)}"
    model = smf.ols(formula=formula, data=df)
    try:
        fitted = model.fit(cov_type="cluster", cov_kwds={"groups": df["city"]})
    except Exception:
        fitted = model.fit(cov_type="HC3")
    return fitted


def run_parallel_trends_test(df: pd.DataFrame, policy_date: pd.Timestamp) -> float:
    pre = df[df["date"] < policy_date].copy()
    if pre.empty:
        return np.nan

    pre["t"] = (pre["date"] - pre["date"].min()).dt.days
    controls = get_available_controls(pre)
    rhs_terms = ["treated", "t", "treated:t", *controls, "C(city)"]
    model = smf.ols(f"pm25 ~ {join_terms(rhs_terms)}", data=pre).fit(cov_type="HC3")
    return float(model.pvalues.get("treated:t", np.nan))


def run_placebo_test(df: pd.DataFrame, policy_date: pd.Timestamp) -> tuple[float, float]:
    placebo_date = policy_date - pd.Timedelta(days=120)
    placebo = df[df["date"] < policy_date].copy()
    if placebo.empty:
        return np.nan, np.nan

    placebo["placebo_post"] = (placebo["date"] >= placebo_date).astype(int)
    placebo["placebo_did"] = placebo["treated"] * placebo["placebo_post"]

    controls = get_available_controls(placebo)
    rhs_terms = ["treated", "placebo_post", "placebo_did", *controls, "C(city)", "C(month)"]
    model = smf.ols(f"pm25 ~ {join_terms(rhs_terms)}", data=placebo).fit(cov_type="HC3")

    coef = float(model.params.get("placebo_did", np.nan))
    pval = float(model.pvalues.get("placebo_did", np.nan))
    return coef, pval


def run_mean_difference_tests(df: pd.DataFrame) -> tuple[float, float]:
    treated_pre = df[(df["treated"] == 1) & (df["post"] == 0)]["pm25"]
    treated_post = df[(df["treated"] == 1) & (df["post"] == 1)]["pm25"]
    if treated_pre.empty or treated_post.empty:
        return np.nan, np.nan

    t_stat, p_val = stats.ttest_ind(treated_pre, treated_post, equal_var=False)
    return float(t_stat), float(p_val)


def save_summary_tables(df: pd.DataFrame, did_result, out_tables: Path) -> None:
    out_tables.mkdir(parents=True, exist_ok=True)

    grouped = (
        df.groupby(["treated", "post"], as_index=False)
        .agg(
            pm25_mean=("pm25", "mean"),
            pm25_std=("pm25", "std"),
            n=("pm25", "size"),
            temperature_mean=("temperature_c", "mean"),
            humidity_mean=("humidity_pct", "mean"),
        )
        .sort_values(["treated", "post"])
    )
    grouped.to_csv(out_tables / "group_summary_stats.csv", index=False)

    coef_table = pd.DataFrame(
        {
            "term": did_result.params.index,
            "coef": did_result.params.values,
            "std_err": did_result.bse.values,
            "t_value": did_result.tvalues.values,
            "p_value": did_result.pvalues.values,
            "ci_low": did_result.conf_int()[0].values,
            "ci_high": did_result.conf_int()[1].values,
        }
    )
    coef_table.to_csv(out_tables / "did_coefficients.csv", index=False)

    with open(out_tables / "did_model_summary.txt", "w", encoding="utf-8") as f:
        f.write(did_result.summary().as_text())


def build_event_study(df: pd.DataFrame, out_figures: Path) -> pd.DataFrame:
    es = df.copy()
    es = es[(es["days_from_policy"] >= -180) & (es["days_from_policy"] <= 180)]
    es["event_week"] = (es["days_from_policy"] // 7).astype(int)

    baseline_week = -1
    week_values = sorted(es["event_week"].unique())
    week_values = [w for w in week_values if w != baseline_week]
    if not week_values:
        return pd.DataFrame(columns=["event_week", "coef", "ci_low", "ci_high"])

    term_map = {w: event_week_term_name(w) for w in week_values}
    for w, term in term_map.items():
        es[term] = ((es["event_week"] == w) & (es["treated"] == 1)).astype(int)

    controls = get_available_controls(es)
    event_terms = [term_map[w] for w in week_values]
    rhs_terms = ["treated", "post", *controls, *event_terms, "C(city)", "C(month)"]
    formula = f"pm25 ~ {join_terms(rhs_terms)}"

    model = smf.ols(formula, data=es).fit(cov_type="HC3")

    coeffs = []
    for w in week_values:
        term = term_map[w]
        coeffs.append(
            {
                "event_week": w,
                "coef": model.params.get(term, np.nan),
                "ci_low": model.conf_int().loc[term, 0] if term in model.params.index else np.nan,
                "ci_high": model.conf_int().loc[term, 1] if term in model.params.index else np.nan,
            }
        )

    coeff_df = pd.DataFrame(coeffs).sort_values("event_week")

    plt.figure(figsize=(11, 6))
    plt.plot(coeff_df["event_week"], coeff_df["coef"], marker="o", linewidth=1.8)
    plt.fill_between(
        coeff_df["event_week"], coeff_df["ci_low"], coeff_df["ci_high"], alpha=0.2
    )
    plt.axhline(0, color="black", linestyle="--", linewidth=1)
    plt.axvline(0, color="red", linestyle="--", linewidth=1)
    plt.title("Event Study: Dynamic Effect Around Policy Start (Weekly)")
    plt.xlabel("Weeks from Policy Start")
    plt.ylabel("Estimated PM2.5 Effect (treated vs. control)")
    plt.tight_layout()
    plt.savefig(out_figures / "event_study_dynamic_effect.png", dpi=160)
    plt.close()

    return coeff_df


def generate_visuals(df: pd.DataFrame, policy_date: pd.Timestamp, out_figures: Path, did_result) -> None:
    out_figures.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    daily = (
        df.groupby(["date", "treated"], as_index=False)["pm25"]
        .mean()
        .replace({"treated": {0: "Control", 1: "Treated"}})
    )
    plt.figure(figsize=(12, 6))
    sns.lineplot(data=daily, x="date", y="pm25", hue="treated", linewidth=1.7)
    plt.axvline(policy_date, color="red", linestyle="--", label="Policy start")
    plt.title("Daily PM2.5 Trends by Group")
    plt.xlabel("Date")
    plt.ylabel("PM2.5")
    plt.tight_layout()
    plt.savefig(out_figures / "daily_trends_by_group.png", dpi=160)
    plt.close()

    pre_df = df[df["date"] < policy_date].copy()
    pre_df["year_month"] = pre_df["date"].dt.to_period("M").dt.to_timestamp()
    pre_monthly = pre_df.groupby(["year_month", "treated"], as_index=False)["pm25"].mean()
    pre_monthly["treated"] = pre_monthly["treated"].map({0: "Control", 1: "Treated"})

    plt.figure(figsize=(12, 6))
    sns.lineplot(data=pre_monthly, x="year_month", y="pm25", hue="treated", marker="o")
    plt.title("Pre-Policy Monthly PM2.5 Trends (Parallel Trends Check)")
    plt.xlabel("Month")
    plt.ylabel("PM2.5")
    plt.tight_layout()
    plt.savefig(out_figures / "pre_policy_parallel_trends.png", dpi=160)
    plt.close()

    plt.figure(figsize=(10, 6))
    box_df = df.copy()
    box_df["Period"] = box_df["post"].map({0: "Pre", 1: "Post"})
    box_df["Group"] = box_df["treated"].map({0: "Control", 1: "Treated"})
    sns.boxplot(data=box_df, x="Period", y="pm25", hue="Group")
    plt.title("PM2.5 Distribution by Group and Period")
    plt.tight_layout()
    plt.savefig(out_figures / "pm25_boxplot_by_period_group.png", dpi=160)
    plt.close()

    plt.figure(figsize=(10, 6))
    sns.histplot(data=df, x="pm25", hue="treated", element="step", stat="density", common_norm=False)
    plt.title("PM2.5 Distribution by Group")
    plt.xlabel("PM2.5")
    plt.tight_layout()
    plt.savefig(out_figures / "pm25_distribution_hist.png", dpi=160)
    plt.close()

    corr_cols = ["pm25"] + [c for c in OPTIONAL_CONTROLS if c in df.columns and df[c].notna().any()]
    corr = df[corr_cols].corr(numeric_only=True)
    plt.figure(figsize=(8, 6))
    sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f", center=0)
    plt.title("Correlation Matrix: PM2.5 and Weather Controls")
    plt.tight_layout()
    plt.savefig(out_figures / "weather_correlation_heatmap.png", dpi=160)
    plt.close()

    fitted = did_result.fittedvalues
    resid = did_result.resid
    plt.figure(figsize=(10, 6))
    sns.scatterplot(x=fitted, y=resid, s=16, alpha=0.55)
    plt.axhline(0, color="black", linestyle="--", linewidth=1)
    plt.title("Residual Diagnostics: Residuals vs Fitted Values")
    plt.xlabel("Fitted PM2.5")
    plt.ylabel("Residuals")
    plt.tight_layout()
    plt.savefig(out_figures / "residuals_vs_fitted.png", dpi=160)
    plt.close()


def write_report(
    out_file: Path,
    did_result,
    policy_date: pd.Timestamp,
    parallel_trends_p: float,
    placebo_coef: float,
    placebo_p: float,
    mean_diff_t: float,
    mean_diff_p: float,
    data_rows: int,
    cities: int,
    processed_dataset_path: Path,
) -> None:
    did_coef = float(did_result.params.get("did", np.nan))
    did_p = float(did_result.pvalues.get("did", np.nan))
    ci_low, ci_high = did_result.conf_int().loc["did"] if "did" in did_result.params.index else (np.nan, np.nan)

    significance = "statistically significant" if did_p < 0.05 else "not statistically significant"
    if did_coef < 0:
        direction = "reduction"
    elif did_coef > 0:
        direction = "increase"
    else:
        direction = "no change"

    text = f"""# Causal Analysis Report: Traffic Policy and PM2.5

## Study Design
- Method: Difference-in-Differences (DiD) with weather, city, and time controls.
- Policy start date detected from data: {policy_date.date()}
- Observations: {data_rows:,}
- Cities: {cities}

## Main Effect (DiD)
- Estimated policy effect on PM2.5 (`did`): {did_coef:.3f}
- 95% CI: [{ci_low:.3f}, {ci_high:.3f}]
- p-value: {did_p:.5f}
- Interpretation: The estimated {direction} is {significance}.

## Statistical Tests
- Parallel trends interaction p-value (pre-policy): {parallel_trends_p:.5f}
- Placebo DiD coefficient (pre-policy only): {placebo_coef:.3f}
- Placebo p-value: {placebo_p:.5f}
- Treated pre vs post Welch t-test statistic: {mean_diff_t:.3f}
- Treated pre vs post Welch t-test p-value: {mean_diff_p:.5f}

## Practical Interpretation
In DiD, a negative coefficient implies lower PM2.5 in treated cities relative to controls after policy start, while a positive coefficient implies higher PM2.5. Interpret this together with parallel trends and placebo diagnostics before making strong causal claims.

## Output Artifacts
- Figures: `outputs/figures/`
- Tables: `outputs/tables/`
- Processed analysis dataset: `{processed_dataset_path.as_posix()}`
"""

    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "w", encoding="utf-8") as f:
        f.write(text)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run end-to-end causal analysis for traffic policy impact.")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/raw/air_quality_policy_data.csv"),
        help="Path to input CSV dataset.",
    )
    parser.add_argument(
        "--processed-output",
        type=Path,
        default=Path("data/processed/analysis_dataset.csv"),
        help="Path to save processed analysis dataset.",
    )
    parser.add_argument(
        "--figures-dir",
        type=Path,
        default=Path("outputs/figures"),
        help="Directory to save charts.",
    )
    parser.add_argument(
        "--tables-dir",
        type=Path,
        default=Path("outputs/tables"),
        help="Directory to save tables and model summaries.",
    )
    parser.add_argument(
        "--report-file",
        type=Path,
        default=Path("outputs/report.md"),
        help="Path to save markdown report.",
    )

    args = parser.parse_args()

    df = load_and_validate_data(args.input)
    df, policy_date = prepare_features(df)

    args.processed_output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.processed_output, index=False)

    did_result = run_did_model(df)
    parallel_trends_p = run_parallel_trends_test(df, policy_date)
    placebo_coef, placebo_p = run_placebo_test(df, policy_date)
    mean_diff_t, mean_diff_p = run_mean_difference_tests(df)

    save_summary_tables(df, did_result, args.tables_dir)
    generate_visuals(df, policy_date, args.figures_dir, did_result)
    event_study_df = build_event_study(df, args.figures_dir)
    event_study_df.to_csv(args.tables_dir / "event_study_coefficients.csv", index=False)

    write_report(
        out_file=args.report_file,
        did_result=did_result,
        policy_date=policy_date,
        parallel_trends_p=parallel_trends_p,
        placebo_coef=placebo_coef,
        placebo_p=placebo_p,
        mean_diff_t=mean_diff_t,
        mean_diff_p=mean_diff_p,
        data_rows=len(df),
        cities=df["city"].nunique(),
        processed_dataset_path=args.processed_output,
    )

    did_coef = did_result.params.get("did", np.nan)
    did_p = did_result.pvalues.get("did", np.nan)

    print("Causal analysis completed.")
    print(f"Input data: {args.input}")
    print(f"Policy start date: {policy_date.date()}")
    print(f"Estimated DiD effect (did): {did_coef:.4f}, p-value: {did_p:.6f}")
    print(f"Figures directory: {args.figures_dir}")
    print(f"Tables directory: {args.tables_dir}")
    print(f"Report: {args.report_file}")


if __name__ == "__main__":
    main()
