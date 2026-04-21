# Causal Analysis Report: Traffic Policy and PM2.5

## Study Design
- Method: Difference-in-Differences (DiD) with weather, city, and time controls.
- Policy start date detected from data: 2023-07-01
- Observations: 54,000
- Cities: 137

## Main Effect (DiD)
- Estimated policy effect on PM2.5 (`did`): 3.366
- 95% CI: [2.454, 4.278]
- p-value: 0.00000
- Interpretation: The estimated increase is statistically significant.

## Statistical Tests
- Parallel trends interaction p-value (pre-policy): 0.00007
- Placebo DiD coefficient (pre-policy only): -0.909
- Placebo p-value: 0.00000
- Treated pre vs post Welch t-test statistic: -23.528
- Treated pre vs post Welch t-test p-value: 0.00000

## Practical Interpretation
In DiD, a negative coefficient implies lower PM2.5 in treated cities relative to controls after policy start, while a positive coefficient implies higher PM2.5. Interpret this together with parallel trends and placebo diagnostics before making strong causal claims.

## Output Artifacts
- Figures: `outputs/figures/`
- Tables: `outputs/tables/`
- Processed analysis dataset: `data/processed/analysis_dataset_real_epa.csv`
