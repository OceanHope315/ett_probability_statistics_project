"""Run the complete ETTh probability and statistics analysis pipeline."""

from __future__ import annotations

import pandas as pd

from config import DATASETS, FIGURES_DIR, REPORTS_DIR, TABLES_DIR
from src.correlation_analysis import compute_correlations
from src.data_loader import load_all_datasets, missing_value_summary
from src.descriptive_statistics import compute_confidence_intervals, compute_descriptive_statistics
from src.hypothesis_testing import compute_hypothesis_tests
from src.parameter_estimation import compute_parameter_estimates
from src.preprocessing import preprocess_all
from src.probability_analysis import compute_probability_states
from src.regression_modeling import run_regression_models
from src.utils import ensure_output_dirs, format_p_value, save_table
from src.visualization import generate_all_figures


def _build_report(
    descriptive_df: pd.DataFrame,
    probability_df: pd.DataFrame,
    parameter_df: pd.DataFrame,
    ci_df: pd.DataFrame,
    tests_df: pd.DataFrame,
    correlation_df: pd.DataFrame,
    metrics_df: pd.DataFrame,
    missing_df: pd.DataFrame,
) -> str:
    """Create a concise Markdown report from computed outputs."""
    desc_lines = "\n".join(
        f"- {row.dataset}: n={int(row.n)}, mean={row.mean:.3f}, std={row.standard_deviation:.3f}, "
        f"median={row.median:.3f}, range=[{row.minimum:.3f}, {row.maximum:.3f}]"
        for row in descriptive_df.itertuples()
    )
    prob_lines = "\n".join(
        f"- {row.dataset}: P(high)={row.p_high:.3f}, P(low)={row.p_low:.3f}, "
        f"P(within +/-1s)={row.p_within_1s:.3f}, P(within +/-2s)={row.p_within_2s:.3f}"
        for row in probability_df.itertuples()
    )
    ci_lines = "\n".join(
        f"- {row.dataset}: 95% CI for mean OT is [{row.lower_bound:.3f}, {row.upper_bound:.3f}]"
        for row in ci_df.itertuples()
    )
    param_lines = "\n".join(
        f"- {row.dataset}: mu_hat={row.mu_hat_MLE:.3f}, sigma2_hat={row.sigma2_hat_MLE:.3f}, "
        f"sigma_hat={row.sigma_hat_MLE:.3f}"
        for row in parameter_df.itertuples()
    )
    test_lines = "\n".join(
        f"- {row.dataset}, {row.test_name}: statistic={row.statistic:.3f}, "
        f"p={format_p_value(row.p_value)}, decision={row.decision}"
        for row in tests_df.itertuples()
    )
    corr_lines = "\n".join(
        f"- {dataset}: strongest absolute correlation is {group.iloc[0]['variable']} "
        f"({group.iloc[0]['pearson_correlation_with_OT']:.3f})"
        for dataset, group in correlation_df.assign(
            abs_corr=correlation_df["pearson_correlation_with_OT"].abs()
        ).sort_values("abs_corr", ascending=False).groupby("dataset")
    )
    metric_lines = "\n".join(
        f"- {row.dataset} {row.model}: RMSE={row.test_RMSE:.3f}, MAE={row.test_MAE:.3f}, R2={row.test_R2:.3f}"
        for row in metrics_df.itertuples()
    )
    missing_total = int(missing_df["missing_count"].sum())

    return f"""# Probability and Statistical Analysis of Electricity Transformer Operating State

## Dataset Description

This project analyzes ETTh1 and ETTh2. Each dataset contains hourly observations of transformer operating variables: HUFL, HULL, MUFL, MULL, LUFL, LULL, and OT. The target random variable is OT, transformer oil temperature.

## Preprocessing Summary

The pipeline parses `date`, sorts observations chronologically, checks missing values, and creates hour, weekday, weekend, daytime, cyclical hour, trend, and lag features. Total missing values in the raw required columns: {missing_total}. Lag rows are dropped only for lagged regression models.

## Descriptive Statistics Summary

{desc_lines}

## Probability Analysis Summary

High-state and low-state events are defined using each dataset's own sample mean and sample standard deviation.

{prob_lines}

## Parameter Estimation Summary

Under a normal assumption for OT, the method-of-moments and maximum-likelihood estimators both use the sample mean for mu and the denominator-n variance for sigma squared.

{param_lines}

## Confidence Interval Summary

Using the Central Limit Theorem approximation:

{ci_lines}

## Hypothesis Testing Summary

The tests provide statistical evidence, not strict causal proof, because hourly time-series observations may be autocorrelated.

{test_lines}

## Correlation Analysis Summary

{corr_lines}

## Regression Modeling Summary

Two interpretable linear models were fitted with chronological 70/30 train-test splits. Model 2 adds OT lag features for short-term predictability.

{metric_lines}

## Conclusion

ETTh1 and ETTh2 show clear fluctuation in OT through their ranges, standard deviations, histograms, empirical CDFs, and weekly mean curves. Their average operating levels can be compared directly through the ETTh1-vs-ETTh2 Welch t-test and confidence intervals. OT shows temporal patterns through daytime/nighttime comparisons and hourly ANOVA evidence. Load variables are statistically related to OT when Pearson correlations differ meaningfully from zero. The simple regression models, especially the lagged Model 2, provide an interpretable short-term prediction baseline.

## Limitations

- OT is transformer oil temperature and should not be directly treated as user-side electricity load.
- Time-series autocorrelation may affect strict interpretation of t-tests and ANOVA.
- Linear regression is interpretable but may not capture nonlinear patterns or sudden anomalies.
- Only two datasets/sites are used, so generalization requires more data.
"""


def main() -> None:
    ensure_output_dirs(FIGURES_DIR, TABLES_DIR, REPORTS_DIR)

    raw_datasets = load_all_datasets(DATASETS)
    missing_df = missing_value_summary(raw_datasets)
    datasets = preprocess_all(raw_datasets)

    probability_df = compute_probability_states(datasets)
    descriptive_df = compute_descriptive_statistics(datasets)
    parameter_df = compute_parameter_estimates(datasets)
    ci_df = compute_confidence_intervals(datasets)
    tests_df = compute_hypothesis_tests(datasets)
    correlation_df = compute_correlations(datasets)
    metrics_df, coefficients_df, model2_predictions = run_regression_models(datasets)

    save_table(missing_df, TABLES_DIR / "missing_values.csv")
    save_table(probability_df, TABLES_DIR / "probability_states.csv")
    save_table(descriptive_df, TABLES_DIR / "descriptive_statistics.csv")
    save_table(parameter_df, TABLES_DIR / "parameter_estimation.csv")
    save_table(ci_df, TABLES_DIR / "confidence_intervals.csv")
    save_table(tests_df, TABLES_DIR / "hypothesis_tests.csv")
    save_table(correlation_df, TABLES_DIR / "correlation_with_ot.csv")
    save_table(metrics_df, TABLES_DIR / "regression_metrics.csv")
    save_table(coefficients_df, TABLES_DIR / "regression_coefficients.csv")

    generate_all_figures(datasets, correlation_df, model2_predictions, FIGURES_DIR)

    report = _build_report(
        descriptive_df,
        probability_df,
        parameter_df,
        ci_df,
        tests_df,
        correlation_df,
        metrics_df,
        missing_df,
    )
    (REPORTS_DIR / "analysis_report.md").write_text(report, encoding="utf-8")

    print("Analysis complete.")
    print(f"Tables saved to: {TABLES_DIR}")
    print(f"Figures saved to: {FIGURES_DIR}")
    print(f"Report saved to: {REPORTS_DIR / 'analysis_report.md'}")


if __name__ == "__main__":
    main()
