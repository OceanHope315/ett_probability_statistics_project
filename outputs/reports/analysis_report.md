# Probability and Statistical Analysis of Electricity Transformer Operating State

## Dataset Description

This project analyzes ETTh1 and ETTh2. Each dataset contains hourly observations of transformer operating variables: HUFL, HULL, MUFL, MULL, LUFL, LULL, and OT. The target random variable is OT, transformer oil temperature.

## Preprocessing Summary

The pipeline parses `date`, sorts observations chronologically, checks missing values, and creates hour, weekday, weekend, daytime, cyclical hour, trend, and lag features. Total missing values in the raw required columns: 0. Lag rows are dropped only for lagged regression models.

## Descriptive Statistics Summary

- ETTh1: n=17420, mean=13.325, std=8.567, median=11.396, range=[-4.080, 46.007]
- ETTh2: n=17420, mean=26.609, std=11.888, median=26.577, range=[-2.647, 58.877]

## Probability Analysis Summary

High-state and low-state events are defined using each dataset's own sample mean and sample standard deviation.

- ETTh1: P(high)=0.141, P(low)=0.133, P(within +/-1s)=0.726, P(within +/-2s)=0.942
- ETTh2: P(high)=0.184, P(low)=0.192, P(within +/-1s)=0.624, P(within +/-2s)=0.977

## Parameter Estimation Summary

Under a normal assumption for OT, the method-of-moments and maximum-likelihood estimators both use the sample mean for mu and the denominator-n variance for sigma squared.

- ETTh1: mu_hat=13.325, sigma2_hat=73.388, sigma_hat=8.567
- ETTh2: mu_hat=26.609, sigma2_hat=141.323, sigma_hat=11.888

## Confidence Interval Summary

Using the Central Limit Theorem approximation:

- ETTh1: 95% CI for mean OT is [13.197, 13.452]
- ETTh2: 95% CI for mean OT is [26.433, 26.786]

## Hypothesis Testing Summary

The tests provide statistical evidence, not strict causal proof, because hourly time-series observations may be autocorrelated.

- ETTh1, Welch t-test: daytime vs nighttime OT mean: statistic=8.215, p=< 0.001, decision=Reject H0
- ETTh1, Welch t-test: weekday vs weekend OT mean: statistic=-2.618, p=0.0089, decision=Reject H0
- ETTh1, One-way ANOVA: hourly OT means: statistic=6.063, p=< 0.001, decision=Reject H0
- ETTh2, Welch t-test: daytime vs nighttime OT mean: statistic=23.602, p=< 0.001, decision=Reject H0
- ETTh2, Welch t-test: weekday vs weekend OT mean: statistic=-1.404, p=0.1605, decision=Do not reject H0
- ETTh2, One-way ANOVA: hourly OT means: statistic=53.151, p=< 0.001, decision=Reject H0
- ETTh1 vs ETTh2, Welch t-test: ETTh1 vs ETTh2 OT mean: statistic=-119.656, p=< 0.001, decision=Reject H0

## Correlation Analysis Summary

- ETTh1: strongest absolute correlation is HULL (0.224)
- ETTh2: strongest absolute correlation is MULL (0.495)

## Regression Modeling Summary

Two interpretable linear models were fitted with chronological 70/30 train-test splits. Model 2 adds OT lag features for short-term predictability.

- ETTh1 Model 1: RMSE=6.781, MAE=5.544, R2=-2.434
- ETTh1 Model 2: RMSE=0.614, MAE=0.433, R2=0.972
- ETTh2 Model 1: RMSE=9.583, MAE=7.757, R2=0.292
- ETTh2 Model 2: RMSE=0.988, MAE=0.756, R2=0.992

## Conclusion

ETTh1 and ETTh2 show clear fluctuation in OT through their ranges, standard deviations, histograms, empirical CDFs, and weekly mean curves. Their average operating levels can be compared directly through the ETTh1-vs-ETTh2 Welch t-test and confidence intervals. OT shows temporal patterns through daytime/nighttime comparisons and hourly ANOVA evidence. Load variables are statistically related to OT when Pearson correlations differ meaningfully from zero. The simple regression models, especially the lagged Model 2, provide an interpretable short-term prediction baseline.

## Limitations

- OT is transformer oil temperature and should not be directly treated as user-side electricity load.
- Time-series autocorrelation may affect strict interpretation of t-tests and ANOVA.
- Linear regression is interpretable but may not capture nonlinear patterns or sudden anomalies.
- Only two datasets/sites are used, so generalization requires more data.
