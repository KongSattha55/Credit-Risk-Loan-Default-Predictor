# V11 · Adaptive probability calibration

**Keep V8 as the portfolio reference.** V11 reduced the benchmark's mean absolute cohort error from 1.57 to 1.37 percentage points versus V10. It made no change on the later-quarter extension. The three-year model still predicted 12.49% charge-offs where 14.82% occurred. V9 retained the highest simulated profit in both samples.

## Matched comparison

The benchmark contains 404,219 resolved loans across five cohorts. The extension contains 100,548 loans from October–December 2015 for three-year loans and October–December 2013 for five-year loans. Classification metrics weight each term-year equally. Gap is the absolute difference between predicted and observed cohort rates, averaged in percentage points. Profit totals use the same 50% monthly funding target within each term. Compare profits within each sample only.

| Version | Benchmark Brier ↓ | Gap | Profit | Extension Brier ↓ | Gap | Profit |
|---|---:|---:|---:|---:|---:|---:|
| V1 pooled | .143499 | 2.32 | $76.86M | .150958 | 1.96 | $6.02M |
| V2 blend | .143086 | 2.26 | $80.12M | .150906 | 1.90 | $8.09M |
| V3 temporal | .142312 | 1.48 | $82.71M | .150580 | 1.38 | $8.88M |
| V4 stack | .142124 | 1.57 | $53.00M | .150604 | 1.67 | $8.34M |
| V5 profit | .142124 | 1.57 | $83.55M | .150604 | 1.67 | $8.86M |
| V6 competing risks | .143152 | 1.77 | $82.85M | .151518 | 2.13 | $8.90M |
| V7 loss severity | .142124 | 1.57 | $84.63M | .150604 | 1.67 | $8.90M |
| V8 tail risk | .142124 | 1.57 | $85.76M | .150604 | 1.67 | $9.44M |
| V9 macro | .142124 | 1.57 | $85.91M | .150604 | 1.67 | $9.94M |
| V10 midpoint | .142124 | 1.57 | $85.74M | .150604 | 1.67 | $9.62M |
| V11 adaptive | .142043 | 1.37 | $85.82M | .150604 | 1.67 | $9.62M |

V11 preserved V10's mean AUC (.660497 benchmark, .657494 extension). On the benchmark log loss fell from .447907 to .447634. Expected calibration error using ten equal-width probability bins fell from 1.81% to 1.60%. This measure weights the absolute error of each bin by the number of loans in that bin.

## How V11 chooses a method

For each term, use the previous issue year as development data. Fit each candidate on the first quarter and score the second, then expand through the second and third quarters to score the next quarter. Pick the lowest mean quarterly Brier score and refit that method on the available prior year. No January–September or extension labels enter the choice. Freeze the method for the entire evaluation year. Recompute expected loss and the V10 midpoint allocation using the new probabilities and refitted prior-year margin.

| Candidate | Benchmark Brier | Extension Brier |
|---|---:|---:|
| Unchanged stack | .142124 | .150604 |
| Term-specific logistic | .142297 | .150882 |
| Monotone beta | .142232 | .150842 |
| Isotonic | .142294 | .151069 |
| Last three months, intercept only | .141900 | .150496 |
| Bayesian intercept, posterior mode | .142257 | .150922 |
| Drift-triggered adjustment | .142010 | .150455 |
| Adaptive selection | .142043 | .150604 |

The Bayesian intercept has a zero-centered normal prior with standard deviation .25 in log odds. The drift rule adjusts the intercept using the most recent three months only if the absolute standardized event-count residual exceeds 1.96. This threshold is a heuristic under correlated loans. The rolling version uses weak regularization. Logistic and beta slopes are constrained to preserve score order.

For three-year loans the selector chose drift in 2013, beta in 2014 and unchanged in 2015. For five-year loans it chose unchanged in 2012 and drift in 2013. The 2013 five-year trigger stayed off after refitting. Both extension cohorts consequently retained their previous probabilities. A rolling adjustment would have raised the three-year extension prediction to 13.05%, still below the observed rate.

## Decision and uncertainty

V11's simulated benchmark profit gain versus V10 was $86,258. The paired 95% bootstrap interval was −$102,078 to +$269,923. The two-sided sign-flip p-value was .398. Extension profits were identical. Against V8, V11 gained $61,120 on the benchmark and $179,657 on the extension. Both intervals included zero. The tests pair calendar months across terms, resample within issue years 10,000 times and apply the V10 sign-flip procedure. Holm adjustments are calculated separately per reference and sample. Few months, serial dependence and prior model selection limit these diagnostics.

As separate sensitivity runs after inspecting the primary results, applying the rolling rule everywhere yielded $85.850M and $9.649M. The drift rule yielded $85.812M and $9.640M. Test both on a fresh cohort before changing the selector. The extension is already used for research and allows only three to five months after maturity. Its 151 unresolved loans are excluded.

The prior-year scores were also used to fit the underlying V4 stack. The internal comparison is chronological only for the calibration layer. Earlier loans may have resolved after the historical decision date. This is a retrospective test with reused vintages. Live recalibration would require dated outcomes, independently generated development scores and a later untouched evaluation window. No production changes were made.

## Reproduction

Run `python3 -m src.adaptive_v11` with the V7 and V10 local score caches and V1–V10 checkpoints, then `python3 -m pytest -q`. The evaluator checks all ten manifests and verifies the unchanged V4 metrics against V10. Earlier results come from frozen V10 files. The V11 archive stores code, tests, dependency specifications and aggregate results. It relies on shared project modules and excludes individual records. Verify with `(cd checkpoints/v11 && shasum -a 256 -c SHA256SUMS)`.

[Version comparison](../../artifacts/adaptive_v11_summary.csv) · [Candidate scores by fold](../../artifacts/adaptive_v11_methods.csv) · [Reliability bins](../../artifacts/adaptive_v11_reliability.csv) · [Paired comparisons](../../artifacts/adaptive_v11_paired.csv) · [Monthly stress results](../../artifacts/adaptive_v11_monthly.csv) · [Alternative policies](../../artifacts/adaptive_v11_alternatives.csv)
