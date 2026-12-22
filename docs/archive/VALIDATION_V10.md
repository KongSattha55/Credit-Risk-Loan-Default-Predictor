# V10 · Model validation and robustness

**Retain V8 as the reference portfolio.** V9 had the highest simulated profit in both samples. The paired intervals for V9 and V10 versus V8 include zero in both samples. The evidence does not justify promotion. Prioritize checking three-year underprediction with later, fully observed loans.

## Two separate evaluations

V10 is a validation exercise with a fixed challenger. The challenger averages V8 and V9 per-dollar ranking scores equally before allocation. It preserves the V4 probability model. V4, V5 and V7–V10 therefore have identical classification metrics. The investment policies differ. Each strategy uses the same monthly 50% funding target within term.

| Strategy | Benchmark profit | Extension profit | Extension AUC | Extension Brier | Extension principal loss |
|---|---:|---:|---:|---:|---:|
| V1 pooled | $76.86M | $6.02M | .65394 | .150958 | $63.78M |
| V2 blend | $80.12M | $8.09M | .65661 | .150906 | $60.51M |
| V3 temporal | $82.71M | $8.88M | .65657 | .150580 | $59.47M |
| V4 lowest probability | $53.00M | $8.34M | .65749 | .150604 | $32.19M |
| V5 rate-aware stack | $83.55M | $8.86M | .65749 | .150604 | $59.55M |
| V6 competing risks | $82.85M | $8.90M | .65316 | .151518 | $59.91M |
| V7 loan-level severity | $84.63M | $8.90M | .65749 | .150604 | $59.45M |
| V8 tail penalty | $85.76M | $9.44M | .65749 | .150604 | $56.39M |
| V9 macro penalty | $85.91M | $9.94M | .65749 | .150604 | $54.81M |
| V10 midpoint | $85.74M | $9.62M | .65749 | .150604 | $55.64M |

Profit and loss sum lifetime amounts across loans. AUC and Brier average cohorts equally. Compare within each sample. The original 404,219 loans account for about $2.695B in deployment. The 100,548 additional loans account for about $680.38M. V10 extension profit falls to −$12.57M under the V9 rate shock.

- **Benchmark.** January–September across five historical term-year groups. All 360 original version-by-month-by-term records matched the V9 archive across five scenarios, including funding, charge-offs, loss and profit.
- **Extension.** October–December 2015 for 36 months and October–December 2013 for 60 months. These rows were outside the benchmark. Each fold retains its original training and prior-year calibration data. Replayed V1, V2, V3, V4 and V6 original loan scores matched within 0.0000001. Outcomes enter only after portfolio selection.
- **Coverage.** The extension allows three to five months after maturity, below the primary six-month rule. Of 100,699 issued loans, 151 remain unresolved. Treating all unresolved cases as repaid or charged off bounds three-year charge-offs at 14.79–14.95% and five-year charge-offs at 25.01–25.10%.
- **Limit.** This is a later-quarter check within an existing snapshot. It cannot validate a new economic cycle. Earlier model development used this archive, and some training outcomes would have become known after the scoring dates. No future performance guarantee follows.

## Profit uncertainty

Amounts below are paired differences versus V8. The 95% ranges resample calendar months 10,000 times within year, preserving shared shocks across terms. The two-sided sign-flip tests use 10,000 random assignments for the benchmark and all 64 assignments for the six extension months.

| Sample | Candidate | Profit difference | Paired 95% range | Raw p |
|---|---|---:|---:|---:|
| Benchmark | V9 | +$150,352 | −$330,425 to +$603,863 | .679 |
| Benchmark | V10 | −$25,137 | −$327,159 to +$268,294 | .899 |
| Extension | V9 | +$499,044 | −$3,242 to +$928,655 | .406 |
| Extension | V10 | +$179,657 | −$132,262 to +$453,821 | .438 |

Holm-adjusted p-values across nine comparisons per sample are in the summary. No extension comparison cleared 5%. V10 won three of six extension months. Month resampling holds trained models fixed. Sparse months, serial dependence, the symmetry assumption for sign flips and previous model selection limit inference.

## Calibration and drift

| Extension | Loans | Stack predicted | Observed | Calibration slope | Score PSI | Interest rate PSI |
|---|---:|---:|---:|---:|---:|---:|
| 36 months | 88,669 | 12.49% | 14.82% | 1.070 | .0119 | .0651 |
| 60 months | 11,879 | 26.04% | 25.04% | .814 | .0107 | .1356 |

Three-year underprediction exceeds the unresolved-outcome range. Interest rate shifted most among eight monitored features in both terms. Small shifts in the score distribution did not prevent calibration error. Slopes and intercepts come from a diagnostic logistic fit on score logits and never alter the predictions. Population stability index (PSI) uses reference deciles or discrete bins with a missing-value bin and half-count smoothing. The benchmark reference is the calibration year and the extension reference is January–September of the same term and year.

## Reproduction

Use the existing project environment, V7 caches, V9 panel and frozen three additional monthly values from the local [FRED effective funds series](https://fred.stlouisfed.org/series/FEDFUNDS), lagged two months. Run `PYTHONPATH=.venv/cb-only python3 -m src.validation_scores` and `python3 -m src.validation_v10`, then `python3 -m pytest -q`. With CatBoost installed directly, omit the PYTHONPATH prefix. Optional arguments in three shared evaluators enable the extension and challenger while retaining their previous defaults. Production and previous checkpoint directories are unchanged.

[Summary](../../artifacts/validation_v10_summary.csv) · [Calibration](../../artifacts/validation_v10_calibration.csv) · [Feature drift](../../artifacts/validation_v10_features.csv) · [Coverage](../../artifacts/validation_v10_coverage.csv) · [Monthly scenarios](../../artifacts/validation_v10_monthly.csv)

The checkpoint includes source, tests, dependency specifications and aggregate outputs. It relies on shared project modules and earlier checkpoints. Borrower records and fitted models are excluded. Verify with `(cd checkpoints/v10 && shasum -a 256 -c SHA256SUMS)`.
