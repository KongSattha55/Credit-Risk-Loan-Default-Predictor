# V6 · Survival and competing risks

**Retain V5 for the profit benchmark and V4 for final charge-off prediction.** V6 adds estimates of when borrowers may pay off or stop paying. Its final charge-off ranking was weaker than V4 in every matched cohort. With the same rate-aware policy, V6 approved 9,261 more loans and generated $637,027 less simulated profit than V5.

## Comparable endpoints

Classification scores are equal-weight means across the original five cohorts. Profit sums the same 404,219 historically funded loans under V5 economics. V4 and V5 share predictions. V4 uses the F1 rule as in the V5 comparison. V1–V3 and V6 use the rate-aware rule so their profits compare directly with V5.

| Version | Score and rule | ROC-AUC ↑ | Average precision ↑ | Brier ↓ | Approval | Simulated profit |
|---|---|---:|---:|---:|---:|---:|
| V1 | Pooled mature, rate-aware | .654805 | .282331 | .143499 | 73.67% | $94.80M |
| V2 | Blend, rate-aware | .658393 | .288168 | .143086 | 70.24% | $99.60M |
| V3 | Temporal, rate-aware | .658422 | .288902 | .142312 | 69.58% | $102.69M |
| V4 | Stack, F1 | .660497 | .291130 | .142124 | 65.10% | $60.89M |
| V5 | Stack, rate-aware | .660497 | .291130 | .142124 | 68.71% | $102.66M |
| V6 | Competing risks, rate-aware | .656148 | .285882 | .143152 | 71.01% | $102.03M |

V6 selected 287,018 loans, of which 41,093 charged off (14.32%). Estimated profit on funded principal was 2.59%. Using 7% funding instead of 5% with decisions fixed gave a $9.85M loss. These are historical simulations with varying capital use. The policy uses estimated final charge-off risk and quoted interest. It does not price the timing curves or discount monthly cash flows.

## What the dates support

The accepted archive contains issue and last-payment months but no confirmed charge-off date. For fully paid loans the last payment marks payoff. For eventual charge-offs the month after the last payment represents payment cessation. All 2,325 charged-off loans missing that date had zero principal repaid and were assigned month one. Same-month events are grouped into month one. Unresolved loans are right-censored at their last recorded payment, or month zero if unavailable. Event timing is approximate. Censoring can depend on payment distress.

Across the matched cohorts, the mean 12-month cessation prediction was 5.34% versus 5.01% observed under this convention (AUC .6812). Early payoff was underestimated at 10.39% versus 12.69% (AUC .6137). These horizon scores have different targets from final charge-off AUC.

### Full-archive sensitivity

A separate monthly Aalen–Johansen life table uses 1,078,739 payoffs, 269,320 eventual charge-offs and 912,609 censored loans. It removes each event from both future risk sets and processes events before censoring in the same month. Moving the assumed cessation date four months later gives a sensitivity check. Neither scenario identifies actual charge-off timing.

| Term | 12-month cessation, one-month lag | Five-month lag | 12-month payoff, one-month lag |
|---|---:|---:|---:|
| 36 months | 4.60% | 2.67% | 15.80% |
| 60 months | 6.50% | 3.71% | 12.08% |

This descriptive analysis pools vintages and never supplies model inputs. Recent cohorts have less follow-up. Do not interpret these estimates as a validated 12-month default probability.

## Model and evidence limits

- A multiclass LightGBM predicts continuation, cessation or payoff conditional on survival to each interval. Six-month intervals run through month 30 or 54. A five-month interval ends immediately before maturity. The final open interval allocates remaining mass between the two terminal outcomes. Only completed event-free intervals contribute for censored loans.
- Each interval's incidence increment equals survival at its start times its conditional event probability. The raw curves sum with survival to one. For final classification only, a separate sigmoid calibrates terminal cessation incidence on the previous year's same-term loans. The policy uses this calibrated score.
- The model uses 98 origination features plus interval start, 12-month training and six-month calibration half-lives. Base training ends two issue years before each test. Supervised feature maps use resolved training rows. Only ten censored records occur in the latest training fold and none in the others. The matched benchmark therefore provides little evidence on performance with widespread censoring.
- Test windows are January–September of 2013–15 for three-year loans and 2012–13 for five-year loans. The separate 2012 three-year check scored .65257 AUC and .11730 Brier. It is excluded from the comparison. The prior-year outcomes may have resolved after the historical decision date. Dated loan histories are needed for an as-of validation.

## Reproduction

From the project root with the accepted archive and V5 score cache available, run `python3 -m src.survival_v6` and then `python3 -m src.survival_summary`. If the V5 cache is absent, first follow the score-generation step in PROFIT_V5.md. Run `python3 -m pytest -q`. Verify the archive with `(cd checkpoints/v6 && shasum -a 256 -c SHA256SUMS)`. Code, test source and aggregate results are saved. Fitted models and borrower-level records are excluded.

[Version summary](../../artifacts/survival_v6_summary.csv) · [Horizon and policy results](../../artifacts/survival_v6.json) · [Monthly life tables](../../artifacts/survival_v6_life_table.csv)
