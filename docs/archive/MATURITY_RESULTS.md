# Phase 1 · Charge-off and loan maturity

**Keep the served model unchanged.** Use the mature cohorts for retrospective evaluation of charge-off. The experiment substantially improves outcome coverage but shows no predictive gain from filtering or splitting models by term.

## Outcome and eligibility

A positive outcome is a recorded charge-off, a negative is fully paid, including both historical credit-policy variants. All other statuses remain unresolved, including Default and Late. This is a final-status proxy for lifetime charge-off, not a 12-month probability. The snapshot lacks complete event histories.

March 2019 is the latest payment month (853,003 rows), an inferred observation month. Two April credit pulls do not establish full April payment coverage. I allowed six extra months for late resolution after contractual maturity. This is an experimental assumption. Apply the age rule to all issued loans before selecting outcomes, even for early payoffs.

| Test issue months | Term | Issued | Charge-offs | Paid | Unresolved | Charge-off rate bounds |
|---|---:|---:|---:|---:|---:|---:|
| Jan–Sep 2015 | 36 | 194,363 | 28,994 | 165,363 | 6 | 14.917–14.921% |
| Jan–Sep 2013 | 60 | 22,503 | 5,672 | 16,831 | 0 | 25.206% |

Bounds assign all unresolved cases to repayment or charge-off. Four were current and two late. Exclude these six from scoring.

## Controlled comparison

The served model trained on these years. To avoid scoring it on training loans, refit its recipe with earlier splits. For 36 months train through 2013 and calibrate in 2014. For 60 months train through 2011 and calibrate in 2012. Use the same 98 columns, saved LightGBM settings, 26 trees and sigmoid calibration. Each fit learns caps, medians and encoding statistics from its own training rows. Test loans and charge-off labels are identical across each column pair.

| Training and calibration rule | 36 AUC ↑ | 36 Brier ↓ | 60 AUC ↑ | 60 Brier ↓ |
|---|---:|---:|---:|---:|
| Original status rules, pooled | .68751 | .120221 | .62366 | .182044 |
| Terminal outcomes only, pooled | .68760 | .120220 | .62366 | .182044 |
| Terminal and mature, pooled | .68722 | .120485 | .62366 | .182044 |
| Terminal and mature, same term only | .68664 | .120435 | .61430 | .183522 |

For the 60-month comparison all earlier training and calibration loans already met the tighter rules. Term specialization cut training from 42,535 to 11,001 loans. For 36 months, the mature pooled model predicted 12.96% against 14.92% observed. Assess calibration drift before promotion. Small differences are descriptive, with no significance claim.

These are retrospective comparisons. Earlier issue years can still have outcomes realized after later loans originated. Hyperparameters came from the current project. An as-of simulation requires dated outcomes or sufficiently separated historical windows.

## Direct comparison with the served artifact

No 2017–18 loan meets the age rule. The following diagnostic scores only terminal cases, covering 169,806 of 665,090 three-year loans and 55,805 of 273,731 five-year loans. The served model predicts a broader event and learned from more recent vintages. These results cannot establish which model best estimates lifetime risk for all borrowers.

| Model | 36 AUC ↑ | 36 Brier ↓ | 60 AUC ↑ | 60 Brier ↓ |
|---|---:|---:|---:|---:|
| Served sigmoid | .70318 | .139078 | .66855 | .198340 |
| Mature pooled | .68918 | .142896 | .63259 | .205773 |
| Mature same term | .69026 | .143125 | .62459 | .205346 |

## Reproduce

Run `python -m src.maturity` with the accepted archive, current serving bundle, calibrated pickle and original feature parquet present. The command rebuilds a local interim cache, saves four experimental pickles under `data/interim/`, and writes [all metrics and counts](../../artifacts/maturity_comparison.json). Each pooled fit uses the date split for its indicated test term. The existing cleaning, training and serving defaults remain unchanged. Run `python -m pytest -q` for regression tests.
