# V7 · Loan-level exposure, recovery and expected loss

**Keep V7 as a research candidate.** The new policy earned the highest simulated profit, $103.19M, while funding $49.57M less than V5. Its aggregate loss forecast was $21.79M low. The gain over V5 was $529,002 (0.52%), positive in three of five cohorts. Production is unchanged.

## Matched results

The same 404,219 funded loans produced 60,067 charge-offs and $430.34M of observed net principal loss. Loss errors are loan-weighted dollars across all loans before approval. Profit uses each version's selected portfolio. V1–V6 expected losses are new reconstructions using each version's probability and a common historical severity benchmark. Their profit numbers come from the frozen V6 comparison.

| Version | Expected loss | Mean absolute error | Root mean squared error | Approval | Simulated profit |
|---|---:|---:|---:|---:|---:|
| V1 pooled | $403.78M | $1,664.06 | $3,193.74 | 73.67% | $94.80M |
| V2 blend | $411.63M | $1,673.49 | $3,188.94 | 70.24% | $99.60M |
| V3 temporal | $412.10M | $1,663.44 | $3,181.52 | 69.58% | $102.69M |
| V4 stack, F1 | $412.49M | $1,662.71 | $3,180.54 | 65.10% | $60.89M |
| V5 stack, rate-aware | $412.49M | $1,662.71 | $3,180.54 | 68.71% | $102.66M |
| V6 competing risks | $420.93M | $1,683.95 | $3,189.35 | 71.01% | $102.03M |
| V7 stack, loan-level severity | $408.55M | $1,646.61 | $3,181.11 | 67.37% | $103.19M |

V6 came closest to the portfolio total. V4 and V5 had the smallest squared-error measure. V7 reduced absolute error, but the 2015 three-year cohort alone had a $26.41M shortfall. V7 severity RMSE improved on all three 36-month cohorts and worsened on both 60-month cohorts. The extra 2012 three-year check is excluded from the table and worsened from $2,738.59 to $2,742.29 in expected-loss RMSE.

## How V7 estimates a loss

At origination, expected principal loss equals V4 charge-off probability × estimated unpaid principal conditional on charge-off × (1 − estimated net recovery fraction). V4, V5 and V7 share a probability model and mean cohort AUC of .660497. V7 changes the dollar estimate and approval policy.

- The archive lacks exact principal at default. Approximate exposure by funded principal less recorded principal repayments, bounded by original funding. Deduct collection fees from recoveries and bound net recovery between zero and unpaid principal. Recovery exceeded that balance on 23 matched charge-offs. Fully paid loans have zero principal loss.
- For each term and test year, fit two LightGBM regressions on earlier mature charge-offs through two years before the test. Use 19 origination fields and a 12-month recency half-life. Weight the unpaid fraction by funding and the recovery fraction by unpaid balance. The benchmark uses the same historical loans and time weights to estimate one net loss fraction per term and fold. Dynamic means borrower-specific with annual refitting. There are no monthly servicing updates.
- Add expected loss divided by funding to the V5 profit regression alongside probability, squared probability and quoted interest. Fit on the prior year and approve positive fitted margins. V4 uses F1. V1–V3, V5 and V6 use the original rate-aware rule. The strategy comparison has no fixed capital limit.

## Reconciling the shortfall

On actual charge-offs, predicted unpaid balances totaled $483.51M versus $484.15M observed. Estimated recoveries were $47.58M versus $53.81M observed. The resulting conditional loss was $435.93M, or $5.59M too high. Replacing actual charge-off indicators with probabilities across the full book moved this estimate down $27.38M to $408.55M. This is an accounting decomposition. It does not isolate a causal calibration error.

The V7 policy selects 272,323 loans with 38,767 charge-offs (14.24%). Its approved portfolio has $270.85M expected and $295.43M observed principal loss. Profit on funded principal is 2.73%. Holding approvals fixed, estimated profit is $210.61M at 3% funding, $103.19M at 5% and −$4.22M at 7%. A ten-percentage-point rise in loss severity reduces base profit to $48.66M.

The historical snapshot gives unequal recovery follow-up. Some prior-year outcomes would have been unknown at scoring time. Losses are undiscounted, profits use V5 assumptions, and only funded borrowers have outcomes. Validate against dated balances and recoveries on later vintages before deployment.

## Reproduction

With the original accepted archive, Phase 1 cache and V5 score cache, run `python3 -m src.lgd_scores`, then `python3 -m src.loss_v7` and `python3 -m pytest -q`. If necessary, rebuild the caches using PROFIT_V5.md. The V6 evaluator now optionally returns scores. Its default behavior and frozen checkpoint are unchanged. V7 verifies historical classification metrics within 0.0000001 before caching scores locally.

[Version totals](../../artifacts/loss_v7_summary.csv) · [Cohort errors](../../artifacts/loss_v7_folds.csv) · [Approval and stress scenarios](../../artifacts/loss_v7_policy.csv)

The checkpoint contains source, tests, dependency specifications, report and aggregate results. Borrower records and fitted regressors are excluded. Verify with `(cd checkpoints/v7 && shasum -a 256 -c SHA256SUMS)`.
