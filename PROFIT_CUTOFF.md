# Approval cutoffs and simulated profit

The API refers loans with estimated default probability at or above 0.19 for 36 months and 0.33 for 60 months. The simulation assumes that every referral goes unfunded and every other loan is funded. It can only evaluate loans LendingClub actually funded.

## Where the gain came from

| Issue year | Fund all ($M) | Served cutoffs ($M) | Difference ($M) |
|---|---:|---:|---:|
| 2013 | 97.50 | 85.51 | −11.99 |
| 2014 | 83.98 | 103.47 | +19.50 |
| 2015 | −88.07 | 24.12 | +112.19 |
| Total | 93.40 | 213.10 | +119.70 |

Totals use unrounded amounts. The cutoffs were selected on these years and some loans also contributed to model development. The estimate is retrospective. At 7% funding cost the served policy loses about $62M.

The base case deducts principal funded, collection fees, 1% servicing on receipts and 5% annual funding on estimated dollar-years outstanding. Unfinished loans add an assumed 90% of remaining principal if current and 10% otherwise, with no further interest. This matters especially for recent 60-month loans. The simulation omits taxes, other operating costs and changes in applicant behavior.

## Would accounting for interest help?

For each term we used the previous issue year's loans to estimate profit per dollar from default probability, its square and the loan rate. The regression weights loans by funded amount. The rate-aware rule funds loans with positive estimated margins. The lowest-rate baseline funds the same number as the served cutoffs.

| Policy | 36m funded ($M) | 36m profit ($M) | 60m funded ($M) | 60m profit ($M) |
|---|---:|---:|---:|---:|
| Fund all | 1,129.51 | −19.969 | 233.47 | 18.897 |
| Lowest rates | 864.48 | −9.579 | 157.54 | 12.216 |
| Served cutoffs | 868.51 | −3.732 | 161.89 | 16.521 |
| Rate-aware | 580.24 | 0.772 | 207.98 | 18.911 |

These are October–December originations in 2015 for 36 months and 2013 for 60 months. All 100,699 loans are included, even those without final outcomes.

**Keep the current cutoffs for now.** The alternative improved simulated profit in both samples, but lent $288M less on shorter loans and $46M more on longer loans. On longer loans it beat funding everyone by only about $14,500. Both samples cover one quarter and prior-year outcomes may have been unavailable at decision time. A switch needs a comparison at equal funding budgets across later cohorts using only outcomes known at scoring time.

## Reproduce

With the [model and data](RETRAIN.md) in place, run `python -m src.profit_cutoff --funding-cost 0.05` for the [cutoff analysis](artifacts/profit_cutoff.json) and `python -m src.review_audit` for [annual results and policy comparisons](artifacts/review_audit.json).
