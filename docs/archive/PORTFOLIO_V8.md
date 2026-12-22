# V8 · Portfolio selection under a common funding budget

**V8 earned $1.14M more simulated profit than V7 and incurred $11.67M less observed net principal loss.** Both deployed about $2.695B. V8 won on profit in 27 of 45 monthly term groups and four of five cohorts. The 2015 three-year cohort contributed $0.91M of the gain. Keep the result as a research benchmark.

## Comparable portfolios

Before imposing budgets, the replay reproduced all seven prior profit totals within one cent. The table below reranks the same 404,219 previously funded loans under new budgets. The original unrestricted results remain in [V7](LOSS_V7.md). All dollar figures below are millions of USD, cumulative over loan lives. Loss means net principal loss. Profit also includes interest, fees and funding costs.

| Ranking | Profit | Observed loss | Charge-off share | 95% VaR | 95% CVaR |
|---|---:|---:|---:|---:|---:|
| V1 pooled | 76.86 | 224.62 | 15.26% | 424.75 | 510.25 |
| V2 blend | 80.12 | 217.63 | 14.75% | 411.66 | 496.49 |
| V3 temporal | 82.71 | 212.68 | 14.46% | 405.62 | 490.21 |
| V4 lowest charge-off probability | 53.00 | 112.15 | 8.00% | 269.19 | 339.94 |
| V5 rate-aware stack | 83.55 | 211.62 | 14.38% | 403.62 | 488.11 |
| V6 competing risks | 82.85 | 213.97 | 14.67% | 409.28 | 493.99 |
| V7 loan-level severity | 84.63 | 210.37 | 14.33% | 400.92 | 484.99 |
| V8 tail-risk penalty | **85.76** | **198.70** | **13.60%** | **382.82** | **465.14** |

V8 selected 190,461 loans, of which 25,905 charged off. V4 had the lowest losses and the lowest profit. V8 retains V4 probabilities and V7 severity estimates, so the change affects selection rather than prediction accuracy. V8's expected principal loss was $171.36M, $27.34M below the observed loss. Treat the absolute risk estimates cautiously.

## Decision rule

- In each issue month and contractual term, allocate 50% of the historical funded principal. This is a deployment target with a hard cap. Rank whole loans per dollar, skipping loans that do not fit. The greedy rule can include negative scores to fill the target. It does not guarantee the global integer optimum. No carryover or recycling of principal is modeled.
- V1, V2, V3, V5 and V6 rank by the prior year's rate-aware predicted margin. V4 ranks by lowest predicted probability because its historical F1 cutoff cannot enforce the same budget. V7 adds expected loss to the margin regression. Historical binary thresholds are used only in the unrestricted replay.
- V8 subtracts 10% of the excess of stressed principal loss over expected principal loss per dollar from the V7 margin. The stressed component averages 256 points across the worst 5% of a shared Gaussian factor. This penalty is additive because the same adverse factor raises all conditional default probabilities. The summary's risk-adjusted metric applies this penalty to retrospective profit.
- All versions face the same V4 probabilities and V7 severities in risk measurement. The model uses 20,000 seeded common economic shocks and a 15% latent asset correlation. It averages individual default risk conditional on each shock, grouping probabilities in 0.001-wide bins. VaR is the 95th percentile of simulated principal loss. CVaR averages the worst 1,000 scenarios. This large-pool approximation omits individual default noise, changing recoveries, sector shocks and separate economic paths across vintages.

## Sensitivities

| Funding target | V7 profit | V8 profit | V8 profit at 7% funding cost |
|---|---:|---:|---:|
| 30% | $64.58M | $65.61M | $20.60M |
| 50% | $84.63M | $85.76M | $10.51M |
| 70% | $93.16M | $94.07M | −$11.52M |

The base case uses V5's 5% annual funding cost. At the 50% target, increasing loss severity by ten percentage points reduced V8 profit to $48.45M. Changing latent correlation from 5% to 30% raised V8 CVaR from $321.03M to $638.49M. V7's corresponding estimates were $336.60M and $662.31M.

A 5% penalty yielded $85.14M profit and $475.00M CVaR. A 20% penalty yielded $85.78M and $446.68M. Keep the prespecified 10% benchmark separate from these sensitivity runs. The heavier penalty deserves a fresh test before adoption.

These five cohorts were reused for development. Previous-year repayment outcomes may have become known after historical scoring dates. Selection assumes a complete monthly batch of historically funded loans. Rejected applications and actual funding constraints are unobserved. No live lending rule was changed.

## Reproduction

From the project root with the V7 caches, run `python3 -m src.portfolio_v8` then `python3 -m pytest -q`. To recreate missing inputs, follow LOSS_V7.md. Verify this checkpoint with `(cd checkpoints/v8 && shasum -a 256 -c SHA256SUMS)`. It includes the experiment code, tests, dependency specifications, report and aggregate results. It relies on the shared project modules and previous checkpoints. No borrower records are archived.

[Summary](../../artifacts/portfolio_v8_summary.csv) · [Monthly results](../../artifacts/portfolio_v8_monthly.csv) · [Budget sensitivity](../../artifacts/portfolio_v8_budgets.csv) · [Risk scenarios](../../artifacts/portfolio_v8_risk.csv)
