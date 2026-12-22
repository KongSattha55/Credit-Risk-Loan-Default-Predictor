# V5 · Profit-based approval with V4 stacking

**The approval rule drove most of the gain.** On 404,219 previously funded loans, V5 generated an estimated $102.66M in cumulative net cash flow versus $60.89M for the V4 stack with an F1 cutoff. The share charged off among approvals rose from 9.74% to 14.17%. At 7% annual funding cost the same V5 decisions lost $5.95M. Keep this as a research benchmark.

## Comparing the same policies across versions

Each cell is simulated lifetime profit in USD millions, summed across five matched cohorts. These are reconstructed historical decisions with different capital requirements. F1 is a common comparison rule applied here to each historical model. Earlier checkpoints did not report these profits.

| Score source | F1 cutoff | Profit cutoff | Rate-aware | Rate-aware approval | Rate-aware profit / funded |
|---|---:|---:|---:|---:|---:|
| V1 mature pooled | 53.25 | 83.08 | 94.80 | 73.67% | 2.30% |
| V2 blend | 53.18 | 85.76 | 99.60 | 70.24% | 2.53% |
| V3 combined | 60.83 | 90.68 | **102.69** | 69.58% | 2.65% |
| V4 stack | 60.89 | 91.23 | **102.66 (V5)** | 68.71% | **2.68%** |

Approving every historical loan yields $71.30M on $5.39B funded. V5 selects 277,757 loans, including 39,356 charge-offs, and earns $253,977 per 1,000 loans considered. V3 with the same rule earns $24,754 more but uses $46.44M more principal. No fixed capital budget was imposed. Margins are cumulative, not annualized.

## How V5 makes decisions

1. Refit each checkpoint recipe on the original data windows and verify test classification metrics within 0.0000001. Use V4's temporally weighted stack without changing its probabilities. Cash flows are aligned by row and checked against seven source fields. They never enter the charge-off models.
2. For each term, use the previous issue year to develop all three rules. This year is also used for calibration and stacking. Maximize F1 for flagging charge-offs, or maximize summed net cash flow over probability cutoffs from 0 to 1 in steps of .01. Both approve below the cutoff.
3. For V5, use the project's rate-aware rule. Fit a funded-amount-weighted regression of profit per dollar on an intercept, charge-off probability, its square and the quoted interest rate. Approve when estimated profit per dollar is positive. Only scores and quoted rates enter the held-out decision. There is no single V5 cutoff.
4. Evaluate January–September issues in 2013–15 for 36 months and 2012–13 for 60 months. The separate 2012 three-year check is excluded from totals. V5 beats V4 F1 in all five cohorts and the profit cutoff in three. In the largest cohort (2015 three-year), V5 earned $3.51M versus a $6.78M loss for the profit cutoff.

## Sensitivity with approvals held fixed

| V5 scenario | Estimated profit |
|---|---:|
| Funding 3% | $211.27M |
| Funding 5% | $102.66M |
| Funding 7% | −$5.95M |
| Principal loss severity 10 percentage points higher | $47.79M |
| Principal loss severity 10 percentage points lower | $157.40M |

Sum recorded principal, interest, late fees and recoveries. Deduct 1% of receipts for servicing, collection fees, funded principal and financing cost. Approximate dollar-years by interest paid divided by contractual annual rate plus five months on charged-off unpaid principal. Severity stresses move net loss on charged-off loans only, bounded by zero and funded principal. Funding and interest stay fixed for those stresses.

The March 2019 snapshot cannot reconstruct which outcomes were known at each historical decision date. Prior-year outcomes may have resolved later. The same cohorts informed earlier model selection. Results exclude rejected applicants, operating overhead, taxes, capital charges and alternative uses of unallocated funds. No deployment or actual lending decisions occurred.

## Reproduction

Run `PYTHONPATH=.venv/cb-only python3 -m src.profit_scores` in this workspace, then `python3 -m src.profit_v5`. With CatBoost installed per requirements-v4.txt, omit the PYTHONPATH prefix. The first command checks V1–V4 and creates a local ignored score cache. The second writes [portfolio totals](../../artifacts/profit_v5_summary.csv) and [cohort results](../../artifacts/profit_v5_folds.csv). The version column identifies the score source. The strategy column identifies V5. Only aggregate results, code, dependency specifications and documentation are checkpointed. Verify with `(cd checkpoints/v5 && shasum -a 256 -c SHA256SUMS)`.
