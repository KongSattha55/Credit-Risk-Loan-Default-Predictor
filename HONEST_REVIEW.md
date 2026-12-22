# Honest review

Reviewed 2026-12-22 at commit `451911e`. This is an AI-assisted self-review: Claude wrote it and also wrote parts of the project, so it is not independent.

**As a portfolio project, this is strong: 8 out of 10. As a real lending system, it is not ready: 4 out of 10.** The evaluation work is careful and unusually open about failure. The model itself adds only a little to what LendingClub already knew, and its profit depends heavily on the year and the funding cost.

Scores are judgements. Every number below was measured on the project's own data.

## Scorecard

| Area | Score | Why |
|---|---:|---|
| Problem and data handling | 8 | Leakage is controlled, and only finished loans are used for training |
| Evaluation method | 9 | Time-based tests, a backtest, frozen checkpoints and published negative results |
| Predictive power | 5 | A small gain over the interest rate alone |
| Probability quality | 7 | Within about 1 to 2 points on later loans |
| Business value | 5 | Helps in bad years, costs money in good ones |
| Engineering | 8 | 299 tests, CI, one bundle shared by the API and dashboard |
| Fairness | 3 | First check is below; nothing has been done about it |
| Readiness for real use | 3 | No login, logging, monitoring or container |
| Documentation | 6 | Honest and thorough, but long and partly out of date |

## Three findings that matter most

### 1. The model adds little beyond LendingClub's own price

LendingClub sets the interest rate from its own view of risk. Average AUC over five groups of finished loans:

| Inputs | AUC | Brier (lower is better) |
|---|---:|---:|
| FICO score alone | .595 | |
| Interest rate alone, no model | .640 | |
| Model with borrower data only | .648 | .14318 |
| Model with grade, rate and payment only | .649 | .14315 |
| **Full model** | **.659** | **.14223** |

- The full model gains .019 AUC over simply sorting by interest rate.
- For 60-month loans from 2013, the grade and rate inputs alone did slightly better (.620 against .618).
- Borrower data alone nearly matches LendingClub's pricing. That is a respectable result and worth showing off.

### 2. The cutoffs do not always make money

Simulated profit at a 5% funding cost, in millions of dollars:

| Loans | Approve everyone | Model cutoffs | Difference |
|---|---:|---:|---:|
| 36 months, 2013 | 39.7 | 37.6 | −2.1 |
| 36 months, 2014 | 23.3 | 36.9 | +13.6 |
| 36 months, 2015 | −45.6 | −1.3 | **+44.3** |
| 60 months, 2013 | 57.9 | 48.0 | **−9.9** |
| 60 months, 2014 | 60.7 | 66.6 | +5.9 |
| 60 months, 2015 | −42.5 | 25.4 | **+67.9** |
| **Total** | **93.4** | **213.1** | **+119.7** |

The $213M headline is real within the simulation, but it needs context:

- **Approving everyone already earns $93M.** The model's contribution is about $120M, and nearly all of it comes from 2015.
- **In 2013, a good year, the model cost $12M** by turning away loans that paid off.
- **The model trained on some of these loans, and the cutoffs were chosen on them.**
- **33% of the 2015 60-month loans and 17% of the 2014 ones had not finished.** Their profit is partly assumed.

A stricter check uses loans the model never trained or calibrated on. The cutoffs were still chosen on years that include them.

| Later loans | Approve everyone | Same number, lowest interest rates | Model cutoffs |
|---|---:|---:|---:|
| 36 months, Oct–Dec 2015 | −20.0 | −9.6 | **−3.7** |
| 60 months, Oct–Dec 2013 | **18.9** | 12.2 | 16.5 |

The model picks better loans than the interest rate does, by $5.9M and $4.3M. But it still loses money on 36-month loans, and approving every 60-month loan would have earned more.

### 3. Lower-income borrowers are referred far more often

On 100,610 later loans, by income group:

| Income | Referred | Referred among those who repaid | Predicted default | Actual default |
|---|---:|---:|---:|---:|
| Lowest fifth | 48% | 43% | 20.9% | 20.2% |
| Middle fifth | 23% | 19% | 15.6% | 16.2% |
| Highest fifth | 9% | 7% | 10.7% | 11.6% |

The probabilities are about right for each group, so this is not a simple error. Still, a low-income borrower who would have repaid is about six times as likely to be referred as a high-income one. Referral rates by state also range from 16% to 36%, and state is a model input.

The data has no age, sex or race, so legal fairness cannot be tested here. A real lender would have to test it.

## What is good

- **It measures the right thing.** Most LendingClub projects ignore unfinished loans or let later information leak in. This one found both problems and fixed them.
- **It reports failure.** V6, V7, V10 and V11 did not clearly help, and the reports say so.
- **It found and fixed its own serious bugs.** The API once used another model's cutoff and caught 14% of defaults instead of 69%.
- **It goes past accuracy.** Calibration, loss size, profit and stress tests are what credit teams care about.
- **It is reproducible.** CI runs on every push, and checkpoints have checksums.

## What is weak

- **Too many experiments, too little new information.** Eleven versions reuse the same five groups of loans. V5 to V11 mostly differ by less than the noise.
- **Research and product are separate.** The most useful research result, approving on risk and interest rate together, is not in the served model, which uses a fixed cutoff per term.
- **One lender, one period.** The data ends in 2018, with no recession and no COVID.
- **Only approved loans.** Nothing here is proven for applicants LendingClub rejected.
- **The API could not go live.** It has no login, no request logging and no monitoring, and it gives no reason for a decision. US lenders must explain a refusal.
- **Partial applications are unreliable.** With only the required fields, 35% of loans land in a different risk band.
- **The documentation is too big.** There are 19 documents, including this one, and `doc.md` still describes the old model in places. A newcomer should read only the README, the guide and this review.
- **Small loose ends.** There is no licence file, and the linter reports 76 mostly cosmetic issues.

## What to do next

In order of value for the effort:

1. **Stop adding versions.** A twelfth on the same loans will not teach much.
2. **Lead with the honest result.** Say the model adds .019 AUC over the interest rate and about $120M over approving everyone, mostly in one bad year.
3. **Serve the rate-aware rule**, or explain why not. It may help with the 60-month problem in finding 2, but test that first.
4. **Test without state**, and publish the fairness table for each new model.
5. **Return reasons with each decision.** The SHAP values already exist.
6. **Trim the documents.** Archive the version reports and cut `doc.md` down.
7. **Add login, logging and a Docker image**, only if you want to show deployment skills.

## If this comes up in an interview

- **Strongest story:** "My test data was misleading because unfinished loans were missing. Here is how I found it and what changed."
- **Hardest question:** "Why not just use LendingClub's grade?" Answer with finding 1, not with the AUC alone.
- **Do not claim** that the model would have earned $213M, that it is production-ready, or that it is fair.

## Limits of this review

- The new checks were one-off scripts that are not in the repository. The AUC tests use the served recipe, refitted for each group as in `src/retrain_backtest.py`.
- Profit is simulated and ignores taxes, operating costs beyond a servicing fee, and the effect of declining customers.
- The income and state results cover late-2015 36-month and late-2013 60-month loans only. Late loans count as defaults there.
