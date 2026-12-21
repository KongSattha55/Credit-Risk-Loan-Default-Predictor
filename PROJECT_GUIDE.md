# Project guide: what each step does and what to learn from it

This project predicts whether a LendingClub loan will be charged off, using only what is known when the loan is issued. It then turns that probability into an approval decision. This guide walks through each step in order: what we did, why, and the lesson to take away.

Numbers are from this project's own results. Profit figures are simulations on past loans, not real earnings.

| Step | One-line lesson |
|---|---|
| [1. Cleaning](#1-data-cleaning) | Who is in your data matters more than how you clean it |
| [2. Leakage](#2-leakage-control) | Ask "did we know this on the day of the decision?" about every column |
| [3. Features](#3-feature-engineering) | Learn every map, cap and median from training rows only |
| [4. Splitting](#4-splitting-by-time) | Test on the future, and only on loans that had time to finish |
| [5. Training](#5-training-and-tuning) | Check why training stopped, not only the final score |
| [6. Calibration](#6-calibration) | Good ranking does not mean correct probabilities |
| [7. Evaluation](#7-evaluation-and-model-comparison) | Compare models on the same rows with the same data budget |
| [8. Explanations](#8-explaining-predictions) | Explain the model you serve, not a similar one |
| [9. Expected loss](#9-expected-loss) | Risk in dollars needs three numbers, not one |
| [10. Cutoffs](#10-choosing-the-cutoff) | The decision rule can matter more than the model |
| [11. Serving](#11-serving-the-model) | Training and serving must prepare data identically |
| [12. Testing](#12-testing-and-ci) | Turn every bug you find into a test |
| [13. Experiments](#13-the-experiments-v1-to-v11) | Small gains on reused test data may not be real |
| [14. Retraining](#14-the-retrain) | Define "better" before you see the result |

## 1. Data cleaning

**What we did.** Started from 2,260,701 accepted loans and kept the 1,369,566 with a usable outcome. Text such as `" 36 months"` and `"13.5%"` becomes numbers, extreme incomes are capped, and gaps are filled with medians.

**What to learn.** Dropping unfinished loans looks harmless but changes the population. A 2018 loan only has an outcome if it defaulted or was repaid early; ordinary loans still being paid disappear. That is why the 2017+ data shows a 26% default rate, while finished 36-month loans show about 15%. This is called **selection bias** (or censoring).

**Code:** `src/data_cleaning.py` · **Try it:** count loans kept and dropped by issue year and term.

## 2. Leakage control

**What we did.** Kept one list of columns that only exist after a loan is issued, such as payments, recoveries and settlement status. Tests fail if any of them reaches the model.

**What to learn.** Leakage makes a model look excellent in testing and fail in use. It can be subtle: `loan_age_months` and a credit history counted to 2019 both quietly contained the loan's age. Credit history is now counted to the issue date.

**Code:** `src/leakage.py` · **Try it:** add `total_pymnt` in a scratch copy and watch the AUC jump.

## 3. Feature engineering

**What we did.** Converted grades to numbers, built ratios such as loan to income, took logs of skewed amounts, and replaced state and purpose with their smoothed historical default rates.

**What to learn.**
- **Target encoding** uses the outcome, so its values must come from training rows only.
- **Smoothing** pulls small groups towards the average, so a state with few loans does not get an extreme value.
- More columns are not always better. Fourteen fields were not collected before late 2015, so 98% of their training values were a filled-in median. We removed them, along with one feature the API could never supply. The model now has 83 features instead of 98.

**Code:** `src/feature_engineering.py`

## 4. Splitting by time

**What we did.** The served model trains on finished loans, calibrates on each term's newest 12 months of finished loans, and never fits on 2017+ loans.

| Part | Loans | Default rate | Issued |
|---|---:|---:|---|
| Train | 305,344 | 13.6% | 2007-06 to 2014-09 |
| Calibration | 270,412 | 15.9% | 2012-10 to 2015-09 |
| Test 2017+ (resolved early only) | 240,864 | 26.3% | 2017-01 to 2018-12 |

**What to learn.** A random split lets the model learn from the same months it is tested on. A time split copies real use. Time alone is not enough, though: the test loans also need time to reach an outcome. So the fairest scores here come from the **backtest** in step 14, which uses finished loans.

**Code:** `src/splits.py`

## 5. Training and tuning

**What we did.** Used LightGBM, which builds many small decision trees, each correcting the previous ones. Optuna searched for good settings.

**What to learn.** The original model stopped after **26 trees**. Early stopping was watching three metrics at once, and log loss worsened early because class weighting inflates raw probabilities. Ranking was still improving. Watching AUC alone gives **810 trees**. When a model looks weak, check how training ended before trying a more complex one.

**Code:** `src/tune_lightgbm.py` · **Try it:** plot AUC and log loss by tree count and see them disagree.

## 6. Calibration

**What we did.** Fitted a sigmoid curve that turns raw scores into probabilities, using loans the trees did not train on.

**What to learn.** **AUC** asks whether risky loans rank above safe ones. The **Brier score** asks whether the probabilities themselves are right. A model can do well on one and badly on the other. Calibration also only holds for a similar population: one fitted on loans with a 24% default rate overstates risk for a normal book with 15%.

**Code:** `src/calibrate.py`, `src/calibration_classes.py`

## 7. Evaluation and model comparison

**What we did.** Compared six models on identical rows, each trained on all 305,344 training loans.

| Model (2017+ test) | AUC | Brier |
|---|---:|---:|
| **Served LightGBM, calibrated** | **0.7062** | **0.1828** |
| XGBoost | 0.7003 | 0.1880 |
| LightGBM, default-style settings | 0.6990 | 0.2204 |
| Random forest | 0.6944 | 0.2182 |
| Logistic regression | 0.6928 | 0.2313 |
| Only FICO and grade | 0.6693 | 0.2348 |

**What to learn.** Two columns, FICO and grade, already reach 0.669. Always include a simple baseline: it shows how much the complexity really adds. AUC near 0.70 is normal for loan data, so be suspicious of anything near 0.95. The Brier gap is partly unfair, because only the served model is calibrated.

**Code:** `src/model_comparison.py`

## 8. Explaining predictions

**What we did.** Used SHAP, which splits each prediction into a contribution from every feature. The strongest are sub-grade, accounts opened in the last 24 months, and interest rate times term.

**What to learn.** The dashboard once explained a different model from the one making the prediction. The reasons looked sensible, so nobody noticed. Also, SHAP shows what the model uses, not what causes default. Much of the signal is LendingClub's own grade and price.

**Code:** `src/explain_shap.py`, `src/explain_utils.py`

## 9. Expected loss

**What we did.** Expected loss = probability of default × share lost if it defaults × amount lent. We measured the share lost from charged-off loans: about 60%, not the 45% first assumed.

**What to learn.** These three parts are called **PD, LGD and EAD**, the basic vocabulary of credit risk. Replace assumed values with measured ones when the data allows it.

**Code:** `src/business_risk.py`, `src/estimate_lgd.py`

## 10. Choosing the cutoff

**What we did.** Chose a cutoff for each loan term by simulated profit: refer 36-month loans at a probability of 0.19 or more, and 60-month loans at 0.33 or more.

**What to learn.** A model gives a probability; a business needs a decision. The F1 score ignores money, so its cutoff turned away many profitable 60-month loans. The answer also depends on assumptions: at a 7% funding cost, 36-month loans lose money at almost any cutoff. Always show how sensitive the answer is.

**Code:** `src/profit_cutoff.py` · **Details:** [PROFIT_CUTOFF.md](PROFIT_CUTOFF.md)

## 11. Serving the model

**What we did.** A FastAPI service and a Streamlit dashboard load one bundle holding the features, cutoffs, medians and metrics. Loading fails if the bundle does not match the model file.

**What to learn.** Two real bugs here:
- The API compared one model's probability with **another model's cutoff** and caught 14% of defaults instead of 69%.
- Missing inputs were filled with 0 in the API but with medians in training. This is **training-serving skew**. With zeros, the new model would overstate risk by 15 points for a typical dashboard form; with medians, by 1 point.

**Code:** `src/serving.py`, `src/inference_fe.py`, `api/main.py`, `app/main.py`

## 12. Testing and CI

**What we did.** Tests cover cleaning, leakage, splits, calibration, serving and the experiments. GitHub Actions runs them on every push.

**What to learn.** Passing on your own machine proves little: a clean copy of this project once failed 24 checks because files were missing from Git. Pin library versions, test a clean copy, and add a test for each bug you fix.

**Code:** `tests/`, `.github/workflows/tests.yml`

## 13. The experiments, V1 to V11

All use finished loans, trained on earlier years and tested on later ones.

| Version | Idea | Result | Lesson |
|---|---|---|---|
| [V1](MATURITY_RESULTS.md) | Score only loans old enough to finish | Fairer test, no gain in accuracy | Fix the measurement before the model |
| [V2](EXPERIMENTS.md) | Shallower trees, blending | AUC 0.655 → 0.658 | Simpler trees can generalise better |
| [V3](TEMPORAL_V3.md) | Give recent loans more weight | Best cohort-level default rates | Lending conditions drift over time |
| [V4](ENSEMBLE_V4.md) | CatBoost, logistic regression, stacking | AUC 0.660 | Ensembles add a little accuracy and a lot of upkeep |
| [V5](PROFIT_V5.md) | Approve using risk **and** interest rate | Profit $61M → $103M | The rule added far more than the models |
| [V6](SURVIVAL_V6.md) | Predict when borrowers stop paying or repay | No better than V5 | A richer method can still lose |
| [V7](LOSS_V7.md) | Predict the size of each loss | +$0.5M (0.5%) | Too small to call a win |
| [V8](PORTFOLIO_V8.md) | Pick a portfolio under one budget, penalising extreme losses | +$1.1M over V7, $11.7M less loss | Manage the whole portfolio, not one loan at a time |
| [V9](MACRO_V9.md) | Penalise loans that suffer most in a recession or rate rise | +$0.15M over V8, won 2 of 5 groups | Stress tests show how a portfolio could fail, even when they do not raise profit |
| [V10](VALIDATION_V10.md) | Retest every version on 100,548 later loans; try averaging V8 and V9 | No clear winner over V8 | "Not significant" from six months of data says little |
| [V11](CALIBRATION_V11.md) | Adjust probabilities using the previous year's results | Average gap 1.57 → 1.37 points, no change on later loans | Check whether one group explains the whole gain |

**What to learn.** With the same rate-aware rule, V3 to V6 earn about the same profit, and their differences are within month-to-month noise. All versions were tested on the same five groups of loans. The more often you reuse a test set, the more likely a small gain is luck.

Two cautions when reading V10 and V11:
- **V10's later test is small.** With six months and nine comparisons, no result could pass the corrected significance test. Its profit ranges are also too narrow, because each year has only three months to resample.
- **V11's gain comes from one group,** 36-month loans from 2013. It also chose its method on the same loans used to fit the original probabilities, which favours leaving them unchanged. For late-2015 36-month loans it still predicted 12.5% defaults against 14.8% observed.

## 14. The retrain

**What we did.** Combined the fixes above, tested them on the five groups of finished loans, and replaced the served model only because it won on average.

| Average of five groups | Old recipe | New recipe |
|---|---:|---:|
| AUC (higher is better) | 0.6548 | **0.6591** |
| Brier (lower is better) | 0.14350 | **0.14223** |

**What to learn.** We looked at the average and at each group. The new recipe is slightly worse on both 2013 groups, and saying so is part of the result. On later loans it never saw, the served model predicted 14.2% defaults against 14.8% observed for 36 months, and 26.7% against 25.0% for 60 months. Changing one thing at a time also showed that cleaner features alone did not help; training for longer did.

**Code:** `src/retrain_backtest.py` · **Details:** [RETRAIN.md](RETRAIN.md)

## What to study next

1. **Fairness:** the model uses the borrower's state. Compare approval rates and errors between groups.
2. **A model without grade and interest rate:** how much does it know beyond LendingClub's own opinion?
3. **Rejected applicants:** we only see loans that were approved, so nothing here is proven for people who were refused.
4. **Monitoring:** how would you notice the model getting worse once it is live?
