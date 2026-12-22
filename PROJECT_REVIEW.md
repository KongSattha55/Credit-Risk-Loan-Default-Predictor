# Project Review: Credit Risk / Loan Default Predictor

> **This is the first review, from before the fixes and the retrain.** For the current state, see [HONEST_REVIEW.md](HONEST_REVIEW.md).

Reviewed 2026-12-21 at commit `b4dcd1a`. This file describes the project as it actually behaves today and lists what to improve, in order.

**How to read the evidence tags**

- **Measured**: I ran it against your real data, models or repo, and the number is from that run.
- **Code-read**: visible in the code, but not executed.

No model was retrained for the project and no existing file was changed.

---

> **Update, 2026-12-21: Phase 1 is done** in the working tree (not committed). Findings 5.1, 5.3, 5.5, 5.6 and 5.11 and the README conflict are fixed. Sections 1 to 5 below describe the project **before** those fixes. See section 6 for results.

---

## 1. Summary

The foundations are good: a time-based split, a central leakage list, calibrated probabilities, one shared inference transform, and a wide test suite. The main problems are in how the pieces are joined together.

| # | Most important finding | Evidence |
|---|---|---|
| 1 | The API and dashboard compare **one model's probability with a different model's threshold**. They catch 14% of defaults instead of about 69%. | Measured |
| 2 | The served model stopped training after **26 trees**. It is weaker (test AUC 0.701) than the simpler `train.py` model (0.710) whose metrics the app displays. | Measured |
| 3 | GitHub CI has never got as far as running a test. A clean checkout gives 16 failures and 8 errors. | Measured |
| 4 | 60% of 2017 loans and 87% of 2018 loans had no final outcome and were dropped, so the **test set is not representative**. | Measured |
| 5 | Expected loss assumes 45% of the loan is lost. Your own data shows about 65%. | Measured |

**Suggested first step:** fix findings 1 and 3. Both are small and need no retraining.

---

## 2. Project snapshot

| Item | Current state |
|---|---|
| Goal | Predict probability of default (PD) at loan origination |
| Data | LendingClub accepted loans 2007–2018; 2,260,701 raw rows, 1,369,566 labelled |
| Target | 1 = Charged Off, Default, or Late 31–120 days; 0 = Fully Paid |
| Features | 98 numeric |
| Train | Before 2016: 831,051 rows, 18.62% default |
| Validation | 2016: 297,651 rows, 24.46% default |
| Test | 2017 onward: 240,864 rows, 26.27% default |
| Served model | `models/lightgbm_calibrated_sigmoid.pkl` (tuned LightGBM + Platt scaling) |
| Explained model | `mlruns/artifacts/lightgbm_model.pkl` (a different model, from `train.py`) |
| Interfaces | FastAPI (`/health`, `/predict`, `/model-info`) and a four-tab Streamlit dashboard |
| Tests | 210 pass on this machine only (see 5.3) |

### Pipeline

```text
raw CSV
  -> src/data_cleaning.py          -> data/processed/loans_cleaned.parquet
  -> src/feature_engineering.py    -> data/interim/loans_features.parquet
                                    + mlruns/artifacts/encoding_maps.json
     |
     |-> src/train.py              -> lightgbm_model.pkl + lightgbm_metadata.json
     |                                 used for: threshold, displayed metrics, SHAP
     |
     |-> src/tune_lightgbm.py      -> lightgbm_tuned.txt + tuning_metadata.json
           -> src/calibrate.py     -> lightgbm_calibrated_sigmoid.pkl
                                       used for: the actual probability
```

The two branches never meet, and that is the root cause of finding 1.

---

## 3. Documented vs measured

| Claim | Where | Measured |
|---|---|---|
| Calibration table: AUC 0.7083, Brier 0.1737 | `README.md:379-381` | **0.7011 and 0.1754** (`calibration_results.json` and `doc.md` agree) |
| Tuned model AUC 0.708, PR-AUC 0.444, Brier "5.9%" better | `doc.md` section 18, interview notes | **0.701, 0.435, 3.9%** |
| Headline metrics 0.7105 / 0.4483 / F1 0.4962 | README, dashboard sidebar, `/model-info` | Correct, but for the `train.py` model, **not the one served** |
| 210 passing | README | True locally; fails on a clean checkout |
| 203 passing | `doc.md`, several places | Out of date (210) |
| MLflow 2.17 | `doc.md:26` | 3.11.1 installed |
| Python 3.14 | README | CI uses 3.12 |
| Split 70/10/20 | `notebook/02`, section 3 text | Time-based, about 61/22/18 |

### Model performance on the 2017+ test set (recomputed)

| Model | AUC | PR-AUC | Brier | Log loss | Mean PD (actual 26.3%) |
|---|---:|---:|---:|---:|---:|
| **Served**: tuned + sigmoid | 0.7011 | 0.4350 | **0.1754** | **0.5269** | 24.7% |
| Tuned, raw | 0.7011 | 0.4350 | 0.1826 | 0.5480 | 29.4% |
| `train.py` LightGBM, raw | **0.7105** | **0.4483** | 0.2112 | 0.6080 | 44.6% |

Calibration does its job: average PD is close to the real rate. The weakness is ranking, which calibration cannot fix.

---

## 4. What is already good

- **Time-based split** in one place (`src/splits.py`), used by every script.
- **Leakage list** in one place, enforced by code and tests.
- **Target encodings fit on training rows only.**
- **Online and offline features match.** For 2,000 test loans, 97 of 98 features were identical. The exception is in 5.8.
- **Risk bands order correctly:**

| Band | Loans | Mean PD | Actual default rate |
|---|---:|---:|---:|
| Low | 44,784 | 6.5% | 8.2% |
| Medium | 58,685 | 14.8% | 17.7% |
| High | 75,937 | 27.3% | 28.5% |
| Very High | 61,458 | 44.3% | 44.8% |

- **The dashboard loads and predicts without exceptions** in a headless run.
- A pattern search of the tracked files (notebooks excluded) found no committed credentials.

---

## 5. Findings

Size: S = one or two files, M = several files or a pipeline re-run, L = changes the method.

### Critical

#### 5.1 Wrong threshold for the served model (size S, Measured)

`api/main.py` and `app/main.py` take the PD from the calibrated model but the threshold, 0.4877, from `lightgbm_metadata.json`. That threshold was tuned on the other model's uncalibrated scores, which average 45%.

| Setup on the test set | Flagged | Recall | Precision | F1 |
|---|---:|---:|---:|---:|
| **Served today**: calibrated PD, 0.4877 | 6.9% | **14.0%** | 53.1% | 0.222 |
| Calibrated PD, threshold tuned on validation (0.2415) | 47.8% | **69.3%** | 38.0% | 0.491 |

Effects:

- 18.6% of test loans are labelled "Very High" risk **and** predicted "Fully Paid".
- The dashboard's default form shows a "High" risk tier next to a green "**LOW RISK**" message, at 22.1% PD.
- `/model-info` and `/predict` return the other model's metrics and run ID.

**Fix:** save one bundle per served model containing model, features, threshold, metrics and run ID, and load only that. Add a test that the threshold belongs to the served model. Choose the threshold from business costs; maximum F1 would reject almost half of applicants.

#### 5.2 The tuned model is undertrained (size M, Measured)

- It has 26 trees at a learning rate of 0.0146.
- The final fit in `src/tune_lightgbm.py` watches AUC, log loss and average precision together, and stops when any one of them stalls. `scale_pos_weight` of 3.8 inflates probabilities, so log loss worsens early even while ranking improves.
- I reproduced this in a throwaway run on a 200,000-row sample with the same parameters. Log loss was best at tree 27, while AUC was still rising at tree 400:

| Trees | 26 | 100 | 200 | 400 |
|---|---:|---:|---:|---:|
| Test AUC (60,000-row sample) | 0.697 | 0.703 | 0.708 | 0.714 |

This experiment shows the cause; it is not a final model estimate. The best Optuna trial also reached validation AUC 0.726, against 0.720 for the final model, even though the final model had trained on that validation data.

**Fix:** stop on AUC only (`first_metric_only=True`, AUC first), or train for a fixed number of trees. Consider dropping `scale_pos_weight`, since calibration follows.

#### 5.3 CI is broken, twice (size S, Measured)

1. **Install failed.** The only CI run, on 2026-06-13, stopped at *Install dependencies*, so no test ran. Resolving `requirements.txt` as of that date reproduces a failure: it asked for `pandas>=3.0.1`, but every usable MLflow release then required `pandas<3`. **It does resolve today**, to pandas 3.1.2 and MLflow 3.19.0. Those are not the versions you developed on (pandas 2.3.3, MLflow 3.11.1), and the code is untested with pandas 3.
2. **Tests would fail next.** On a clean export of `HEAD`: **16 failed, 8 errors, 180 passed, 6 skipped**. The tests check for `models/` (committed) but also need files in `mlruns/` (git-ignored).

The same gap means **anyone who clones the repo gets a 503 from the API**.

**Fix:** pin the versions you actually tested (`pandas>=2.2,<3` for now) in a lockfile, and commit the small serving bundle from 5.1. Move to pandas 3 later as its own change.

### High

#### 5.4 The test set is skewed by unfinished loans (size L, Measured)

Loans still being repaid are dropped, and the share grows quickly:

| Issue year | 2014 | 2015 | 2016 | 2017 | 2018 |
|---|---:|---:|---:|---:|---:|
| Dropped as unresolved | 5.2% | 10.5% | 31.5% | 60.0% | 87.2% |

A recent loan is only kept if it defaulted or was repaid early. Default rates and metrics for 2016 onward therefore describe an unusual subset, not a normal portfolio. Calibration is fitted on 2016, so it inherits the skew. 60-month loans are affected from 2014.

**Fix (choose one):**

- **Simplest:** use only loans old enough to have finished, such as 36-month loans issued to the end of 2015, and move the split earlier.
- **Better:** predict default within a fixed window (12 or 24 months) for every loan. The raw file has only a last payment date, so default timing would be approximate.
- **Advanced:** survival analysis.

#### 5.5 Expected loss is understated (size S, Measured)

`src/business_risk.py` uses a 45% loss rate on the full loan amount. For charged-off loans in your raw data, principal lost after recoveries is **65.3% of the funded amount**. On that basis, expected loss is understated by roughly 31%. Using training-period loans only, the better basis for the fix, the figure is **59.8%** (understated by about 25%).

**Fix:** estimate the loss rate from training-period loans, ideally by term and grade. Add interest income so thresholds can be judged by profit.

#### 5.6 SHAP explains a different model (size S, Code-read)

- `app/main.py` and `src/explain_shap.py` explain the `train.py` model, not the served one. A user sees a probability from one model and reasons from another.
- `explain_shap.py` looks for a `calibrator.pkl` that does not exist, so `shap_local_example.json` reports an uncalibrated PD of 0.945. The highest served PD on the whole test set is 0.617.

**Fix:** explain the booster inside the served model. Sigmoid calibration preserves order, so the direction of each factor still holds.

#### 5.7 Validation data is reused (size M, Code-read)

The 2016 data is used to tune, then to train the final model, then for early stopping, the threshold and calibration. The calibration method is then picked using **test** results (`src/calibrate.py:350`). The reported scores are therefore somewhat optimistic; I did not measure by how much.

**Fix:** keep separate periods for tuning and calibration, and touch the test set once.

#### 5.8 Missing inputs become zero (size M, Measured)

Training fills missing values with medians. Serving fills them with 0.

| Input supplied | Mean PD change | Loans that change risk band |
|---|---:|---:|
| Dashboard form fields only | 2.2 points | 14.5% |
| API required fields only | 3.6 points | 23.6% |

`emp_title_log_freq` is also always 0 when served, because its map is never saved. The comments in `feature_engineering.py` say the feature is dropped, but it is one of the 98. Its effect is small (0.13 points on average, 4.3 at most).

**Fix:** save training medians in the bundle and use them, or let LightGBM handle missing values natively in both places.

#### 5.9 Fourteen features were almost empty in training (size M, Measured)

Fields such as `open_rv_24m`, `il_util` and `inq_last_12m` were not collected before late 2015. About **98% of training rows hold one filled-in value**, but real values appear from 2016. They carry only 4.5% of the served model's gain, so impact is limited today, but it would grow in a stronger model.

**Fix:** drop them, or keep them as missing and compare.

### Medium

| # | Finding | Evidence | Fix | Size |
|---|---|---|---|---|
| 5.10 | `cr_history_months` counts to 2019-01-01, not the issue date (`data_cleaning.py:141`). It therefore contains loan age, the same leak you removed as `loan_age_months`. **Current effect is tiny**: correcting it changes AUC by about 0.0001. | Measured | Subtract from `issue_d` | S |
| 5.11 | The API accepts nonsense: `home_ownership="banana"`, state `"ZZ"`, FICO `-5`, and grade F with sub-grade A1 all return 200. | Measured | Enums, ranges, grade check | S |
| 5.12 | Medians and 99th-percentile caps are computed on all years, including test. | Code-read | Fit on training rows | S |
| 5.13 | Income is capped at $252,000 in training but not when serving. | Measured cap | Save and apply caps | S |
| 5.14 | Dashboard is slow: about 28s to load and 15s per prediction, because all tabs rerun and the 500-point threshold sweep is rebuilt every time. | Measured | Cache it; reuse the cached sweep | S |
| 5.15 | Batch upload silently scores blank values and crashes on raw LendingClub text such as `" 36 months"`. It has no schema check. | Measured | Reuse the API schema per row | M |
| 5.16 | Model comparison is uneven: rivals train on 200,000 rows, the served model on all of them, and "production recommendation" is hardcoded. | Code-read | Same data; choose by rule | M |
| 5.17 | Grade and interest rate carry 77% of the served model's gain. The model largely repeats LendingClub's own pricing. | Measured | Report a version without them | M |
| 5.18 | Only approved loans are modelled. Results may not hold for all applicants. | Code-read | Document; study the rejected file | L |
| 5.19 | No fairness check. State is used as a feature and can stand in for protected groups. | Code-read | Compare outcomes by group; review state | M |
| 5.20 | The API has no authentication, logging or drift monitoring. | Code-read | Add before any real deployment | M |

### Low

- **`README.md:49-67` contains committed merge-conflict markers**, visible on GitHub. Quick to fix, and the first thing a visitor sees.
- `src/baseline.py:163` looks for the wrong key, so the PR-AUC uplift is never reported.
- `subsample` in `configs/model.yaml` does nothing for LightGBM without `subsample_freq`. The feature lists and split dates in that file are also unused.
- `.env.example` lists settings the code never reads. `imbalanced-learn` and `python-dotenv` are never imported.
- The scripts fall back to the cleaned file if features are missing, which would train a different model without failing.
- `use_container_width` is deprecated in Streamlit.
- `Interview_QA_Credit_Risk.pdf` was deleted but is still in the git history.
- `doc.md` is 1,477 lines and repeats metrics in many places, which is why the numbers drifted.

---

## 6. Improvement roadmap

### Phase 1: make it correct (no retraining) - done

| Result on the 2017+ test set | Before | After |
|---|---:|---:|
| Defaults caught (recall) | 14.0% | 69.4% |
| Loans flagged | 6.9% | 48.0% |
| Default rate among approved loans | 24.3% | 15.5% |
| Clean checkout | 16 failed, 8 errors | 227 passed, 3 skipped |

The "After" column used one max-F1 threshold, since replaced by profit-based cutoffs (Phase 3). The 60% loss rate comes from charged-off loans, while the target also counts late loans, some of which may recover, so expected loss may now be somewhat high.

- [x] Remove the README conflict markers
- [x] Create one serving bundle; load threshold, metrics and run ID from it (5.1)
- [x] Explain the served model with SHAP (5.6)
- [x] Pin the tested pandas version, add a lockfile, make a clean clone pass; GitHub CI confirms on the next push (5.3)
- [x] Validate API inputs (5.11)
- [x] Use a measured loss rate (5.5)

**Done when:** a fresh clone passes CI, the API starts, and risk tier and decision never contradict each other. A "High" loan just under the cutoff now says so explicitly.

### Phase 2: make the results trustworthy (one retrain) - done, with one open point

Results and limits are in [RETRAIN.md](RETRAIN.md). Open point: the served model does not reach the unserved `train.py` model's AUC on the 2017+ loans (0.706 against 0.710). That test only holds loans that resolved early, so it does not settle which is better.

- [x] Decide how to handle unfinished loans (5.4): fit on finished loans of both terms
- [x] Keep training, calibration and test loans apart (5.7); the calibration loans still choose the tree count
- [x] Fix early stopping (5.2)
- [x] Fix credit history, medians, caps and the sparse features (5.8, 5.9, 5.10, 5.12, 5.13)
- [x] Rerun the model comparison fairly (5.16)

**Done when:** one command rebuilds everything, and the served model is at least as good as the `train.py` model on the same test data.

### Phase 3: make it useful to a lender

- [x] Choose the threshold by profit, including interest income: separate cutoffs for 36 and 60 months, see `PROFIT_CUTOFF.md`
- [ ] Report a model without grade and interest rate (5.17)
- [ ] Add fairness and stability checks (5.19)
- [ ] Return reasons for each decision from `/predict`

### Phase 4: make it deployable

- [ ] Docker image, logging, authentication, drift monitoring (5.20)
- [ ] Speed up the dashboard (5.14)
- [ ] Generate the metric tables in the docs from the artifacts, so they cannot drift

---

## 7. Decision needed before Phase 2 (settled)

The retrain uses finished loans of both terms. The original recommendation is kept below.

**How should unfinished loans be handled?** I recommend the simplest option: use only 36-month loans old enough to have finished. It is easy to explain and removes most of the bias. The cost is less data and no 60-month loans. Reported scores will change, and may go down, but they will mean something.

---

## 8. Limits of this review

- The original CI log has expired. The install failure was reproduced by resolving the requirements as of that date.
- The clean-checkout tests ran with this machine's packages, not CI's. Nothing was tested with pandas 3.
- The undertraining test used samples, so treat its AUC values as a direction, not a target.
- The effects of 5.7, 5.12 and 5.13 on model scores were not measured.
- The full pipeline was not rerun from raw data. The dashboard was tested headlessly, not checked visually.
- The notebooks were skimmed, not executed.
