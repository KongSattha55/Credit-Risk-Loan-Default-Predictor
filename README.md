# Credit Risk / Loan Default Predictor

> **New here?** [PROJECT_GUIDE.md](PROJECT_GUIDE.md) explains each step and what you can learn from it. [HONEST_REVIEW.md](HONEST_REVIEW.md) says how good the project really is.

Binary classification project for predicting LendingClub loan default risk at origination time. The model uses borrower, credit, and loan application fields available when a loan is issued, then returns a probability of default and a risk label for review or downstream lending decisions.

## Current Status

| Area | Current implementation |
|---|---|
| Dataset | LendingClub accepted loans, 2007-2018 |
| Target | `default` where 1 = default / charged off / late 31-120 days, 0 = fully paid |
| Core model | LightGBM |
| Split strategy | Time-based, trained on finished loans only |
| Leakage prevention | Centralized in `src/leakage.py` |
| Explainability | Global and local SHAP artifacts plus dashboard explanations |
| Serving | FastAPI endpoint and Streamlit dashboard using calibrated sigmoid PDs |
| Business analytics | Expected loss, approval/rejection trade-offs, risk-band distribution |
| Model comparison | Six models trained and tested on the same loans |
| Tracking | MLflow local runs and artifacts |
| Tests | See the CI run for the current count; 3 are skipped without local data |

Served model (calibrated LightGBM), from `models/serving_bundle.json`:

| Metric | Calibration loans | Test (2017+) |
|---|---:|---:|
| ROC-AUC | 0.704442 | 0.706173 |
| Average precision / PR-AUC | 0.298246 | 0.441801 |
| Brier score | 0.124033 | 0.182807 |
| F1 at the cutoffs | 0.358839 | 0.438504 |
| Recall at the cutoffs | 0.500688 | 0.449832 |
| Share of loans flagged | 28.4% | 27.6% |

- Fairest estimate: AUC 0.659 and Brier 0.142, averaged over five groups of finished loans the recipe had not seen. See [RETRAIN.md](RETRAIN.md)
- Cutoffs: refer 36-month loans at PD >= 0.19 and 60-month loans at PD >= 0.33. Chosen for profit, assuming a 5% funding cost, not for F1 or recall. See [PROFIT_CUTOFF.md](PROFIT_CUTOFF.md)
- Model: `models/lightgbm_calibrated_sigmoid.pkl`
- Cutoffs, metrics, features and encoding maps: `models/serving_bundle.json`
- Features: 83 leakage-free model features
- Split strategy: `finished_loans_by_term`

The calibration loans also set the number of trees, so their figures are optimistic. The 2017+ loans are only those that defaulted or were repaid early, so their 26% default rate is far above a normal book.

## Problem Statement

Predict whether a loan will default using only information available at origination time. This is a binary classification problem designed for credit-risk review, underwriting support, portfolio monitoring, and interview-ready ML demonstration.

Why this matters:

- Random splits can overstate performance in credit data.
- Post-origination fields can leak the answer.
- Business users need probability estimates and understandable risk drivers, not only a model score.

## Dataset

Raw data should be placed in:

```text
data/raw/archive/
├── accepted_2007_to_2018Q4.csv.gz
└── rejected_2007_to_2018Q4.csv.gz
```

Current processed data:

| Dataset | Shape / detail |
|---|---|
| Raw accepted loans | 2,260,701 rows x 151 columns |
| Cleaned accepted loans | 1,369,566 rows x 85 columns |
| Feature-engineered data | 1,369,566 rows x 100 columns |
| Final model features | 83 features |

## Time-Based Split

The split logic is centralized in `src/splits.py` and uses `issue_d`.

| Split | Rule | Rows | Default rate |
|---|---|---:|---:|
| Train | Finished loans, except the newest 12 months of each term | 305,344 | 13.61% |
| Calibration | The newest 12 months of finished loans of each term | 270,412 | 15.86% |
| Test | `issue_d >= 2017-01-01` | 240,864 | 26.27% |

A loan counts as finished when its full term plus six months had passed by March 2019. Other research models in `src/train.py` and `src/baseline.py` still use the older split at 2016.

This better mimics deployment because the model is trained on older loans and evaluated on future loans.

## Data Leakage Policy

Models must only use origination-time features. Post-origination fields are excluded through `src/leakage.py`.

Examples of excluded leakage fields:

```text
loan_status, last_pymnt_d, last_pymnt_amnt, next_pymnt_d,
last_credit_pull_d, total_pymnt, total_pymnt_inv,
total_rec_prncp, total_rec_int, total_rec_late_fee,
recoveries, collection_recovery_fee, out_prncp, out_prncp_inv,
settlement_status, settlement_date, settlement_amount,
settlement_percentage, settlement_term, debt_settlement_flag,
hardship_flag, loan_age_months
```

`issue_d` is used for splitting only and is not included directly as a model feature.

## Project Structure

```text
├── api/                    FastAPI inference service
├── app/                    Streamlit dashboard
├── artifacts/              SHAP and calibration plots/results
├── configs/                Model and split configuration
├── data/                   Raw, processed, and interim data
├── mlruns/                 MLflow runs and model artifacts
├── models/                 Calibration model artifacts
├── notebook/               EDA and LightGBM modeling notebooks
├── src/                    Data, training, calibration, SHAP, split, leakage code
├── tests/                  Unit and integration tests
├── doc.md                  Full project documentation
└── README.md               Quick-start and project summary
```

Important source files:

| File | Purpose |
|---|---|
| `src/data_cleaning.py` | Raw accepted-loan data cleaning |
| `src/feature_engineering.py` | Feature engineering and train-only encodings |
| `src/leakage.py` | Central leakage exclusion list |
| `src/splits.py` | Time-based split logic |
| `src/train.py` | General model training |
| `src/tune_lightgbm.py` | Optuna LightGBM tuning |
| `src/calibrate.py` | Probability calibration workflow |
| `src/serving.py` | Builds and loads the serving bundle used by the API, dashboard and SHAP |
| `src/profit_cutoff.py` | Chooses the cutoff for each loan term by realised profit |
| `src/estimate_lgd.py` | Estimates loss given default from charged-off loans |
| `src/business_risk.py` | Expected loss, risk bands, and threshold business analytics |
| `src/model_comparison.py` | Six-model comparison workflow and summary artifacts |
| `src/explain_shap.py` | SHAP artifact generation |
| `src/explain_utils.py` | Business-friendly explanation helpers |
| `api/main.py` | FastAPI prediction API |
| `app/main.py` | Streamlit dashboard |

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.lock
```

`requirements.lock` holds the exact tested versions (Python 3.12, also used by CI). `requirements.txt` lists the direct dependencies. After changing it, regenerate the lockfile with `uv pip compile requirements.txt --python-version 3.12 --universal -o requirements.lock`.

The API runs from a fresh clone; the raw data is only needed for training and for the dashboard's portfolio tabs.

Optional environment setup:

```bash
cp .env.example .env
```

### 2. Clean and Feature-Engineer Data

```bash
python src/data_cleaning.py
python src/feature_engineering.py
```

Outputs:

```text
data/processed/loans_cleaned.parquet
data/interim/loans_features.parquet
mlruns/artifacts/encoding_maps.json
```

### 3. Train LightGBM

```bash
python src/train.py --model lightgbm
```

Other model options:

```bash
python src/train.py --model logistic_regression
python src/train.py --model random_forest
python src/train.py --model xgboost
```

Optional tuning:

```bash
python src/tune_lightgbm.py --n-trials 50
```

### 4. Generate SHAP Explanations

```bash
python src/explain_shap.py --sample 2000
```

Generated artifacts:

```text
artifacts/shap_summary_beeswarm.png
artifacts/shap_summary_bar.png
artifacts/shap_top_features.csv
artifacts/shap_local_example_waterfall.png
artifacts/shap_local_example.json
```

SHAP explains the booster inside the served model. Top global features in the latest run:

| Rank | Feature | Meaning |
|---:|---|---|
| 1 | `sub_grade_enc` | Weaker LendingClub sub-grades indicate higher risk |
| 2 | `acc_open_past_24mths` | Many recently opened accounts can raise risk |
| 3 | `int_rate_x_term` | High rate combined with longer term indicates repayment uncertainty |
| 4 | `fico_dti_score` | A stronger credit score relative to debt lowers risk |
| 5 | `grade_enc` | Weaker LendingClub grades indicate higher risk |

### 5. Run API

```bash
uvicorn api.main:app --reload
```

Open:

```text
http://localhost:8000/docs
```

The API currently loads:

- `models/lightgbm_calibrated_sigmoid.pkl` for calibrated default probabilities
- `models/serving_bundle.json` for that model's cutoffs, metrics, features and encoding maps

Both are committed. Loading fails if they do not belong together; `python src/serving.py` rebuilds the bundle. Unknown categories, impossible FICO scores and mismatched grade/sub-grade pairs return a 422. Optional fields that are left out are filled with training medians, so send as many as you can.

### 6. Run Dashboard

```bash
streamlit run app/main.py
```

The dashboard includes:

- single-loan prediction,
- predicted probability of default,
- risk label,
- factors increasing risk,
- factors reducing risk,
- local explanation bar chart,
- threshold analysis,
- business risk analytics,
- batch CSV scoring.

### 7. Run Tests

```bash
pytest tests/ -v
```

Latest local result:

```text
299 passed
```

GitHub Actions also runs the test suite on pushes and pull requests.

Targeted checks:

```bash
pytest tests/test_leakage.py -v
pytest tests/test_splits.py -v
pytest tests/test_explainability.py -v
pytest tests/test_api.py -v
pytest tests/test_calibration.py -v
pytest tests/test_business_risk.py -v
pytest tests/test_model_comparison.py -v
```

## Model Comparison

Phase 10 compares six models on the same `issue_d` time-based split with leakage-free features:

1. FICO/grade logistic baseline
2. Logistic Regression
3. Random Forest
4. XGBoost
5. LightGBM
6. Calibrated LightGBM sigmoid

Artifacts:

```text
artifacts/model_comparison.csv
artifacts/model_comparison.json
```

Every model trained on all 305,344 training loans and was tested on 2017+ loans.

| Model | ROC-AUC | PR-AUC | Brier | Log Loss | F1 |
|---|---:|---:|---:|---:|---:|
| Calibrated LightGBM sigmoid | 0.706173 | 0.441801 | 0.182807 | 0.550031 | 0.486576 |
| XGBoost | 0.700307 | 0.433512 | 0.188028 | 0.566015 | 0.485572 |
| LightGBM | 0.698988 | 0.431228 | 0.220387 | 0.627974 | 0.478823 |
| Random Forest | 0.694403 | 0.426804 | 0.218236 | 0.623329 | 0.480480 |
| Logistic Regression | 0.692794 | 0.414158 | 0.231312 | 0.667556 | 0.481536 |
| FICO/grade logistic baseline | 0.669305 | 0.392545 | 0.234783 | 0.662712 | 0.466506 |

Summary:

- Best ranking model: Calibrated LightGBM sigmoid.
- Best calibrated probability model: Calibrated LightGBM sigmoid.
- Most interpretable model: FICO/grade logistic baseline.
- Production recommendation: keep Calibrated LightGBM sigmoid as the production probability model.

## Business Risk Analytics

Business analytics use calibrated PD values from `models/lightgbm_calibrated_sigmoid.pkl`.

Core formulas and rules:

- Expected Loss = `PD x LGD x EAD`
- Default LGD = `0.60`, measured on loans charged off from the training period (`python src/estimate_lgd.py`)
- EAD defaults to `loan_amnt`
- Risk bands:
  - Low: PD < 0.10
  - Medium: 0.10 <= PD < 0.20
  - High: 0.20 <= PD < 0.35
  - Very High: PD >= 0.35

The Streamlit dashboard includes a **Business Risk Analytics** tab with approval rate, rejection rate, default rate among approved loans, defaults caught, expected loss, threshold table, and risk-band distribution.

## SHAP Explainability

The project supports both global and local explainability.

| Level | Output | Use |
|---|---|---|
| Global | `shap_summary_beeswarm.png`, `shap_summary_bar.png`, `shap_top_features.csv` | Identify portfolio-level model drivers |
| Local | `shap_local_example_waterfall.png`, `shap_local_example.json`, dashboard explanation panel | Explain one loan prediction |

Dashboard wording is business-friendly. It avoids technical SHAP language in the main prediction view and uses:

- Factors increasing risk
- Factors reducing risk
- Plain-English explanation

## Calibration

Calibration work is available in `src/calibrate.py`, with artifacts in:

```text
models/lightgbm_raw.pkl
models/lightgbm_calibrated_sigmoid.pkl
models/lightgbm_calibrated_isotonic.pkl
artifacts/calibration_curve.png
artifacts/calibration_results.json
```

Current calibration results file reports:

| Method | ROC-AUC | PR-AUC | Brier | Log loss |
|---|---:|---:|---:|---:|
| Raw | 0.706173 | 0.441801 | 0.187029 | 0.552331 |
| Sigmoid | 0.706173 | 0.441801 | 0.182807 | 0.550031 |
| Isotonic | 0.706054 | 0.437541 | 0.182905 | 0.549409 |

Production probability outputs now use `models/lightgbm_calibrated_sigmoid.pkl`. The API and dashboard import `src.calibration_classes` before unpickling, call `predict_proba(...)[..., 1]`, and use the booster inside that same model for SHAP explainability. `artifacts/calibration_results.json` reports `leakage_in_model: []`.

## MLflow

Start the local MLflow UI:

```bash
mlflow ui
```

Then open:

```text
http://localhost:5000
```

Tracked/logged items include:

- model parameters,
- split strategy,
- validation and test metrics,
- model artifacts,
- SHAP artifacts,
- calibration artifacts where applicable.

## Reproducible Workflow

Full current workflow:

```bash
pip install -r requirements.txt

python src/data_cleaning.py
python src/feature_engineering.py
python -m src.retrain_backtest             # scores the recipe on finished loans
python src/tune_lightgbm.py                # add --n-trials 50 to search with Optuna
python src/calibrate.py                    # also rebuilds models/serving_bundle.json
python -m src.profit_cutoff                # review PROPOSED for the new model, then run src/serving.py
python src/explain_shap.py --sample 2000

uvicorn api.main:app --reload
streamlit run app/main.py

pytest tests/ -v
```

## Tech Stack

- Python 3.12 (CI) and 3.14 (local)
- pandas, NumPy, pyarrow
- scikit-learn, LightGBM, XGBoost
- SHAP
- MLflow
- FastAPI, Uvicorn, Pydantic
- Streamlit, Plotly, Matplotlib, Seaborn
- Optuna
- pytest

## Documentation

[Project guide](PROJECT_GUIDE.md) explains each step of the project and what to learn from it.

[Retrain report](RETRAIN.md) covers the current served model.

[Experiment history and checkpoints](EXPERIMENTS.md) covers V1 through V11, including [adaptive calibration](CALIBRATION_V11.md), [validation and robustness](VALIDATION_V10.md), [macroeconomic stress testing](MACRO_V9.md), [portfolio risk optimization](PORTFOLIO_V8.md), [dynamic loss severity](LOSS_V7.md), [survival analysis](SURVIVAL_V6.md), [profit-based approval](PROFIT_V5.md) and [CatBoost and stacking](ENSEMBLE_V4.md).

[Phase 1 charge-off and maturity results](MATURITY_RESULTS.md) compares the original served model with mature-cohort LightGBM fits.

[Research review and proposed experiments](LITERATURE_REVIEW.md) covers loan outcome coverage, calibration, loss estimates and lending decisions.

For the full project write-up, see:

```text
doc.md
```

That document includes detailed notes for project review, interview preparation, future maintenance, SHAP explainability, calibration, API/dashboard behavior, tests, and recommended improvements.

## License

For educational and personal use only. LendingClub data is subject to its own terms of use.
