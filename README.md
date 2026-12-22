# LendingClub loan default predictor

How much does a calibrated LightGBM model add to LendingClub's interest rate? Across five mature loan cohorts, mean ROC-AUC rose from **0.6400 using rate alone to 0.6591 with the model** (+0.0191). The model uses LendingClub pricing and grade, so it assumes those are already available.

In a separate 2013–2015 simulation, the model's cutoffs added **$119.7M over funding every loan** at 5% funding cost. **$112.2M came from 2015**. The cutoffs lost ground in 2013. These estimates reuse development data and depend on assumptions about unfinished loans.

## What the evaluation found

- [Backtests and referral rates](RETRAIN.md) show why excluding unfinished loans can distort results. Among borrowers who repaid, 43.1% of the lowest income fifth were flagged versus 6.7% of the highest. Removing state left that gap largely unchanged, but narrowed the spread of referral rates across larger states at almost no accuracy cost.
- [Policy comparison](PROFIT_CUTOFF.md) shows how funding costs and lending volume affect the results. The rate-aware alternative remains experimental.
- [Experiment history](EXPERIMENTS.md) links to the archived reports and frozen checkpoints. Start with [loan maturity and target definition](docs/archive/MATURITY_RESULTS.md).

## Run locally

Use Python 3.12. The committed model and serving bundle support API scoring without the raw dataset.

```bash
python -m pip install -r requirements.lock
python -m pytest -q
uvicorn api.main:app --reload
```

Open [the interactive API](http://localhost:8000/docs) to try `POST /predict`. Run `streamlit run app/main.py` in another terminal for the dashboard. Portfolio views require local data.

The API estimates the probability of charge-off, default or 31–120 days late versus full repayment. It excludes unresolved statuses such as current loans from training. A score at or above **0.19 for 36 months** or **0.33 for 60 months** triggers a referral for review.

- `reasons` lists up to three of the strongest SHAP contributions to the raw model score. It leaves out features based on missing inputs, and referred loans show only what raised their risk. The signs show direction. They do not measure probability changes or establish causes.
- `imputed_fields` lists missing inputs filled with training medians or default categories. With required fields alone, **34.5%** of later loans changed risk band compared with full records. Check the warning before interpreting a score.

This educational project evaluates historically funded loans. It cannot establish outcomes for rejected applicants or certify fairness. The local API is unauthenticated.

## Reproduce the analysis

Place `accepted_2007_to_2018Q4.csv.gz` in `data/raw/archive/`. Follow [the retraining steps](RETRAIN.md) to rebuild the data and model. Retraining replaces local serving files. With matching features, loan data and serving bundle, run `python -m src.review_audit` to regenerate the [aggregate comparison](artifacts/review_audit.json) without changing the model.

## License

For educational and personal use only. LendingClub data is subject to its own terms of use.
