"""Reproduce the review's referral and policy checks without replacing served files."""

import json

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score

from src.calibration_classes import LGBMBoosterWrapper, PreFitCalibratedClassifier
from src.data_cleaning import OUT
from src.business_risk import assign_risk_band
from src.inference_fe import apply_feature_engineering
from src.maturity import FINAL
from src.vintage_benchmark import FOLDS, split
from src.profit_cutoff import load_loans, loan_profit, rate_aware_rule
from src.serving import (
    FEATURES_PATH,
    PROJECT_ROOT,
    cutoff_for,
    load_bundle,
    load_served_model,
    served_booster,
)
from src.splits import finished_split_masks, recency_weights


def later(dates, terms):
    return (dates.dt.month >= 10) & (
        ((terms == 36) & (dates.dt.year == 2015))
        | ((terms == 60) & (dates.dt.year == 2013))
    )


def groups(frame, key):
    rows = []
    for group, part in frame.groupby(key, observed=True):
        paid = part[part.default == 0]
        rows.append(
            dict(
                group=str(group),
                loans=len(part),
                paid=len(paid),
                referral=float(part.refer.mean()),
                paid_referral=float(paid.refer.mean()) if len(paid) else None,
                predicted=float(part.score.mean()),
                observed=float(part.default.mean()),
            )
        )
    return rows


def referral_audit(bundle):
    cols = bundle["feature_columns"]
    features = pd.read_parquet(FEATURES_PATH, columns=cols + ["issue_d", "default"])
    terms = features.term_60.map({0: 36, 1: 60})
    tr, va, _ = finished_split_masks(features.issue_d, terms)
    te = later(features.issue_d, terms)
    if ((tr | va) & te).any():
        raise ValueError("Later loans overlap model development")
    raw = pd.read_parquet(
        OUT,
        columns=[
            "issue_d",
            "annual_inc",
            "addr_state",
            "default",
            "term",
            "loan_amnt",
            "int_rate",
        ],
    )
    for c in ["issue_d", "default", "loan_amnt", "int_rate"]:
        pd.testing.assert_series_equal(raw[c], features[c], check_dtype=False)
    if not raw.term.eq(terms).all():
        raise ValueError("Loan terms differ")
    sample = raw.loc[te].copy()
    sample["income_fifth"] = pd.qcut(sample.annual_inc, 5, labels=False) + 1
    cutoff = sample.term.map({t: cutoff_for(bundle, t) for t in (36, 60)})
    current = load_served_model()
    base = served_booster(current)
    reduced = [c for c in cols if c != "state_default_rate"]
    if len(reduced) != len(cols) - 1:
        raise ValueError("Expected one state input")
    fit = lgb.train(
        dict(base.params, num_iterations=base.current_iteration(), num_threads=4),
        lgb.Dataset(
            features.loc[tr, reduced],
            label=features.default[tr],
            weight=recency_weights(features.issue_d[tr], 12),
        ),
    )
    alternative = PreFitCalibratedClassifier(LGBMBoosterWrapper(fit), method="sigmoid")
    alternative.fit(
        features.loc[va, reduced],
        features.default[va],
        sample_weight=recency_weights(features.issue_d[va], 6),
    )
    # Compare the full record against exactly the required API inputs.
    from api.main import LoanApplication

    required = [k for k, v in LoanApplication.model_fields.items() if v.is_required()]
    minimal = pd.read_parquet(OUT, columns=required).loc[te]
    partial = pd.DataFrame.from_records(
        (
            apply_feature_engineering(row, bundle["encoding_maps"])
            for row in minimal.to_dict("records")
        ),
        columns=cols,
    ).astype("float32")
    result = {}
    for name, model, inputs in [
        ("served", current, cols),
        ("without_state", alternative, reduced),
    ]:
        score = model.predict_proba(features.loc[te, inputs])[:, 1]
        sample["score"] = score
        sample["refer"] = score >= cutoff
        result[name] = dict(
            partial_band_change=float(
                np.mean(
                    assign_risk_band(score)
                    != assign_risk_band(model.predict_proba(partial[inputs])[:, 1])
                )
            ),
            auc=roc_auc_score(sample.default, score),
            brier=brier_score_loss(sample.default, score),
            income=groups(sample, "income_fifth"),
            state=groups(sample, "addr_state"),
            term=groups(sample, "term"),
        )
    return result


def profit_audit(bundle):
    loans = load_loans()
    result = []
    for term, year in [(36, 2015), (60, 2013)]:
        part = loans[loans.term == term]
        prior = part[part.issue_d.dt.year == year - 1]
        test = part[later(part.issue_d, part.term)]
        rule = rate_aware_rule(prior, loan_profit(prior), test[["pd", "int_rate"]])
        fixed = test.pd < cutoff_for(bundle, term)
        price = test.int_rate.rank(method="first") <= fixed.sum()
        profit = loan_profit(test)
        for name, mask in [
            ("all", np.ones(len(test), bool)),
            ("lowest_rate", price),
            ("served", fixed),
            ("rate_aware", rule),
        ]:
            result.append(
                dict(
                    term=term,
                    policy=name,
                    n=len(test),
                    approved=int(mask.sum()),
                    lent=float(test.funded_amnt[mask].sum()),
                    profit=float(profit[mask].sum()),
                )
            )
    for year in (2013, 2014, 2015):
        part = loans[loans.issue_d.dt.year == year]
        cutoff = part.term.map({t: cutoff_for(bundle, t) for t in (36, 60)})
        profit = loan_profit(part)
        result.append(
            dict(
                year=year,
                all=float(profit.sum()),
                served=float(profit[part.pd < cutoff].sum()),
            )
        )
    return result


def price_baseline():
    loans = load_loans()
    rows = []
    for term, years in FOLDS.items():
        for year in years:
            _, _, test = split(loans, term, year)
            part = loans[test]
            rows.append(
                dict(
                    term=term,
                    year=year,
                    n=len(part),
                    auc=roc_auc_score(part.loan_status.map(FINAL), part.int_rate),
                )
            )
    return rows


def run():
    bundle = load_bundle()
    result = dict(
        model_sha256=bundle["model_sha256"],
        thresholds=bundle["thresholds"],
        referrals=referral_audit(bundle),
        policy=profit_audit(bundle),
        interest_only=price_baseline(),
    )
    path = PROJECT_ROOT / "artifacts/review_audit.json"
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    run()
