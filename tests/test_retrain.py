"""The retraining fixes: finished loans only, one preprocessing for training and serving."""

import json

import numpy as np
import pandas as pd
import pytest

from src import serving
from src.data_cleaning import apply_preprocessing, fit_preprocessing, months_since
from src.feature_engineering import engineer_features
from src.inference_fe import apply_feature_engineering, fill_and_cap
from src.splits import finished_split_masks, recency_weights


def test_only_finished_loans_are_used_for_fitting():
    issue = pd.Series(pd.to_datetime(["2014-09-01", "2014-10-01", "2015-09-01", "2015-10-01", "2017-01-01"]))
    train, cal, test = finished_split_masks(issue, pd.Series([36] * 5))

    assert train.tolist() == [True, False, False, False, False]
    assert cal.tolist() == [False, True, True, False, False]
    assert test.tolist() == [False, False, False, False, True]


def test_long_loans_need_two_more_years_to_finish():
    issue = pd.Series(pd.to_datetime(["2012-09-01", "2013-09-01", "2013-10-01"]))
    train, cal, _ = finished_split_masks(issue, pd.Series([60] * 3))

    assert train.tolist() == [True, False, False]
    assert cal.tolist() == [False, True, False]


def test_unknown_term_is_rejected():
    with pytest.raises(ValueError, match="term"):
        finished_split_masks(pd.Series([pd.Timestamp("2014-01-01")]), pd.Series([48]))


def test_recency_weights_halve_and_average_one():
    w = recency_weights(pd.Series(pd.to_datetime(["2014-01-01", "2015-01-01"])), 12)
    assert w[1] == pytest.approx(2 * w[0])
    assert w.mean() == pytest.approx(1)


def test_credit_history_is_measured_at_issue():
    months = months_since(pd.Series(["Jan-2005", "Jan-2005"]), pd.Series(pd.to_datetime(["2010-01-01", "2015-01-01"])))
    assert months.tolist() == [60, 120]


def test_caps_and_medians_ignore_later_loans():
    df = pd.DataFrame({"annual_inc": [10.0, 20.0, 30.0, 9e9], "revol_bal": [1.0, 2.0, np.nan, 9e9],
                       "dti": [5.0, 400.0, 7.0, 8.0], "revol_util": [1.0, 2.0, 3.0, 4.0], "default": [0, 1, 0, 1]})
    prep = fit_preprocessing(df, [True, True, True, False])

    assert prep["medians"]["annual_inc"] == 20.0
    assert prep["caps"]["revol_bal"] <= 2.0
    assert "default" not in prep["medians"]
    out = apply_preprocessing(df, prep)
    assert out["revol_bal"][2] == 1.5
    assert out["dti"][1] == 100.0
    assert out["annual_inc"][3] <= 30.0


def test_missing_inputs_become_medians_not_zero():
    maps = {"medians": {"open_acc": 11.0, "dti": 17.0, "bc_util": 60.0}, "caps": {"dti": 100.0}}
    filled = fill_and_cap({"open_acc": None, "dti": 250.0, "bc_util": float("nan")}, maps)
    assert filled == {"open_acc": 11.0, "dti": 100.0, "bc_util": 60.0}
    assert fill_and_cap({"open_acc": 0.0}, maps)["open_acc"] == 0.0


def test_serving_builds_every_model_feature_like_training():
    """One loan with gaps must get the same features from both code paths."""
    bundle = serving.load_bundle()
    maps = bundle["encoding_maps"]
    raw = {**maps["medians"], "loan_amnt": 12_000.0, "term": 36.0, "annual_inc": 900_000.0, "dti": 140.0,
           "open_acc": np.nan, "tot_hi_cred_lim": np.nan, "grade": "C", "sub_grade": "C2",
           "home_ownership": "RENT", "verification_status": "Verified", "purpose": "credit_card",
           "addr_state": "CA", "initial_list_status": "w", "application_type": "Individual",
           "disbursement_method": "Cash"}
    frame = apply_preprocessing(pd.DataFrame([raw]), maps).assign(default=0)
    trained, _ = engineer_features(frame, fit_mask=np.array([True]))
    served = apply_feature_engineering(raw, maps)

    fitted_on_data = {"purpose_rate_enc", "state_default_rate"}
    for col in set(bundle["feature_columns"]) - fitted_on_data:
        assert served[col] == pytest.approx(float(trained[col].iloc[0]), rel=1e-4), col
    assert served["purpose_rate_enc"] == maps["purpose_rate_enc"]["credit_card"]
    assert served["state_default_rate"] == maps["state_default_rate"]["CA"]


def test_served_model_stopped_on_ranking_not_after_a_few_trees():
    assert serving.served_booster(serving.load_served_model()).num_trees() > 100


def test_bundle_reports_the_backtest():
    bundle = serving.load_bundle()
    folds = json.loads(serving.BACKTEST_PATH.read_text())
    assert [(b["term"], b["year"]) for b in bundle["backtest"]] == [(f["term"], f["year"]) for f in folds]
    assert all(b["auc"] > 0.6 for b in bundle["backtest"])
