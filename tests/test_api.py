"""
Integration tests for api/main.py using FastAPI TestClient.
Uses the committed model and models/serving_bundle.json.

Run: pytest tests/test_api.py -v
"""

import pytest
import json
import pickle

import numpy as np
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CALIBRATED_MODEL_PATH = PROJECT_ROOT / "models" / "lightgbm_calibrated_sigmoid.pkl"
# No skip: the model and its bundle are committed, so a missing one is a failure.

@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient
    from api.main import app
    return TestClient(app)


VALID_PAYLOAD = {
    "loan_amnt": 10000.0,
    "term": 36,
    "int_rate": 12.5,
    "installment": 334.87,
    "grade": "B",
    "sub_grade": "B3",
    "emp_length": 5.0,
    "home_ownership": "RENT",
    "annual_inc": 60000.0,
    "verification_status": "Verified",
    "purpose": "debt_consolidation",
    "addr_state": "CA",
    "dti": 15.0,
    "delinq_2yrs": 0.0,
    "fico_range_low": 700.0,
    "inq_last_6mths": 1.0,
    "open_acc": 8.0,
    "pub_rec": 0.0,
    "revol_bal": 5000.0,
    "revol_util": 30.0,
    "total_acc": 20.0,
    "initial_list_status": "w",
    "application_type": "Individual",
    "disbursement_method": "Cash",
    "cr_history_months": 120.0,
}


class TestHealth:
    def test_health_returns_200(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200

    def test_health_status_ok(self, client):
        data = client.get("/health").json()
        assert data["status"] == "ok"

    def test_health_has_roc_auc(self, client):
        data = client.get("/health").json()
        assert "test_roc_auc" in data
        assert isinstance(data["test_roc_auc"], float)

    def test_health_returns_503_when_model_is_unavailable(self, client, monkeypatch):
        from api import main

        def unavailable_model():
            raise RuntimeError("missing model")

        monkeypatch.setattr(main, "load_model", unavailable_model)
        resp = client.get("/health")

        assert resp.status_code == 503
        assert resp.json()["detail"] == "missing model"


class TestModelInfo:
    def test_model_info_returns_200(self, client):
        resp = client.get("/model-info")
        assert resp.status_code == 200

    def test_model_info_has_metrics(self, client):
        data = client.get("/model-info").json()
        assert "metrics" in data
        assert "test_roc_auc" in data["metrics"]

    def test_model_info_has_n_features(self, client):
        data = client.get("/model-info").json()
        assert data["n_features"] > 0
        assert set(data["thresholds"]) == {"36", "60"}

    def test_model_info_reports_calibrated_sigmoid(self, client):
        data = client.get("/model-info").json()
        assert data["probability_model"] == "calibrated_sigmoid"
        assert data["model_path"] == "models/lightgbm_calibrated_sigmoid.pkl"


class TestProductionProbabilityPipeline:
    def test_calibrated_model_artifact_exists(self):
        assert CALIBRATED_MODEL_PATH.exists()

    def test_calibrated_model_can_be_unpickled(self):
        from src.calibration_classes import LGBMBoosterWrapper, PreFitCalibratedClassifier  # noqa: F401

        with open(CALIBRATED_MODEL_PATH, "rb") as f:
            model = pickle.load(f)

        assert hasattr(model, "predict_proba")
        assert getattr(model, "method", None) == "sigmoid"

    def test_api_loads_calibrated_sigmoid_model(self):
        from api.main import load_model

        load_model.cache_clear()
        model = load_model()

        assert hasattr(model, "predict_proba")
        assert getattr(model, "method", None) == "sigmoid"

    def test_no_leakage_columns_used_by_api_metadata(self):
        from api.main import load_metadata
        from src.leakage import leakage_columns_present

        meta = load_metadata()
        assert leakage_columns_present(meta["feature_columns"]) == []


class TestPredict:
    def test_predict_returns_200(self, client):
        resp = client.post("/predict", json=VALID_PAYLOAD)
        assert resp.status_code == 200

    def test_predict_response_fields(self, client):
        data = client.post("/predict", json=VALID_PAYLOAD).json()
        assert "default_probability" in data
        assert "prediction" in data
        assert "threshold" in data
        assert "risk_label" in data
        assert "model_version" in data

    def test_predict_probability_in_range(self, client):
        data = client.post("/predict", json=VALID_PAYLOAD).json()
        prob = data["default_probability"]
        assert 0.0 <= prob <= 1.0

    def test_predict_binary_prediction(self, client):
        data = client.post("/predict", json=VALID_PAYLOAD).json()
        assert data["prediction"] in (0, 1)

    def test_predict_prediction_consistent_with_threshold(self, client):
        data = client.post("/predict", json=VALID_PAYLOAD).json()
        prob   = data["default_probability"]
        thresh = data["threshold"]
        pred   = data["prediction"]
        expected_pred = 1 if prob >= thresh else 0
        assert pred == expected_pred

    @pytest.mark.parametrize(("pd_value", "term", "expected"), [
        (0.30, 36, 1), (0.30, 60, 0), (0.45, 60, 1), (0.10, 36, 0),
    ])
    def test_cutoff_depends_on_the_loan_term(self, client, monkeypatch, pd_value, term, expected):
        import api.main as api_main

        monkeypatch.setattr(api_main.load_model(), "predict_proba",
                            lambda X: np.array([[1 - pd_value, pd_value]]))
        data = client.post("/predict", json={**VALID_PAYLOAD, "term": term}).json()
        assert data["threshold"] == api_main.load_metadata()["thresholds"][str(term)]
        assert data["prediction"] == expected

    def test_predict_risk_label_valid(self, client):
        data = client.post("/predict", json=VALID_PAYLOAD).json()
        assert data["risk_label"] in ("Low", "Medium", "High", "Very High")

    def test_predict_missing_required_field_returns_422(self, client):
        bad_payload = {k: v for k, v in VALID_PAYLOAD.items() if k != "loan_amnt"}
        resp = client.post("/predict", json=bad_payload)
        assert resp.status_code == 422

    @pytest.mark.parametrize(
        ("field", "value"),
        [
            ("term", 48),
            ("grade", "Z"),
            ("sub_grade", "B9"),
            ("sub_grade", "A1"),  # valid sub-grade, but not for grade B
            ("home_ownership", "banana"),
            ("verification_status", "maybe"),
            ("purpose", "xyz"),
            ("addr_state", "ZZ"),
            ("fico_range_low", -5),
            ("fico_range_low", 900),
            ("application_type", "Group"),
            ("initial_list_status", "x"),
        ],
    )
    def test_predict_rejects_invalid_credit_categories(self, client, field, value):
        resp = client.post("/predict", json={**VALID_PAYLOAD, field: value})
        assert resp.status_code == 422

    def test_predict_high_risk_loan(self, client):
        """A loan with high int_rate, high DTI, low FICO should have higher default prob."""
        high_risk = {**VALID_PAYLOAD, "int_rate": 29.99, "dti": 40.0, "fico_range_low": 580.0}
        low_risk  = {**VALID_PAYLOAD, "int_rate": 6.0,   "dti": 5.0,  "fico_range_low": 780.0}

        prob_high = client.post("/predict", json=high_risk).json()["default_probability"]
        prob_low  = client.post("/predict", json=low_risk).json()["default_probability"]

        assert prob_high > prob_low, (
            f"Expected high-risk ({prob_high:.3f}) > low-risk ({prob_low:.3f})"
        )


    def test_every_accepted_category_has_a_trained_encoding(self):
        """The API must not accept a category the encoding maps do not know."""
        from typing import get_args

        from api import main

        maps = main.load_encoding_maps()
        assert set(get_args(main.HomeOwnership)) == set(maps["home_ownership"])
        assert set(get_args(main.VerificationStatus)) == set(maps["verification_status"])
        assert set(get_args(main.Purpose)) == set(maps["purpose_rate_enc"])
        assert set(get_args(main.State)) == set(maps["state_default_rate"])

    def test_predict_rejects_nan(self, client):
        body = json.dumps({**VALID_PAYLOAD, "dti": float("nan")})
        resp = client.post("/predict", content=body, headers={"Content-Type": "application/json"})
        assert resp.status_code == 422


def test_prediction_explains_actual_model_and_flags_imputation(client):
    from api import main
    from src.inference_fe import feature_inputs
    from src.serving import served_booster

    payload = {**VALID_PAYLOAD, "revol_bal": None}
    result = client.post("/predict", json=payload).json()
    assert "revol_bal" in result["imputed_fields"]
    assert "annual_inc" not in result["imputed_fields"]
    assert "median" in result["warning"]
    cols = main.load_metadata()["feature_columns"]
    frame = main._build_model_input(main.LoanApplication(**payload), cols)
    booster = served_booster(main.load_model())
    values = booster.predict(frame, pred_contrib=True)[0]
    assert values.sum() == pytest.approx(booster.predict(frame, raw_score=True)[0])
    reasons = result["reasons"]
    assert len(reasons) == 3
    assert result["prediction"] == 0  # both directions are shown within the cutoff
    supplied = [i for i in np.argsort(-np.abs(values[:-1]))
                if not set(feature_inputs(cols[i])) & set(result["imputed_fields"])]
    for reason, i in zip(reasons, supplied[:3]):
        assert reason["feature"] == cols[i]
        assert reason["contribution"] == pytest.approx(values[i])
        assert reason["direction"] == ("higher" if values[i] > 0 else "lower")


def test_prediction_complete_input_has_no_imputation_warning(client):
    from api import main

    fields = main.LoanApplication.model_fields
    medians = main.load_encoding_maps()["medians"]
    payload = {**{k: v for k, v in medians.items() if k in fields}, **VALID_PAYLOAD}
    result = client.post("/predict", json=payload).json()
    assert result["imputed_fields"] == []
    assert result["warning"] is None


def test_reasons_never_cite_missing_inputs_and_referrals_only_raise_risk(client):
    from api import main
    from src.inference_fe import feature_inputs

    required = {k: VALID_PAYLOAD[k] for k, f in main.LoanApplication.model_fields.items() if f.is_required()}
    seen = set()
    for change in ({}, {"term": 60}, {"int_rate": 29.99, "dti": 40.0, "grade": "F", "sub_grade": "F5"}):
        result = client.post("/predict", json={**required, **change}).json()
        seen.add(result["prediction"])
        assert result["reasons"]
        for reason in result["reasons"]:
            assert not set(feature_inputs(reason["feature"])) & set(result["imputed_fields"])
            if result["prediction"]:
                assert reason["direction"] == "higher"
    assert seen == {0, 1}


def test_default_categories_are_listed_only_when_left_out(client):
    names = {"initial_list_status", "application_type", "disbursement_method"}
    given = client.post("/predict", json=VALID_PAYLOAD).json()
    left_out = client.post("/predict", json={k: v for k, v in VALID_PAYLOAD.items() if k not in names}).json()
    assert not names & set(given["imputed_fields"])
    assert names <= set(left_out["imputed_fields"])
    assert left_out["default_probability"] == given["default_probability"]


def test_feature_inputs_match_the_feature_engineering():
    """Changing one raw input must change exactly the features mapped to it."""
    from api import main
    from src.inference_fe import apply_feature_engineering, feature_inputs

    maps, cols = main.load_encoding_maps(), main.load_metadata()["feature_columns"]
    raw = {**dict.fromkeys(maps["medians"], 1.0), **VALID_PAYLOAD,
           "total_bc_limit": 9000.0, "bc_open_to_buy": 2000.0, "collections_12_mths_ex_med": 1.0}
    maps = {**maps, "caps": {}}
    other = {"term": 60, "grade": "E", "sub_grade": "E1", "home_ownership": "OWN",
             "verification_status": "Not Verified", "purpose": "small_business", "addr_state": "NV",
             "initial_list_status": "f", "application_type": "Joint App", "disbursement_method": "DirectPay"}
    base = apply_feature_engineering(raw, maps)
    for name in {n for col in cols for n in feature_inputs(col)}:
        changed = apply_feature_engineering({**raw, name: other[name] if name in other else raw[name] + 7}, maps)
        assert {c for c in cols if changed[c] != base[c]} == {c for c in cols if name in feature_inputs(c)}, name
