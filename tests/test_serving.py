"""The served probability, threshold and metrics must all describe one model."""

import json

import numpy as np
import pandas as pd
import pytest

from src import serving
from src.estimate_lgd import realised_lgd


def test_bundle_matches_served_model():
    bundle = serving.load_bundle()
    booster = serving.served_booster(serving.load_served_model())

    assert booster.feature_name() == bundle["feature_columns"]


def test_bundle_metrics_match_calibration_results():
    """calibrate.py scored this model independently; the numbers must agree."""
    bundle = serving.load_bundle()
    path = serving.PROJECT_ROOT / "artifacts" / "calibration_results.json"
    sigmoid = json.loads(path.read_text())["sigmoid"]

    assert bundle["test_roc_auc"] == pytest.approx(sigmoid["roc_auc"], abs=1e-5)
    assert bundle["test_brier"] == pytest.approx(sigmoid["brier"], abs=1e-5)


def test_served_cutoffs_were_chosen_for_this_model():
    """Regression: a cutoff from another model once flagged only 7% of loans."""
    bundle = serving.load_bundle()
    report = json.loads(serving.PROFIT_PATH.read_text())

    assert report["model_sha256"] == bundle["model_sha256"]
    assert bundle["thresholds"] == report["proposed_cutoffs"]
    assert set(bundle["thresholds"]) == {"36", "60"}
    assert "profit" in bundle["threshold_strategy"]


def test_cutoffs_of_another_model_are_not_reused(tmp_path):
    path = tmp_path / "profit.json"
    path.write_text(json.dumps({"model_sha256": "old", "proposed_cutoffs": {"36": 0.2, "60": 0.4},
                                "base_funding_cost": 0.05}))

    assert serving.choose_thresholds("new", 0.3, path)[0] == {"36": 0.3, "60": 0.3}
    assert serving.choose_thresholds("old", 0.3, path)[0] == {"36": 0.2, "60": 0.4}
    assert serving.choose_thresholds("old", 0.3, tmp_path / "none.json")[0] == {"36": 0.3, "60": 0.3}


def test_unknown_term_has_no_cutoff():
    with pytest.raises(KeyError):
        serving.cutoff_for(serving.load_bundle(), 48)


def test_api_serves_the_bundle_cutoffs_and_run_id():
    from api.main import load_metadata

    bundle = serving.load_bundle()
    assert load_metadata()["thresholds"] == bundle["thresholds"]
    assert load_metadata()["mlflow_run_id"] == bundle["mlflow_run_id"]


def test_replaced_model_is_rejected(tmp_path):
    other_model = tmp_path / "model.pkl"
    other_model.write_bytes(b"a different model")

    with pytest.raises(RuntimeError, match="does not match"):
        serving.load_bundle(model_path=other_model)


def test_missing_bundle_is_reported(tmp_path):
    with pytest.raises(RuntimeError, match="Serving bundle not found"):
        serving.load_bundle(bundle_path=tmp_path / "none.json")


def test_max_f1_threshold_picks_the_best_cutoff():
    y = np.array([0, 0, 1, 0, 1, 1])
    proba = np.array([0.1, 0.2, 0.3, 0.4, 0.6, 0.8])

    # At 0.3: 3 hits, 1 false alarm (F1 = 0.857), better than any other cutoff.
    assert serving.max_f1_threshold(y, proba) == pytest.approx(0.3)


def test_realised_lgd_nets_off_recoveries():
    loans = pd.DataFrame({
        "loan_amnt": [10_000.0], "funded_amnt": [10_000.0], "total_rec_prncp": [3_000.0],
        "recoveries": [1_200.0], "collection_recovery_fee": [200.0],
    })

    assert realised_lgd(loans) == pytest.approx(0.60)
