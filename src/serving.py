"""
Single source of truth for the served model.

`models/serving_bundle.json` holds everything that belongs to
`models/lightgbm_calibrated_sigmoid.pkl`: its features, decision threshold,
metrics, run ID and encoding maps. The API, the dashboard and the SHAP script
all load from here, so a threshold or metric from another model cannot be
combined with this model's probabilities.

Cutoffs depend on the loan term and come from the profit analysis
(src/profit_cutoff.py). They only apply to the model they were chosen for; after
a retrain, the max-F1 threshold is used for both terms until new ones are set.

The bundle records the SHA-256 of the model file. If the model is replaced
without rebuilding the bundle, loading fails instead of serving a mismatch.

Rebuild (also done automatically at the end of src/calibrate.py):
    python src/serving.py
"""

from __future__ import annotations

import hashlib
import json
import pickle
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.calibration_classes import LGBMBoosterWrapper, PreFitCalibratedClassifier  # noqa: E402,F401
from src.leakage import TARGET, leakage_columns_present  # noqa: E402

MODEL_PATH = PROJECT_ROOT / "models" / "lightgbm_calibrated_sigmoid.pkl"
BUNDLE_PATH = PROJECT_ROOT / "models" / "serving_bundle.json"
PROFIT_PATH = PROJECT_ROOT / "artifacts" / "profit_cutoff.json"
TERMS = (36, 60)

# Inputs used only when building the bundle.
TUNING_META_PATH = PROJECT_ROOT / "mlruns" / "artifacts" / "tuning_metadata.json"
MAPS_PATH = PROJECT_ROOT / "mlruns" / "artifacts" / "encoding_maps.json"
FEATURES_PATH = PROJECT_ROOT / "data" / "interim" / "loans_features.parquet"
BACKTEST_PATH = PROJECT_ROOT / "artifacts" / "retrain_backtest.json"
BACKTEST_RECIPE = "shallow, AUC stop"

REBUILD_HINT = "Run `python src/serving.py` to rebuild it."


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_bundle(bundle_path: Path | None = None, model_path: Path | None = None) -> dict:
    """Load the bundle, checking that it describes the model file on disk."""
    bundle_path = bundle_path or BUNDLE_PATH
    model_path = model_path or MODEL_PATH
    if not bundle_path.exists():
        raise RuntimeError(f"Serving bundle not found at {bundle_path}. {REBUILD_HINT}")
    if not model_path.exists():
        raise RuntimeError(f"Calibrated model not found at {model_path}. Run `python src/calibrate.py` first.")

    bundle = json.loads(bundle_path.read_text())
    if bundle["model_sha256"] != file_sha256(model_path):
        raise RuntimeError(f"Serving bundle does not match {model_path.name}. {REBUILD_HINT}")
    leaks = leakage_columns_present(bundle["feature_columns"])
    if leaks:
        raise RuntimeError(f"Bundle contains leakage features and cannot be served: {leaks}")
    return bundle


def load_served_model(model_path: Path | None = None):
    model_path = model_path or MODEL_PATH
    if not model_path.exists():
        raise RuntimeError(f"Calibrated model not found at {model_path}. Run `python src/calibrate.py` first.")
    with open(model_path, "rb") as f:
        return pickle.load(f)


def served_booster(model):
    """The LightGBM booster inside the calibrated model, for SHAP."""
    return model.estimator.booster_


def cutoff_for(bundle: dict, term: int) -> float:
    """Cutoff for a loan term. A loan is referred when its PD is at or above it."""
    return bundle["thresholds"][str(int(term))]


def choose_thresholds(model_sha256: str, f1_threshold: float, profit_path: Path | None = None) -> tuple[dict, str]:
    """Profit cutoffs if they were chosen for this model, otherwise max F1."""
    profit_path = profit_path or PROFIT_PATH
    if profit_path.exists():
        report = json.loads(profit_path.read_text())
        proposed = report.get("proposed_cutoffs")
        if proposed and report["model_sha256"] == model_sha256:
            cost = report["base_funding_cost"]
            return {str(t): proposed[str(t)] for t in TERMS}, f"profit by loan term at {cost:.0%} funding cost"
    print("No profit cutoffs for this model: using max F1 for both terms. See src/profit_cutoff.py.")
    return {str(t): f1_threshold for t in TERMS}, "max F1 on calibrated validation probabilities"


def max_f1_threshold(y_true, y_proba) -> float:
    """Threshold with the highest F1, for the rule `proba >= threshold`."""
    from sklearn.metrics import precision_recall_curve

    precision, recall, thresholds = precision_recall_curve(y_true, y_proba)
    precision, recall = precision[:-1], recall[:-1]
    total = precision + recall
    f1 = np.divide(2 * precision * recall, total, out=np.zeros_like(total), where=total > 0)
    return float(thresholds[int(np.argmax(f1))])


def backtest_scores(path: Path | None = None) -> list[dict]:
    """The served recipe refitted on earlier loans and tested on finished ones."""
    folds = json.loads((path or BACKTEST_PATH).read_text())
    keys = ("n", "observed", "predicted", "auc", "ap", "brier")
    return [{"term": f["term"], "year": f["year"],
             **{k: round(f["scores"][BACKTEST_RECIPE][k], 6) for k in keys}} for f in folds]


def build_bundle() -> dict:
    """Describe the served model.

    `val_*` covers the calibration loans, which also set the tree count, so it is
    optimistic. `test_*` covers 2017+ loans that had already resolved, a group with
    far more defaults than a normal book. `backtest` is the fairest estimate.
    """
    import pandas as pd
    from sklearn.metrics import (
        average_precision_score,
        brier_score_loss,
        f1_score,
        log_loss,
        precision_score,
        recall_score,
        roc_auc_score,
    )

    from src.splits import FINISHED_SPLIT, finished_split_masks

    tuning = json.loads(TUNING_META_PATH.read_text())
    features = tuning["feature_columns"]
    model = load_served_model()
    if served_booster(model).feature_name() != features:
        raise ValueError("tuning_metadata.json does not match the served model's features.")

    df = pd.read_parquet(FEATURES_PATH, columns=[*features, TARGET, "issue_d"])
    _, val_mask, test_mask = finished_split_masks(df["issue_d"], df["term_60"].map({0: 36, 1: 60}))
    scored = {
        name: (df.loc[mask, TARGET].to_numpy(), model.predict_proba(df.loc[mask, features])[:, 1],
               np.where(df.loc[mask, "term_60"] == 1, 60, 36))
        for name, mask in (("val", val_mask), ("test", test_mask))
    }

    # Chosen on this model's own calibrated probabilities, never on test data.
    f1_threshold = round(max_f1_threshold(*scored["val"][:2]), 4)
    model_sha256 = file_sha256(MODEL_PATH)
    thresholds, strategy = choose_thresholds(model_sha256, f1_threshold)

    metrics = {}
    for name, (y, proba, term) in scored.items():
        flagged = proba >= np.where(term == 60, thresholds["60"], thresholds["36"])
        metrics.update({
            f"{name}_roc_auc": roc_auc_score(y, proba),
            f"{name}_avg_precision": average_precision_score(y, proba),
            f"{name}_brier": brier_score_loss(y, proba),
            f"{name}_log_loss": log_loss(y, proba),
            f"{name}_f1": f1_score(y, flagged),
            f"{name}_precision": precision_score(y, flagged),
            f"{name}_recall": recall_score(y, flagged),
            f"{name}_flagged_rate": flagged.mean(),
        })

    return {
        "model_file": MODEL_PATH.name,
        "model_sha256": model_sha256,
        "model_type": tuning["model_type"],
        "probability_model": "calibrated_sigmoid",
        "mlflow_run_id": tuning["mlflow_run_id"],
        "split_strategy": FINISHED_SPLIT,
        "data_source": tuning.get("data_source"),
        "thresholds": thresholds,
        "threshold_strategy": strategy,
        "f1_threshold": f1_threshold,
        **{key: round(float(value), 6) for key, value in metrics.items()},
        "backtest": backtest_scores(),
        "feature_columns": features,
        "encoding_maps": json.loads(MAPS_PATH.read_text()),
    }


def main() -> None:
    bundle = build_bundle()
    BUNDLE_PATH.write_text(json.dumps(bundle, indent=2) + "\n")
    shown = {k: v for k, v in bundle.items() if k not in ("feature_columns", "encoding_maps")}
    print(json.dumps(shown, indent=2))
    print(f"Serving bundle → {BUNDLE_PATH.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
