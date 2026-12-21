"""Expanding-window retrospective benchmark. Run python -m src.vintage_benchmark."""

import hashlib
import json
import pickle
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from src.maturity import CACHE, FINAL, mature, metrics, prepare, transform

ROOT = Path(__file__).resolve().parents[1]
V1 = ROOT / "checkpoints/v1"
FOLDS = {36: (2013, 2014, 2015), 60: (2012, 2013)}


def verify(path=V1):
    for line in (path / "SHA256SUMS").read_text().splitlines():
        expected, name = line.split("  ", 1)
        if hashlib.sha256((path / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Checkpoint changed: {name}")


def split(df, term, year):
    date = df.issue_d.dt
    eligible = mature(df) & df.loan_status.isin(FINAL)
    return (
        eligible & (date.year < year - 1),
        eligible & (date.year == year - 1),
        eligible & (date.year == year) & (date.month <= 9) & (df.term == term),
    )


def calibration_inputs(p, beta):
    p = np.clip(p, 1e-10, 1 - 1e-10)
    if beta:
        return np.column_stack([np.log(p), -np.log1p(-p)])
    return p.reshape(-1, 1)


def evaluate(data, term, year, params, cols, reference):
    train, cal, test = split(data, term, year)
    tr, va, te = [mask.index[mask] for mask in (train, cal, test)]
    rows = data[train | cal | test]
    y = rows.loan_status.map(FINAL)
    features, _ = transform(rows, train.loc[rows.index], y)
    x = features[cols]
    predictions = {}
    shallow = dict(
        num_iterations=240,
        learning_rate=0.035,
        num_leaves=15,
        max_depth=5,
        min_data_in_leaf=150,
    )
    for name, changes in [
        ("v1", {}),
        ("shallow", shallow),
        ("unweighted", dict(shallow, scale_pos_weight=1.0)),
    ]:
        model = lgb.train(params | changes, lgb.Dataset(x.loc[tr], label=y.loc[tr]))
        raw_cal, raw_test = [
            model.predict(x.loc[idx], num_threads=4) for idx in (va, te)
        ]
        for beta in [False, True] if name == "unweighted" else [False]:
            lr = LogisticRegression(random_state=42).fit(
                calibration_inputs(raw_cal, beta), y.loc[va]
            )
            predictions["beta" if beta else name] = lr.predict_proba(
                calibration_inputs(raw_test, beta)
            )[:, 1]
    predictions["blend"] = (predictions["v1"] + predictions["unweighted"]) / 2
    scores = {name: metrics(y.loc[te], p) for name, p in predictions.items()}
    if year == FOLDS[term][-1]:
        for key, value in scores["v1"].items():
            if not np.isclose(value, reference[key], atol=1e-7, rtol=0):
                raise ValueError(
                    f"Phase 1 mismatch: {term} {key} {value} vs {reference[key]}"
                )
    return dict(term=term, year=year, train=len(tr), calibration=len(va), scores=scores)


def run():
    verify()
    if not CACHE.exists():
        prepare()
    data = pd.read_parquet(
        CACHE, filters=[("issue_d", "<", pd.Timestamp("2016-01-01"))]
    )
    baseline = json.loads((V1 / "artifacts/maturity_comparison.json").read_text())
    cols = json.loads((V1 / "models/serving_bundle.json").read_text())[
        "feature_columns"
    ]
    with (V1 / "models/lightgbm_calibrated_sigmoid.pkl").open("rb") as f:
        params = pickle.load(f).estimator.booster_.params.copy()
    params.update(num_iterations=baseline["trees"], num_threads=4)
    results = []
    for term, years in FOLDS.items():
        for year in years:
            print(term, year, flush=True)
            results.append(
                evaluate(
                    data, term, year, params, cols, baseline[str(term)]["pooled_mature"]
                )
            )
    (ROOT / "artifacts/vintage_v2.json").write_text(
        json.dumps(results, indent=2) + "\n"
    )


if __name__ == "__main__":
    run()
