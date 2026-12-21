"""Retrospective temporal weighting benchmark. Run python -m src.temporal_v3."""

import json
import pickle

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from src.maturity import CACHE, FINAL, metrics, prepare, transform
from src.vintage_benchmark import ROOT, V1, calibration_inputs, split, verify

V2 = ROOT / "checkpoints/v2"
SHALLOW = dict(
    num_iterations=240,
    learning_rate=0.035,
    num_leaves=15,
    max_depth=5,
    min_data_in_leaf=150,
)


def decay(dates, half_life):
    """Unit-mean weights, anchored within the supplied historical partition."""
    if half_life <= 0 or dates.empty or dates.isna().any():
        raise ValueError("Require dated loans and positive half-life")
    month = dates.dt.to_period("M").astype(int).to_numpy()
    w = np.exp2((month - month.max()) / half_life)
    return w / w.mean()


def calibrate(raw, future, y, weights=None):
    lr = LogisticRegression(random_state=42).fit(
        calibration_inputs(raw, False), y, sample_weight=weights
    )
    return lr.predict_proba(calibration_inputs(future, False))[:, 1]


def evaluate(data, term, year, params, cols, reference=None):
    train, cal, test = split(data, term, year)
    tr, va, te = [m.index[m] for m in (train, cal, test)]
    rows = data[train | cal | test]
    y = rows.loan_status.map(FINAL)
    features, _ = transform(rows, train.loc[rows.index], y)
    x = features[cols]
    wt = decay(rows.issue_d.loc[tr], 12)
    wc = decay(rows.issue_d.loc[va], 6)
    pred = {}
    for name, changes, weights in [
        ("v1", {}, None),
        ("shallow", SHALLOW, None),
        ("unweighted", dict(SHALLOW, scale_pos_weight=1.0), None),
        ("decay", SHALLOW, wt),
    ]:
        model = lgb.train(
            params | changes, lgb.Dataset(x.loc[tr], label=y.loc[tr], weight=weights)
        )
        raw, future = [model.predict(x.loc[i], num_threads=4) for i in (va, te)]
        pred[name] = calibrate(raw, future, y.loc[va])
        if name in ("shallow", "decay"):
            key = "recalibrate" if name == "shallow" else "combined"
            pred[key] = calibrate(raw, future, y.loc[va], wc)
    pred["blend"] = (pred["v1"] + pred["unweighted"]) / 2
    scores = {k: metrics(y.loc[te], p) for k, p in pred.items()}
    if reference is not None:
        for k in ("v1", "shallow", "unweighted", "blend"):
            for metric, value in scores[k].items():
                if not np.isclose(value, reference[k][metric], atol=1e-7, rtol=0):
                    raise ValueError(f"Checkpoint mismatch {year} {term} {k} {metric}")
        scores["beta"] = reference["beta"]
    months = rows.issue_d.loc[te].dt.month.to_numpy()
    actual = y.loc[te].to_numpy()
    monthly = []
    for month in np.unique(months):
        ix = months == month
        monthly.append(
            dict(
                month=int(month),
                n=int(ix.sum()),
                observed=float(actual[ix].mean()),
                predicted={k: float(p[ix].mean()) for k, p in pred.items()},
                brier={
                    k: float(np.mean((p[ix] - actual[ix]) ** 2))
                    for k, p in pred.items()
                },
            )
        )
    return dict(
        term=term,
        year=year,
        train=len(tr),
        calibration=len(va),
        scores=scores,
        monthly=monthly,
    )


def run():
    verify(V1)
    verify(V2)
    if not CACHE.exists():
        prepare()
    data = pd.read_parquet(
        CACHE, filters=[("issue_d", "<", pd.Timestamp("2016-01-01"))]
    )
    cols = json.loads((V1 / "models/serving_bundle.json").read_text())[
        "feature_columns"
    ]
    with (V1 / "models/lightgbm_calibrated_sigmoid.pkl").open("rb") as f:
        booster = pickle.load(f).estimator.booster_
    params = dict(
        booster.params, num_iterations=booster.current_iteration(), num_threads=4
    )
    folds = json.loads((V2 / "artifacts/vintage_v2.json").read_text())
    results = []
    for fold in folds:
        print(fold["term"], fold["year"], flush=True)
        results.append(
            evaluate(data, fold["term"], fold["year"], params, cols, fold["scores"])
        )
    extra = evaluate(data, 36, 2012, params, cols)
    output = ROOT / "artifacts/temporal_v3.json"
    output.write_text(
        json.dumps(dict(matched=results, earlier_check=extra), indent=2) + "\n"
    )


if __name__ == "__main__":
    run()
