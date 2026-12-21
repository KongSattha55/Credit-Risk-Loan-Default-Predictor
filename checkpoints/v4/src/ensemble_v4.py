"""V4 temporal ensembles. Run python -m src.ensemble_v4."""

import json
import pickle
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from src.maturity import CACHE, FINAL, metrics, prepare, transform
from src.temporal_v3 import SHALLOW, calibrate, decay
from src.vintage_benchmark import ROOT, V1, split, verify

V3 = ROOT / "checkpoints/v3"


def ensembles(raw, future, labels, weights):
    """Fit calibrators and stack only on prior-year base predictions."""
    names = list(raw)
    pred = {k: calibrate(raw[k], future[k], labels, weights) for k in names}
    pred["tree_blend"] = (pred["combined"] + pred["catboost"]) / 2
    pred["mean3"] = np.mean([pred[k] for k in names], axis=0)
    stack = LogisticRegression(random_state=42, max_iter=500).fit(
        np.column_stack([raw[k] for k in names]), labels, sample_weight=weights
    )
    pred["stack"] = stack.predict_proba(np.column_stack([future[k] for k in names]))[
        :, 1
    ]
    return pred, dict(zip(names, stack.coef_[0].tolist()))


def evaluate(data, ref, params, cols):
    from catboost import CatBoostClassifier

    term, year = ref["term"], ref["year"]
    print(term, year, flush=True)
    train, cal, test = split(data, term, year)
    tr, va, te = [m.index[m] for m in (train, cal, test)]
    rows = data[train | cal | test]
    y = rows.loan_status.map(FINAL)
    features, _ = transform(rows, train.loc[rows.index], y)
    x = features[cols]
    wt = decay(rows.issue_d.loc[tr], 12)
    wc = decay(rows.issue_d.loc[va], 6)
    base = lgb.train(
        params | SHALLOW, lgb.Dataset(x.loc[tr], label=y.loc[tr], weight=wt)
    )
    cat = CatBoostClassifier(
        iterations=240,
        depth=5,
        learning_rate=0.035,
        random_seed=42,
        thread_count=4,
        verbose=False,
        allow_writing_files=False,
        scale_pos_weight=params["scale_pos_weight"],
    )
    cat.fit(x.loc[tr], y.loc[tr], sample_weight=wt)
    scaler = StandardScaler().fit(x.loc[tr], sample_weight=wt)
    linear = LogisticRegression(max_iter=1000, random_state=42).fit(
        scaler.transform(x.loc[tr]), y.loc[tr], sample_weight=wt
    )

    def predict(idx):
        z = x.loc[idx]
        return dict(
            combined=base.predict(z, num_threads=4),
            catboost=cat.predict_proba(z, thread_count=4)[:, 1],
            linear=linear.predict_proba(scaler.transform(z))[:, 1],
        )

    pred, coef = ensembles(predict(va), predict(te), y.loc[va], wc)
    scores = {k: metrics(y.loc[te], v) for k, v in pred.items()}
    for k, value in scores["combined"].items():
        if not np.isclose(value, ref["scores"]["combined"][k], atol=1e-7, rtol=0):
            raise ValueError(f"V3 mismatch {term} {year} {k}")
    for k in ("v1", "shallow", "blend", "beta"):
        if k in ref["scores"]:
            scores[k] = ref["scores"][k]
    monthly = []
    months = rows.issue_d.loc[te].dt.month.to_numpy()
    actual = y.loc[te].to_numpy()
    for m in range(1, 10):
        ix = months == m
        monthly.append(
            dict(
                month=m,
                n=int(ix.sum()),
                brier={
                    k: float(np.mean((v[ix] - actual[ix]) ** 2))
                    for k, v in pred.items()
                },
            )
        )
    return dict(
        term=term,
        year=year,
        train=len(tr),
        calibration=len(va),
        scores=scores,
        coefficients=coef,
        monthly=monthly,
    )


def run():
    for v in ("v1", "v2", "v3"):
        verify(ROOT / "checkpoints" / v)
    if not CACHE.exists():
        prepare()
    data = pd.read_parquet(
        CACHE, filters=[("issue_d", "<", pd.Timestamp("2016-01-01"))]
    )
    cols = json.loads((V1 / "models/serving_bundle.json").read_text())[
        "feature_columns"
    ]
    with (V1 / "models/lightgbm_calibrated_sigmoid.pkl").open("rb") as f:
        params = dict(pickle.load(f).estimator.booster_.params, num_threads=4)
    previous = json.loads((V3 / "artifacts/temporal_v3.json").read_text())
    results = [evaluate(data, r, params, cols) for r in previous["matched"]]
    extra = evaluate(data, previous["earlier_check"], params, cols)
    (ROOT / "artifacts/ensemble_v4.json").write_text(
        json.dumps(dict(matched=results, earlier_check=extra), indent=2) + "\n"
    )


if __name__ == "__main__":
    run()
