"""Reproduce checkpoint predictions and cache only local policy inputs."""

import json
import pickle
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from src.maturity import CACHE, FINAL, metrics, prepare, transform, dc
from src.temporal_v3 import SHALLOW, calibrate, decay
from src.vintage_benchmark import ROOT, V1, split, verify
from src.ensemble_v4 import ensembles

LOCAL = CACHE.parent / "v5_scores.parquet"
CASH = [
    "total_rec_prncp",
    "total_rec_int",
    "total_rec_late_fee",
    "recoveries",
    "collection_recovery_fee",
]


def cashflows(data):
    keys = [
        "issue_d",
        "loan_status",
        "loan_amnt",
        "funded_amnt",
        "installment",
        "int_rate",
        "term",
    ]
    cf = pd.read_csv(dc.RAW, usecols=keys + CASH, low_memory=False).dropna(
        subset=["issue_d"]
    )
    cf["issue_d"] = pd.to_datetime(cf.issue_d, format="%b-%Y")
    cf["term"] = dc.parse_term(cf.term).astype(int)
    cf = cf[cf.issue_d.dt.year < 2016].reset_index(drop=True)
    pd.testing.assert_frame_equal(
        data[keys].reset_index(drop=True), cf[keys], check_dtype=False, check_exact=True
    )
    cf.index = data.index
    return cf


def evaluate(data, ref, params, cols, cf, *, extra_test=None):
    from catboost import CatBoostClassifier

    term, year = ref["term"], ref["year"]
    print(term, year, flush=True)
    train, cal, test = split(data, term, year)
    reference_test = test.copy()
    if extra_test is not None:
        if (extra_test & (train | cal | test)).any():
            raise ValueError("Overlapping evaluation extension")
        test = test | extra_test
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

    # The prior year doubles as calibration and policy development data.
    policy = va[rows.loc[va, "term"].eq(term)]
    idx = policy.append(te)
    raw = predict(va)
    pred, _ = ensembles(raw, predict(idx), y.loc[va], wc)
    out = cf.loc[idx].copy()
    out["year"] = year
    out["test"] = out.index.isin(te)
    out["event"] = y.loc[idx]
    for name, changes in [
        ("v1", {}),
        ("unweighted", dict(SHALLOW, scale_pos_weight=1.0)),
    ]:
        model = lgb.train(params | changes, lgb.Dataset(x.loc[tr], label=y.loc[tr]))
        pred[name] = calibrate(
            model.predict(x.loc[va], num_threads=4),
            model.predict(x.loc[idx], num_threads=4),
            y.loc[va],
        )
    pred["blend"] = (pred["v1"] + pred["unweighted"]) / 2
    for version, key in [
        ("V1", "v1"),
        ("V2", "blend"),
        ("V3", "combined"),
        ("V4", "stack"),
    ]:
        out[version] = pred[key]
        check = reference_test.index[reference_test]
        for metric, val in metrics(y.loc[check], out.loc[check, version].to_numpy()).items():
            if not np.isclose(val, ref["scores"][key][metric], atol=1e-7, rtol=0):
                raise ValueError(f"Mismatch: {version} {year} {term} {metric}")
    return out


def run():
    for v in ("v1", "v2", "v3", "v4"):
        verify(ROOT / "checkpoints" / v)
    if not CACHE.exists():
        prepare()
    data = pd.read_parquet(
        CACHE, filters=[("issue_d", "<", pd.Timestamp("2016-01-01"))]
    )
    cf = cashflows(data)
    cols = json.loads((V1 / "models/serving_bundle.json").read_text())[
        "feature_columns"
    ]
    with (V1 / "models/lightgbm_calibrated_sigmoid.pkl").open("rb") as f:
        booster = pickle.load(f).estimator.booster_
        params = dict(
            booster.params, num_threads=4, num_iterations=booster.current_iteration()
        )
    r = json.loads((ROOT / "checkpoints/v4/artifacts/ensemble_v4.json").read_text())
    pd.concat(
        [
            evaluate(data, ref, params, cols, cf)
            for ref in r["matched"] + [r["earlier_check"]]
        ],
        ignore_index=True,
    ).to_parquet(LOCAL)


if __name__ == "__main__":
    run()
