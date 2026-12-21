"""Replay the most recent two benchmark folds and score Q4 separately."""

import json
import pickle
import numpy as np
import pandas as pd
from src import profit_scores, survival_v6
from src.maturity import FINAL, CACHE
from src.vintage_benchmark import ROOT, V1, verify
from src.loss_v7 import CASH_PATH, SCORES, KEYS

EXTENDED = CACHE.parent / "v10_scores.parquet"
LATEST = {(36, 2015), (60, 2013)}


def extension(data, term, year):
    if (term, year) not in LATEST:
        raise ValueError("No extension for this fold")
    return (
        data.term.eq(term)
        & data.issue_d.dt.year.eq(year)
        & data.issue_d.dt.month.gt(9)
        & data.loan_status.isin(FINAL)
    )


def run():
    for i in range(1, 10):
        verify(ROOT / "checkpoints" / f"v{i}")
    data = pd.read_parquet(
        CACHE, filters=[("issue_d", "<", pd.Timestamp("2016-01-01"))]
    ).reset_index(drop=True)
    cf = pd.read_parquet(CASH_PATH)
    d = survival_v6.dates()
    d = d[d.issue_d.dt.year < 2016].reset_index(drop=True)
    for other in (cf, d):
        pd.testing.assert_frame_equal(data[KEYS], other[KEYS], check_dtype=False)
    events = survival_v6.timing(d)
    cols = json.loads((V1 / "models/serving_bundle.json").read_text())[
        "feature_columns"
    ]
    with (V1 / "models/lightgbm_calibrated_sigmoid.pkl").open("rb") as f:
        booster = pickle.load(f).estimator.booster_
    params = dict(
        booster.params, num_threads=4, num_iterations=booster.current_iteration()
    )
    r = json.loads((ROOT / "checkpoints/v4/artifacts/ensemble_v4.json").read_text())
    old = pd.read_parquet(SCORES)
    frames = []
    for ref in r["matched"]:
        t, y = ref["term"], ref["year"]
        if (t, y) not in LATEST:
            continue
        q = extension(data, t, y)
        a = profit_scores.evaluate(data, ref, params, cols, cf, extra_test=q)
        a["V6"] = survival_v6.evaluate(
            data, events, a, cols, t, y, return_scores=True, extra_test=q
        )
        orig = old[(old.term == t) & (old.year == y)]
        replay = a[~a.index.isin(data.index[q])]
        pd.testing.assert_frame_equal(
            orig[KEYS].reset_index(drop=True),
            replay[KEYS].reset_index(drop=True),
            check_dtype=False,
        )
        scores = ["V1", "V2", "V3", "V4", "V6"]
        np.testing.assert_allclose(orig[scores], replay[scores], atol=1e-7, rtol=0)
        frames.append(a)
    pd.concat(frames, ignore_index=True).to_parquet(EXTENDED, index=False)


if __name__ == "__main__":
    run()
