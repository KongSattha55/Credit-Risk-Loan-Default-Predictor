"""Test the retraining fixes on finished loans. Run python -m src.retrain_backtest.

Same five cohorts as V2-V7: train through year Y-2, calibrate on Y-1, test on
January-September of Y. `current` is the recipe of the original served model.
Tree counts come from AUC on the calibration year, never from the test year.
"""

import json
import pickle

import lightgbm as lgb
import pandas as pd

from src.maturity import CACHE, FINAL, metrics, prepare, transform
from src.temporal_v3 import SHALLOW, calibrate, decay
from src.vintage_benchmark import FOLDS, ROOT, V1, split, verify

OUTPUT = ROOT / "artifacts/retrain_backtest.json"
# Not collected before late 2015, so almost every training value is a filled-in median.
SPARSE = ["open_acc_6m", "open_act_il", "open_il_12m", "open_il_24m", "mths_since_rcnt_il",
          "total_bal_il", "il_util", "open_rv_12m", "open_rv_24m", "max_bal_bc", "all_util",
          "inq_fi", "total_cu_tl", "inq_last_12m"]
NEVER_SERVED = ["emp_title_log_freq"]
MAX_TREES = 1500


def at_issue(data):
    """Credit history measured at the issue date instead of 2019-01."""
    gap = (2019 - data.issue_d.dt.year) * 12 + 1 - data.issue_d.dt.month
    return data.assign(cr_history_months=(data.cr_history_months.astype(float) - gap).clip(lower=0))


def recipes(params):
    """name -> (parameters, clean features, stop on AUC, recency weights)."""
    return {
        "current": (params, False, False, False),
        "clean features": (params, True, False, False),
        "+ more trees": (params, True, True, False),
        "shallow, 240 trees": (params | SHALLOW, True, False, True),
        "shallow, AUC stop": (params | SHALLOW, True, True, True),
        "shallow, AUC stop, unweighted": (params | SHALLOW | {"scale_pos_weight": 1.0}, True, True, True),
    }


def fit(params, stop, x, y, tr, va, weight):
    train = lgb.Dataset(x.loc[tr], label=y.loc[tr], weight=weight)
    if not stop:
        return lgb.train(params, train), params["num_iterations"]
    params = {k: v for k, v in params.items() if k != "num_iterations"} | {"metric": "auc"}
    model = lgb.train(params, train, MAX_TREES, valid_sets=[lgb.Dataset(x.loc[va], label=y.loc[va], reference=train)],
                      callbacks=[lgb.early_stopping(100, verbose=False)])
    return model, model.best_iteration


def evaluate(raw, fixed, term, year, params, cols):
    print(term, year, flush=True)
    train, cal, test = split(raw, term, year)
    tr, va, te = [m.index[m] for m in (train, cal, test)]
    keep = train | cal | test
    y = raw.loan_status[keep].map(FINAL)
    views = {}
    for clean, data in ((False, raw), (True, fixed)):
        x, _ = transform(data[keep], train[keep], y)
        views[clean] = x[[c for c in cols if not clean or c not in SPARSE + NEVER_SERVED]]
    out = {}
    for name, (p, clean, stop, recent) in recipes(params).items():
        x = views[clean]
        model, trees = fit(p, stop, x, y, tr, va, decay(raw.issue_d.loc[tr], 12) if recent else None)
        past, future = [model.predict(x.loc[i], num_iteration=trees, num_threads=4) for i in (va, te)]
        pred = calibrate(past, future, y.loc[va], decay(raw.issue_d.loc[va], 6) if recent else None)
        out[name] = dict(trees=int(trees), **metrics(y.loc[te], pred))
    return dict(term=term, year=year, train=len(tr), scores=out)


def run():
    verify(V1)
    if not CACHE.exists():
        prepare()
    raw = pd.read_parquet(CACHE, filters=[("issue_d", "<", pd.Timestamp("2016-01-01"))])
    cols = json.loads((V1 / "models/serving_bundle.json").read_text())["feature_columns"]
    with (V1 / "models/lightgbm_calibrated_sigmoid.pkl").open("rb") as f:
        booster = pickle.load(f).estimator.booster_
    params = dict(booster.params, num_iterations=booster.current_iteration(), num_threads=4)
    fixed = at_issue(raw)
    folds = [evaluate(raw, fixed, t, y, params, cols) for t, years in FOLDS.items() for y in years]
    OUTPUT.write_text(json.dumps(folds, indent=2) + "\n")
    table = pd.DataFrame([dict(recipe=k, term=f["term"], year=f["year"], **s)
                          for f in folds for k, s in f["scores"].items()])
    table["rate_error"] = (table.predicted - table.observed).abs()
    print(table.groupby("recipe", sort=False)[["auc", "ap", "brier", "log_loss", "rate_error"]].mean().round(6).to_string())
    for col in ("auc", "brier", "trees", "predicted"):
        print(f"\n{col}\n" + table.pivot_table(index=["term", "year"], columns="recipe", values=col, sort=False).round(5).to_string())


if __name__ == "__main__":
    run()
