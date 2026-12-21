"""Retrospective charge-off benchmark. Run with python -m src.maturity."""
import json
import pickle

import lightgbm as lgb
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

from src import data_cleaning as dc
from src.calibration_classes import LGBMBoosterWrapper, PreFitCalibratedClassifier
from src.feature_engineering import engineer_features

AS_OF = pd.Period("2019-03", freq="M")
BUFFER = 6
FINAL = {s: y for s, y in dc.TARGET_MAP.items() if s.endswith(("Fully Paid", "Charged Off"))}
CACHE = dc.BASE / "data/interim/maturity_raw.parquet"


def prepare():
    """Keep all issued loans until after the coverage audit."""
    parts = []
    for chunk in pd.read_csv(dc.RAW, chunksize=100_000, low_memory=False,
                             usecols=lambda c: c not in dc.COLS_TO_DROP or c == "loan_status"):
        chunk = chunk.dropna(subset=["issue_d"]).copy()
        chunk["issue_d"] = pd.to_datetime(chunk.issue_d, format="%b-%Y")
        chunk["term"] = dc.parse_term(chunk.term).astype(int)
        chunk["emp_length"] = dc.parse_emp_length(chunk.emp_length)
        for col in ["int_rate", "revol_util"]:
            chunk[col] = dc.parse_pct(chunk[col])
        chunk["cr_history_months"] = dc.months_since(
            chunk.pop("earliest_cr_line"), pd.Timestamp("2019-01-01")
        )
        parts.append(chunk.loc[chunk.issue_d.dt.year != 2016])
    CACHE.parent.mkdir(exist_ok=True, parents=True)
    pd.concat(parts, ignore_index=True).to_parquet(CACHE)


def mature(df, as_of=AS_OF, buffer=BUFFER):
    if buffer < 0 or not df.term.isin([36, 60]).all() or df.issue_d.isna().any():
        raise ValueError("Invalid maturity inputs")
    return as_of.ordinal - df.issue_d.dt.to_period("M").astype(int) >= df.term + buffer


def masks(df, term, strategy):
    year = (AS_OF - term - BUFFER).year
    issued = df.issue_d.dt.year
    eligible = mature(df)
    resolved = df.loan_status.isin(FINAL)
    test = eligible & resolved & df.term.eq(term) & issued.eq(year)
    selection = df.loan_status.isin(dc.TARGET_MAP)
    if strategy == "strict":
        selection = resolved
    elif strategy == "pooled_mature":
        selection = resolved & eligible
    elif strategy == "mature":
        selection = resolved & eligible & df.term.eq(term)
    elif strategy != "legacy":
        raise ValueError(strategy)
    return selection & (issued < year - 1), selection & issued.eq(year - 1), test


def transform(rows, fit, target):
    x = rows.drop(columns="loan_status").copy()
    x["default"] = target.astype(int)
    caps = {"dti": 100, "revol_util": 100}
    for c in ["annual_inc", "revol_bal"]:
        caps[c] = float(x.loc[fit, c].quantile(.99))
    for c, cap in caps.items():
        x[c] = x[c].clip(0, cap)
    numeric = x.select_dtypes(include="number").columns
    medians = x.loc[fit, numeric].median().fillna(0).to_dict()
    x[numeric] = x[numeric].astype(float).fillna(medians)
    engineered, maps = engineer_features(x.fillna("Unknown"), fit_mask=fit)
    return engineered, {"caps": caps, "medians": medians, "maps": maps}


def metrics(y, p):
    return dict(n=len(y), events=int(y.sum()), observed=float(y.mean()), predicted=float(p.mean()),
                auc=roc_auc_score(y, p), ap=average_precision_score(y, p),
                brier=brier_score_loss(y, p), log_loss=log_loss(y, p))


def run():
    from src.serving import FEATURES_PATH, load_bundle, load_served_model, served_booster

    bundle = load_bundle()
    cols = bundle["feature_columns"]
    current = load_served_model()
    booster = served_booster(current)
    params = booster.params.copy()
    params.update(num_iterations=booster.current_iteration(), num_threads=4)
    data = pd.read_parquet(CACHE)
    old = data[data.issue_d.dt.year < 2016]
    recent = data[(data.issue_d.dt.year >= 2017) & data.loan_status.isin(dc.TARGET_MAP)]
    original = pd.read_parquet(FEATURES_PATH, filters=[("issue_d", ">=", pd.Timestamp("2017-01-01"))])
    for c in ["issue_d", "loan_amnt", "installment"]:
        pd.testing.assert_series_equal(original[c].reset_index(drop=True),
                                       recent[c].reset_index(drop=True), check_dtype=False)
    original.index = recent.index
    if not (original.default == recent.loan_status.map(dc.TARGET_MAP)).all():
        raise ValueError("Original target mismatch")
    result = {"served_sha256": bundle["model_sha256"], "calibration": "sigmoid", "trees": booster.current_iteration(),
              "as_of": str(AS_OF), "buffer_months": BUFFER}
    for term in (36, 60):
        year = (AS_OF - term - BUFFER).year
        cohort = old[mature(old) & old.term.eq(term) & old.issue_d.dt.year.eq(year)]
        future = recent[recent.term.eq(term) & recent.loan_status.isin(FINAL)]
        actual = current.predict_proba(original.loc[future.index, cols])[:, 1]
        report = dict(test_year=year, issued=len(cohort), statuses=cohort.loan_status.value_counts().to_dict(),
                      recent_issued=int(((data.issue_d.dt.year >= 2017) & data.term.eq(term)).sum()),
                      served_recent=metrics(future.loan_status.map(FINAL), actual))
        result[str(term)] = report
        for strategy in ["legacy", "strict", "pooled_mature", "mature"]:
            train, cal, test = masks(old, term, strategy)
            rows = old[train | cal | test]
            if strategy in ("pooled_mature", "mature"):
                rows = pd.concat([rows, future])
            target = rows.loan_status.map(dc.TARGET_MAP if strategy == "legacy" else FINAL)
            features, prep = transform(rows, train.reindex(rows.index, fill_value=False), target)
            x = features[cols]
            tr, va, te = [m.index[m] for m in (train, cal, test)]
            model = lgb.train(params, lgb.Dataset(x.loc[tr], label=target.loc[tr]))
            fitted = PreFitCalibratedClassifier(LGBMBoosterWrapper(model), method="sigmoid").fit(x.loc[va], target.loc[va])
            report[strategy] = dict(train=len(tr), calibration=len(va),
                                    **metrics(target.loc[te], fitted.predict_proba(x.loc[te])[:, 1]))
            if strategy in ("pooled_mature", "mature"):
                report[strategy + "_recent"] = metrics(target.loc[future.index],
                                                      fitted.predict_proba(x.loc[future.index])[:, 1])
                with (CACHE.parent / f"chargeoff_{strategy}_{term}.pkl").open("wb") as f:
                    pickle.dump(dict(model=fitted, preprocessing=prep, columns=cols, term=term), f)
    output = dc.BASE / "artifacts/maturity_comparison.json"
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(output.read_text())


if __name__ == "__main__":
    prepare()
    run()
