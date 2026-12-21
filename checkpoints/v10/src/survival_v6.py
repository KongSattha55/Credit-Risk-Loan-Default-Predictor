"""Grouped competing risks for payment cessation and payoff. Run python -m src.survival_v6."""

import json
import lightgbm as lgb
import numpy as np
import pandas as pd
from src.maturity import CACHE, FINAL, dc, metrics, prepare, transform
from src.vintage_benchmark import ROOT, V1, split, verify
from src.temporal_v3 import decay, calibrate
from src.profit_scores import LOCAL
from src.profit_v5 import economics
from src.profit_cutoff import rate_aware_rule

DATES = CACHE.parent / "v6_dates.parquet"
KEYS = ["issue_d", "term", "loan_status", "loan_amnt", "installment"]


def dates():
    if not DATES.exists():
        d = (
            pd.read_csv(
                dc.RAW,
                usecols=KEYS + ["last_pymnt_d", "total_rec_prncp"],
                low_memory=False,
            )
            .dropna(subset=["issue_d"])
            .reset_index(drop=True)
        )
        for c in ["issue_d", "last_pymnt_d"]:
            d[c] = pd.to_datetime(d[c], format="%b-%Y")
        d["term"] = dc.parse_term(d.term).astype(int)
        d.to_parquet(DATES)
    return pd.read_parquet(DATES)


def timing(d):
    # 0 = right censored, 1 = payment cessation followed by charge-off, 2 = paid
    cause = d.loan_status.map(FINAL).map({1: 1, 0: 2}).fillna(0).astype(int)
    age = (
        (d.last_pymnt_d.dt.year - d.issue_d.dt.year) * 12
        + d.last_pymnt_d.dt.month
        - d.issue_d.dt.month
    )
    missing = age.isna()
    if (age < 0).any() or (
        missing & ((cause == 2) | ((cause == 1) & (d.total_rec_prncp != 0)))
    ).any():
        raise ValueError("Invalid or unsupported payment history")
    age = age.fillna(0).astype(int) + (cause == 1).astype(int)
    return pd.DataFrame(dict(cause=cause, age=age.where(cause == 0, age.clip(lower=1))))


def periods(term):
    return [*range(6, term, 6), term - 1, np.inf]


def person_period(events, terms):
    blocks = []
    for term in (36, 60):
        start = 0
        for end in periods(term):
            valid = (
                (terms == term)
                & (events.age > start)
                & ((events.cause > 0) | (events.age >= end))
            )
            e = events[valid]
            if len(e):
                blocks.append(
                    pd.DataFrame(
                        dict(start=start, label=e.cause.where(e.age <= end, 0)),
                        index=e.index,
                    )
                )
            start = end
    return pd.concat(blocks)


def advance(survival, hazards, tail=False):
    # Conditional on eventual resolution, allocate the open tail to its two causes.
    causes = hazards[:, 1:].copy()
    if tail:
        causes /= causes.sum(axis=1, keepdims=True)
    inc = survival[:, None] * causes
    return survival - inc.sum(axis=1), inc


def predict(model, x, term):
    s = np.ones(len(x))
    cif = np.zeros((len(x), 2))
    curves = {}
    start = 0
    for end in periods(term):
        p = model.predict(x.assign(start=start), num_threads=4)
        s, inc = advance(s, p, np.isinf(end))
        cif += inc
        curves[str(end)] = cif.copy()
        start = end
    return curves


def evaluate(data, events, book, cols, term, year, *, return_scores=False, extra_test=None):
    print(term, year, flush=True)
    _, cal, test = split(data, term, year)
    train = data.issue_d.dt.year < year - 1
    if extra_test is not None:
        if (extra_test & (train | cal | test)).any():
            raise ValueError("Overlapping evaluation extension")
        test = test | extra_test
    va = cal & data.term.eq(term)
    idx = data.index[va].append(data.index[test])
    rows = data[train | va | test]
    # Only resolved training labels contribute to supervised feature maps.
    y = rows.loan_status.map(FINAL)
    features, _ = transform(rows, train.loc[rows.index] & y.notna(), y.fillna(0))
    x = features[cols].astype("float32")
    risk = person_period(events.loc[train], data.term.loc[train])
    w = decay(data.issue_d.loc[train], 12)
    weights = pd.Series(w, index=data.index[train]).loc[risk.index]
    design = x.loc[risk.index].assign(start=risk.start.to_numpy())
    model = lgb.train(
        dict(
            objective="multiclass",
            num_class=3,
            num_threads=4,
            verbosity=-1,
            learning_rate=0.07,
            num_leaves=15,
            max_depth=5,
            min_data_in_leaf=150,
            seed=42,
        ),
        lgb.Dataset(design, label=risk.label, weight=weights),
        num_boost_round=90,
    )
    curves = predict(model, x.loc[idx], term)
    a = book[(book.year == year) & (book.term == term)].copy().reset_index(drop=True)
    pd.testing.assert_frame_equal(
        a[KEYS], data.loc[idx, KEYS].reset_index(drop=True), check_dtype=False
    )
    cut = int(va.sum())
    if not np.array_equal(a.test.to_numpy(), np.arange(len(a)) >= cut):
        raise ValueError("Policy row mismatch")
    raw = curves["inf"][:, 0]
    a["pd"] = calibrate(
        raw[:cut], raw, a.event.iloc[:cut], decay(a.issue_d.iloc[:cut], 6)
    )
    if return_scores:
        return a["pd"].to_numpy()
    prior = a.iloc[:cut]
    te = a.iloc[cut:]
    mask = rate_aware_rule(prior, economics(prior)["profit"], te[["pd", "int_rate"]])
    money = {k: float(v[mask].sum()) for k, v in economics(te).items()}
    e = events.loc[test]
    horizons = {}
    for end, c in curves.items():
        observed = e.age <= float(end)
        horizons[end] = {
            name: metrics((observed & (e.cause == i)).astype(int), c[cut:, i - 1])
            for i, name in [(1, "cessation"), (2, "paid")]
        }
    return dict(
        term=term,
        year=year,
        train=int(train.sum()),
        censored=int((events.loc[train].cause == 0).sum()),
        periods=len(risk),
        horizons=horizons,
        scores=metrics(te.event, te.pd.to_numpy()),
        policy=dict(
            n=len(te),
            approved=int(mask.sum()),
            charged_off=int(te.event[mask].sum()),
            lent=float(te.funded_amnt[mask].sum()),
            **money,
        ),
    )


def run():
    for i in range(1, 6):
        verify(ROOT / "checkpoints" / f"v{i}")
    if not CACHE.exists():
        prepare()
    data = pd.read_parquet(
        CACHE, filters=[("issue_d", "<", pd.Timestamp("2016-01-01"))]
    ).reset_index(drop=True)
    d = dates()
    d = d[d.issue_d.dt.year < 2016].reset_index(drop=True)
    pd.testing.assert_frame_equal(data[KEYS], d[KEYS], check_dtype=False)
    events = timing(d)
    book = pd.read_parquet(LOCAL)
    cols = json.loads((V1 / "models/serving_bundle.json").read_text())[
        "feature_columns"
    ]
    ref = json.loads((ROOT / "checkpoints/v4/artifacts/ensemble_v4.json").read_text())
    result = [
        evaluate(data, events, book, cols, f["term"], f["year"])
        for f in ref["matched"] + [ref["earlier_check"]]
    ]
    (ROOT / "artifacts/survival_v6.json").write_text(
        json.dumps(dict(matched=result[:-1], earlier_check=result[-1]), indent=2) + "\n"
    )


if __name__ == "__main__":
    run()
