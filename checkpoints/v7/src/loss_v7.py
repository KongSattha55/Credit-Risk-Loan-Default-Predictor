"""Origination-time exposure, recovery and principal loss benchmark."""

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.lgd_scores import SCORES
from src.profit_scores import CACHE, ROOT, cashflows
from src.profit_v5 import economics
from src.survival_v6 import KEYS
from src.temporal_v3 import decay
from src.vintage_benchmark import split, verify

CASH_PATH = CACHE.parent / "v7_cash.parquet"
FEATURES = [
    "funded_amnt",
    "int_rate",
    "installment",
    "annual_inc",
    "dti",
    "emp_length",
    "fico_range_low",
    "inq_last_6mths",
    "open_acc",
    "pub_rec",
    "revol_bal",
    "revol_util",
    "total_acc",
    "delinq_2yrs",
    "grade",
    "sub_grade",
    "home_ownership",
    "purpose",
    "verification_status",
]


def targets(df):
    fields = ["funded_amnt", "total_rec_prncp", "recoveries", "collection_recovery_fee"]
    if not np.isfinite(df[fields]).all().all() or (df.funded_amnt <= 0).any():
        raise ValueError("Invalid loan cash flows")
    balance = (df.funded_amnt - df.total_rec_prncp).clip(lower=0, upper=df.funded_amnt)
    recovery = (df.recoveries - df.collection_recovery_fee).clip(lower=0, upper=balance)
    return balance, recovery


def model(x, y, w, offers):
    estimator = lgb.LGBMRegressor(
        n_estimators=90,
        num_leaves=9,
        learning_rate=0.04,
        min_child_samples=60,
        reg_lambda=5,
        n_jobs=4,
        verbosity=-1,
        random_state=42,
    )
    estimator.fit(x, y, sample_weight=w / w.mean())
    return np.clip(estimator.predict(offers), 0, 1)


def severity(train, cash, offers):
    # Fit categories, temporal weights and both regressors on historical charge-offs only.
    x = train[FEATURES].copy()
    z = offers[FEATURES].copy()
    for c in x.select_dtypes(exclude="number"):
        x[c] = x[c].astype("category")
        z[c] = z[c].astype(x[c].dtype)
    bal, rec = targets(cash)
    w = decay(train.issue_d, 12)
    funded = train.funded_amnt
    constant = np.sum(w * (bal - rec)) / np.sum(w * funded)
    exposure = model(x, bal / funded, w * funded, z)
    keep = bal > 0
    recovery = model(x[keep], rec[keep] / bal[keep], (w * bal)[keep], z)
    return constant, exposure, recovery


def policy(history, offers):
    def design(df):
        return np.column_stack(
            [np.ones(len(df)), df.V4, df.V4**2, df.int_rate, df.el_rate]
        )

    weights = np.sqrt(history.funded_amnt.to_numpy())
    margin = economics(history)["profit"].to_numpy() / history.funded_amnt.to_numpy()
    coef = np.linalg.lstsq(
        design(history) * weights[:, None], margin * weights, rcond=None
    )[0]
    return design(offers) @ coef > 0


def fold(data, cash, group, term, year):
    train, cal, test = split(data, term, year)
    charged = train & data.term.eq(term) & data.loan_status.str.endswith("Charged Off")
    idx = data.index[cal & data.term.eq(term)].append(data.index[test])
    offers = data.loc[idx]
    a = group.reset_index(drop=True).copy()
    pd.testing.assert_frame_equal(
        a[KEYS + ["funded_amnt"]],
        offers[KEYS + ["funded_amnt"]].reset_index(drop=True),
        check_dtype=False,
    )
    if not np.array_equal(a.test, test.loc[idx]):
        raise ValueError("Unexpected split")
    const, exposure, rec = severity(data.loc[charged], cash.loc[charged], offers)
    a["severity"] = exposure * (1 - rec)
    a["ead"] = exposure * a.funded_amnt
    a["recovered"] = a.ead * rec
    a["el_rate"] = a.V4 * a.severity
    t = a[a.test]
    approved = policy(a[~a.test], t[["V4", "int_rate", "el_rate"]])
    money = economics(t)
    bal, recovery = targets(t)
    actual = (bal - recovery) * t.event
    default = t.event.eq(1)
    excess = (t.recoveries - t.collection_recovery_fee > bal) & default
    common = dict(
        term=term,
        year=year,
        extra=term == 36 and year == 2012,
        n=len(t),
        events=int(default.sum()),
        train_defaults=int(charged.sum()),
        actual=actual.sum(),
        cap_count=int(excess.sum()),
        funded_defaults=t.funded_amnt[default].sum(),
        actual_balance=bal[default].sum(),
        forecast_balance=t.ead[default].sum(),
        actual_recovery=recovery[default].sum(),
        forecast_recovery=t.recovered[default].sum(),
        constant=const,
    )
    result = []
    for version in ["V1", "V2", "V3", "V4", "V5", "V6", "V7"]:
        pd_score = t["V4" if version in ("V5", "V7") else version]
        conditional = t.funded_amnt * (t.severity if version == "V7" else const)
        el = pd_score * conditional
        err = el - actual
        result.append(
            dict(
                **common,
                version=version,
                expected=el.sum(),
                sse=(err**2).sum(),
                abs_error=err.abs().sum(),
                conditional_sse=((conditional - actual)[default] ** 2).sum(),
                predicted_on_defaults=conditional[default].sum(),
            )
        )
    selected = t[approved]
    decision = dict(
        **common,
        approved=len(selected),
        charged_off=selected.event.sum(),
        lent=selected.funded_amnt.sum(),
        portfolio_el=(selected.el_rate * selected.funded_amnt).sum(),
        portfolio_loss=actual[approved].sum(),
        **{k: v[approved].sum() for k, v in money.items()},
    )
    return result, decision


def summarize(d):
    return d.assign(
        rmse=np.sqrt(d.sse / d.n),
        mae=d.abs_error / d.n,
        severity_rmse=np.sqrt(d.conditional_sse / d.events),
        bias=d.expected - d.actual,
        severity_gap=d.predicted_on_defaults - d.actual,
        probability_gap=d.expected - d.predicted_on_defaults,
    )


def run():
    for i in range(1, 7):
        verify(ROOT / "checkpoints" / f"v{i}")
    data = pd.read_parquet(
        CACHE, filters=[("issue_d", "<", pd.Timestamp("2016-01-01"))]
    )
    if not CASH_PATH.exists():
        cashflows(data).reset_index(drop=True).to_parquet(CASH_PATH)
    cash = pd.read_parquet(CASH_PATH)
    data = data.reset_index(drop=True)
    pd.testing.assert_frame_equal(
        data[KEYS + ["funded_amnt"]], cash[KEYS + ["funded_amnt"]], check_dtype=False
    )
    book = pd.read_parquet(SCORES)
    results = []
    decisions = []
    for (term, year), group in book.groupby(["term", "year"]):
        r, p = fold(data, cash, group, term, year)
        results.extend(r)
        decisions.append(p)
    folds = pd.DataFrame(results)
    policies = pd.DataFrame(decisions)
    matched = folds[~folds.extra]
    total = summarize(
        matched.groupby("version", as_index=False)[
            [
                "n",
                "events",
                "actual",
                "expected",
                "sse",
                "abs_error",
                "conditional_sse",
                "predicted_on_defaults",
            ]
        ].sum()
    )
    old = pd.read_csv(ROOT / "checkpoints/v6/artifacts/survival_v6_summary.csv")
    chosen = policies[~policies.extra].sum(numeric_only=True)
    row = dict(
        version="V7",
        rule="rate_and_loss",
        approval=chosen.approved / chosen.n,
        charge_off=chosen.charged_off / chosen.approved,
        margin=chosen.profit / chosen.lent,
        profit=chosen.profit,
        funding_7=chosen.funding_7,
    )
    for metric in ["auc", "ap", "brier", "log_loss"]:
        row[metric] = old.loc[old.version == "V4", metric].item()
    summary = total.merge(
        pd.concat([old, pd.DataFrame([row])]), on="version", validate="one_to_one"
    )
    summary.to_csv(ROOT / "artifacts/loss_v7_summary.csv", index=False)
    summarize(folds).to_csv(ROOT / "artifacts/loss_v7_folds.csv", index=False)
    policies.to_csv(ROOT / "artifacts/loss_v7_policy.csv", index=False)
    print(
        summary[
            [
                "version",
                "expected",
                "actual",
                "rmse",
                "severity_rmse",
                "mae",
                "profit",
                "approval",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    run()
