"""V10 retrospective validation and portfolio challenger."""

import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from src import macro_v9 as macro
from src.validation_scores import LATEST, EXTENDED, extension
from src.loss_v7 import ROOT, CACHE, CASH_PATH, SCORES, verify
from src.maturity import FINAL, metrics

ART = ROOT / "artifacts"
FROZEN = ROOT / "checkpoints/v9/artifacts"
VERSIONS = [*macro.VERSIONS, "V10"]
BASES = ["V1", "V2", "V3", "V4", "V6"]


def blend(v8, v9):
    return 0.5 * v8 + 0.5 * v9


def psi(reference, current):
    values = np.unique(np.asarray(reference)[np.isfinite(reference)])
    if not len(values):
        raise ValueError("Missing PSI reference")
    if len(values) <= 10:
        edges = np.r_[
            values[0],
            (values[1:] + values[:-1]) / 2,
            np.nextafter(float(values[-1]), np.inf),
        ]
    else:
        edges = np.unique(np.nanquantile(reference, np.arange(1, 10) / 10))

    # Retain a separate bin for missing values.
    def distribution(x):
        x = np.asarray(x, dtype=float)
        bins = np.r_[-np.inf, edges, np.inf]
        counts = (
            np.r_[np.histogram(x[np.isfinite(x)], bins=bins)[0], np.isnan(x).sum()]
            + 0.5
        )
        return counts / counts.sum()

    a, b = distribution(reference), distribution(current)
    return ((a - b) * np.log(a / b)).sum()


def paired(df, reference="V8", draws=10000):
    # Match calendar months across terms and resample within issue year.
    profits = df.groupby(["issue_d", "version"]).profit.sum().unstack()
    diff = profits.subtract(profits[reference], axis=0)
    rng = np.random.default_rng(42)
    sims = np.zeros((draws, len(diff.columns)))
    for _, group in diff.groupby(diff.index.year):
        ix = rng.integers(0, len(group), (draws, len(group)))
        sims += group.to_numpy()[ix].sum(axis=1)
    low, high = np.quantile(sims, [0.025, 0.975], axis=0)
    if len(diff) <= 12:
        signs = 1 - 2 * (
            (np.arange(2 ** len(diff))[:, None] >> np.arange(len(diff))) & 1
        )
    else:
        signs = rng.choice([-1, 1], (draws, len(diff)))
    observed = diff.sum().to_numpy()
    hits = (np.abs(signs @ diff.to_numpy()) >= np.abs(observed) - 1e-6).sum(axis=0)
    adjust = int(len(diff) > 12)
    raw = (hits + adjust) / (len(signs) + adjust)
    order = np.argsort(raw)
    order = order[diff.columns[order] != reference]
    holm = np.ones(len(raw))
    holm[order] = np.minimum(
        1, np.maximum.accumulate(raw[order] * np.arange(len(order), 0, -1))
    )
    return pd.DataFrame(
        dict(
            version=diff.columns,
            p_holm=holm,
            delta_vs_v8=observed,
            low=low,
            high=high,
            p_signflip=(hits + adjust) / (len(signs) + adjust),
            months_won=(diff > 0).sum().to_numpy(),
        )
    )


def diagnostics(t, reference, period, term, year):
    rows = []
    for key in BASES:
        y = t.event.to_numpy()
        p = t[key].to_numpy()
        x = logit(np.clip(p, 1e-7, 1 - 1e-7))
        fit = LogisticRegression(C=np.inf, max_iter=500, tol=1e-9).fit(x[:, None], y)
        rows.append(
            dict(
                period=period,
                term=term,
                year=year,
                model=key,
                **metrics(y, p),
                intercept=fit.intercept_[0],
                slope=fit.coef_[0, 0],
                psi=psi(reference[key], p),
            )
        )
    return rows


def run():
    for i in range(1, 10):
        verify(ROOT / "checkpoints" / f"v{i}")
    data = pd.read_parquet(
        CACHE, filters=[("issue_d", "<", pd.Timestamp("2016-01-01"))]
    ).reset_index(drop=True)
    cash = pd.read_parquet(CASH_PATH)
    cols = macro.KEYS + ["funded_amnt"]
    pd.testing.assert_frame_equal(data[cols], cash[cols], check_dtype=False)
    book = pd.read_parquet(SCORES)
    extended = pd.read_parquet(EXTENDED)
    panel = pd.read_csv(
        FROZEN / "macro_v9_inputs.csv", parse_dates=["issue_d"], index_col="issue_d"
    )
    extra = pd.read_csv(ART / "validation_v10_funds.csv", index_col=0, parse_dates=True)
    panel = pd.concat([panel, extra.rename(columns={"FEDFUNDS": "funds"})])
    months, calibration, drift, coverage = [], [], [], []
    for (term, year), group in book.groupby(["term", "year"]):
        if (term, year) == (36, 2012):
            continue
        q = None
        if (term, year) in LATEST:
            group = extended[(extended.term == term) & (extended.year == year)]
            q = extension(data, term, year)
            issued = (
                data.term.eq(term)
                & data.issue_d.dt.year.eq(year)
                & data.issue_d.dt.month.gt(9)
            )
            events = int(data.loc[q, "loan_status"].map(FINAL).sum())
            unknown = int(issued.sum() - q.sum())
            coverage.append(
                dict(
                    term=term,
                    year=year,
                    issued=issued.sum(),
                    resolved=q.sum(),
                    unresolved=unknown,
                    lower=events / issued.sum(),
                    upper=(events + unknown) / issued.sum(),
                )
            )
        t, stats, _ = macro.evaluate(
            data, cash, group, term, year, panel, extra_test=q, challenger=blend
        )
        months.extend(stats)
        tr, va, te = macro.split(data, term, year)
        prior = group[~group.test]
        original = t[t.issue_d.dt.month <= 9]
        calibration.extend(diagnostics(original, prior, "benchmark", term, year))
        pairs = [("benchmark", va & data.term.eq(term), te)]
        if q is not None:
            calibration.extend(
                diagnostics(
                    t[t.issue_d.dt.month > 9], original, "extension", term, year
                )
            )
            pairs.append(("extension", te, q))
        for period, ref, mask in pairs:
            for key in [
                "fico_range_low",
                "int_rate",
                "annual_inc",
                "dti",
                "loan_amnt",
                "revol_util",
                "inq_last_6mths",
                "open_acc",
            ]:
                drift.append(
                    dict(
                        period=period,
                        term=term,
                        year=year,
                        feature=key,
                        psi=psi(data.loc[ref, key], data.loc[mask, key]),
                    )
                )
    monthly = pd.concat(months, ignore_index=True)
    monthly["scenario_profit"] = (
        monthly.profit - monthly.credit_delta - monthly.funding_delta
    )
    monthly["period"] = np.where(monthly.issue_d.dt.month > 9, "extension", "benchmark")
    old = pd.read_csv(FROZEN / "macro_v9_monthly.csv", parse_dates=["issue_d"])
    replay = monthly[(monthly.period == "benchmark") & (monthly.version != "V10")]
    index = ["issue_d", "term", "scenario", "version"]
    check = ["funded_amnt", "n", "event", "profit", "loss", "scenario_profit", "el"]
    pd.testing.assert_frame_equal(
        old.set_index(index)[check].sort_index(),
        replay.set_index(index)[check].sort_index(),
        atol=0.01,
        rtol=0,
        check_dtype=False,
    )
    scores = pd.DataFrame(calibration)
    summary = []
    for period, rows in monthly.groupby("period"):
        base = rows[rows.scenario == "base"]
        comparisons = paired(base).set_index("version")
        stress = rows.groupby(["version", "scenario"]).scenario_profit.sum().unstack()
        for v in VERSIONS:
            model = v if v in BASES else "V4"
            c = scores[(scores.period == period) & (scores.model == model)]
            portfolio = base[base.version == v]
            summary.append(
                dict(
                    period=period,
                    version=v,
                    model=model,
                    n=c.n.sum(),
                    auc=c.auc.mean(),
                    brier=c.brier.mean(),
                    mean_abs_gap=(c.predicted - c.observed).abs().mean(),
                    max_score_psi=c.psi.max(),
                    lent=portfolio.funded_amnt.sum(),
                    loss=portfolio.loss.sum(),
                    chargeoff=portfolio.event.sum() / portfolio.n.sum(),
                    **stress.loc[v].to_dict(),
                    **comparisons.loc[v].to_dict(),
                )
            )
    results = pd.DataFrame(summary)
    for key, df in [
        ("summary", results),
        ("calibration", scores),
        ("features", pd.DataFrame(drift)),
        ("coverage", pd.DataFrame(coverage)),
        ("monthly", monthly),
    ]:
        df.to_csv(ART / f"validation_v10_{key}.csv", index=False)
    print(
        results[
            [
                "period",
                "version",
                "auc",
                "brier",
                "base",
                "delta_vs_v8",
                "low",
                "high",
                "p_signflip",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    run()
