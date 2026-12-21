"""V9 matched portfolio stress test. Run python -m src.macro_v9."""

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.linear_model import Ridge
from src.macro_data import PANEL
from src.maturity import FINAL
from src.portfolio_v8 import (
    ROOT,
    CASH_PATH,
    CACHE,
    SCORES,
    KEYS,
    verify,
    split,
    targets,
    severity,
    allocate,
    rankings,
    economics,
    simulate,
    BUDGET,
    RHO,
)

# Percentage-point shocks: unemployment, inflation, real growth, effective funds.
SCENARIOS = {
    "base": (0, 0, 0, 0),
    "recession": (3, -1, -4, -1),
    "rate_shock": (0, 2, 0, 2),
    "stagflation": (2, 3, -2, 2),
}
VERSIONS = [f"V{i}" for i in range(1, 10)]
FACTORS = ["unemployment", "inflation", "growth"]


def sensitivity(d, y, exposure, panel):
    """Fit monthly log-odds deviations after removing grade/term mix."""
    z = d[["issue_d", "grade", "term"]].copy()
    z["w"] = np.asarray(exposure)
    z["num"] = np.asarray(y) * z.w
    cell = z.groupby(["grade", "term"])[["num", "w"]].transform("sum")
    z["benchmark"] = z.w * cell.num / cell.w
    monthly = z.groupby("issue_d")[["w", "num", "benchmark"]].sum()
    # Shrink small cells by 20 loan equivalents.
    smooth = 20 * z.w.mean()
    base = monthly.benchmark / monthly.w
    observed = (monthly.num + smooth * base) / (monthly.w + smooth)
    residual = logit(observed.clip(0.001, 0.999)) - logit(base.clip(0.001, 0.999))
    X = panel.loc[monthly.index, FACTORS].to_numpy() * [1, 1, -1]
    weights = np.sqrt(monthly.w)
    weights /= weights.mean()
    fit = Ridge(alpha=50, positive=True).fit(X, residual, sample_weight=weights)
    return fit.coef_ * [1, 1, -1], len(monthly)


def shock(p, s, delta, coeff):
    shifts = np.asarray(delta) @ np.asarray(coeff).T
    return tuple(
        expit(logit(np.clip(x, 1e-8, 1 - 1e-8)) + shifts[..., i])
        for i, x in enumerate((p, s))
    )


def allocate_months(t, scores, versions=VERSIONS):
    masks = {v: np.zeros(len(t), dtype=bool) for v in versions}
    for ix in t.groupby("issue_d").indices.values():
        amounts = t.funded_amnt.to_numpy()[ix]
        for v in versions:
            masks[v][ix] = allocate(scores[v][ix], amounts, BUDGET * amounts.sum())
    return masks


def evaluate(data, cash, book, term, year, panel, *, extra_test=None, challenger=None):
    train, cal, test = split(data, term, year)
    if extra_test is not None:
        if (extra_test & (train | cal | test)).any():
            raise ValueError("Overlapping evaluation extension")
        test = test | extra_test
    charged = train & data.loan_status.str.endswith("Charged Off")
    b, r = targets(cash.loc[charged])
    pd_beta, n = sensitivity(
        data.loc[train],
        data.loc[train, "loan_status"].map(FINAL),
        np.ones(train.sum()),
        panel,
    )
    sev_beta, m = sensitivity(
        data.loc[charged],
        (b - r) / data.loc[charged, "funded_amnt"],
        data.loc[charged, "funded_amnt"],
        panel,
    )
    coeff = np.array([pd_beta, sev_beta])
    fits = [
        dict(term=term, year=year, target=k, months=size, **dict(zip(FACTORS, beta)))
        for k, size, beta in [("pd", n, pd_beta), ("severity", m, sev_beta)]
    ]
    idx = data.index[cal & data.term.eq(term)].append(data.index[test])
    a = book.reset_index(drop=True).copy()
    cols = KEYS + ["funded_amnt"]
    pd.testing.assert_frame_equal(
        a[cols], data.loc[idx, cols].reset_index(drop=True), check_dtype=False
    )
    if not np.array_equal(a.test, test.loc[idx]):
        raise ValueError("Split mismatch")
    tr = charged & data.term.eq(term)
    _, ead, rec = severity(data[tr], cash[tr], data.loc[idx])
    a["severity"] = ead * (1 - rec)
    a["el_rate"] = a.V4 * a.severity
    t = a[a.test].reset_index(drop=True)
    scores = rankings(
        a[~a.test], t[["V1", "V2", "V3", "V4", "V6", "severity", "int_rate", "el_rate"]]
    )
    p = t.V4.to_numpy()
    s = t.severity.to_numpy()
    # Estimate scheduled dollar-years per funded dollar without using repayments.
    rate = t.int_rate.to_numpy() / 1200
    duration = (term * rate / (1 - (1 + rate) ** (-term)) - 1) / (12 * rate)
    local = panel.loc[t.issue_d]
    costs = {}
    for k, (u, i, g, f) in SCENARIOS.items():
        new_p, new_s = shock(p, s, [u, i, g], coeff)
        spread = np.maximum(f, -local.funds.to_numpy()) / 100
        costs[k] = (new_p * new_s - p * s, spread)
    # Preserve V8's tail penalty and subtract 25% of worst incremental cost.
    worst = np.maximum.reduce(
        [credit + duration * fund for credit, fund in costs.values()]
    )
    scores["V9"] = scores["V8"] - 0.25 * worst
    versions = VERSIONS
    if challenger is not None:
        scores["V10"] = challenger(scores["V8"], scores["V9"])
        versions = [*VERSIONS, "V10"]
    masks = allocate_months(t, scores, versions)
    # Diagnostic only, after selection. Assume 10% higher odds per point of joblessness.
    alternative = coeff.copy()
    alternative[0, 0] = np.log(1.10)
    alt_p, alt_s = shock(p, s, SCENARIOS["recession"][:3], alternative)
    costs["jobs_sensitivity"] = (alt_p * alt_s - p * s, costs["recession"][1])
    # Test cash flows enter only after all portfolios are fixed.
    cashflows = economics(t)
    years = (cashflows["profit"] - cashflows["funding_7"]) / 0.02
    bal, recovery = targets(t)
    t["pd"] = p
    t["weight"] = t.funded_amnt * s
    t["loss"] = (bal - recovery) * t.event
    t["profit"] = cashflows["profit"]
    for v, mask in masks.items():
        t[v + "_selected"] = mask
    stats = []
    for name, (credit, fund) in costs.items():
        t["credit_delta"] = t.funded_amnt * credit
        t["funding_delta"] = years * fund
        for v, mask in masks.items():
            group = t[mask].groupby("issue_d")
            f = group[
                [
                    "funded_amnt",
                    "event",
                    "loss",
                    "profit",
                    "credit_delta",
                    "funding_delta",
                ]
            ].sum()
            f["n"] = group.size()
            f["el"] = (
                (t.loc[mask, "el_rate"] * t.loc[mask, "funded_amnt"])
                .groupby(t.loc[mask, "issue_d"])
                .sum()
            )
            stats.append(f.reset_index().assign(term=term, version=v, scenario=name))
    return t, stats, fits


def run():
    for i in range(1, 9):
        verify(ROOT / "checkpoints" / f"v{i}")
    panel = pd.read_csv(PANEL, parse_dates=["issue_d"], index_col="issue_d")
    data = pd.read_parquet(
        CACHE, filters=[("issue_d", "<", pd.Timestamp("2016-01-01"))]
    ).reset_index(drop=True)
    cash = pd.read_parquet(CASH_PATH)
    cols = KEYS + ["funded_amnt"]
    pd.testing.assert_frame_equal(data[cols], cash[cols], check_dtype=False)
    book = pd.read_parquet(SCORES)
    frames, stats, fits = [], [], []
    for (term, year), group in book.groupby(["term", "year"]):
        if (term, year) == (36, 2012):
            continue
        t, rows, coef = evaluate(data, cash, group, term, year, panel)
        frames.append(t)
        stats.extend(rows)
        fits.extend(coef)
    loans = pd.concat(frames, ignore_index=True)
    monthly = pd.concat(stats, ignore_index=True)
    monthly["scenario_profit"] = (
        monthly.profit - monthly.credit_delta - monthly.funding_delta
    )
    monthly["scenario_el"] = monthly.el + monthly.credit_delta
    old = pd.read_csv(
        ROOT / "checkpoints/v8/artifacts/portfolio_v8_monthly.csv",
        parse_dates=["month"],
    )
    old = (
        old[old.version.isin(VERSIONS)]
        .set_index(["term", "month", "version"])
        .sort_index()
    )
    base = (
        monthly[(monthly.scenario == "base") & (monthly.version != "V9")]
        .rename(
            columns={"issue_d": "month", "funded_amnt": "lent", "event": "defaults"}
        )
        .set_index(["term", "month", "version"])
        .sort_index()
    )
    fields = ["lent", "profit", "n", "defaults", "loss", "el"]
    pd.testing.assert_frame_equal(
        old[fields], base[fields], atol=0.01, rtol=0, check_dtype=False
    )
    totals = (
        monthly.drop(columns=["issue_d", "term"])
        .groupby(["version", "scenario"], as_index=False)
        .sum()
    )
    totals["margin"] = totals.scenario_profit / totals.funded_amnt
    summary = totals[totals.scenario == "base"].drop(
        columns=[
            "scenario",
            "credit_delta",
            "funding_delta",
            "scenario_profit",
            "scenario_el",
        ]
    )
    summary = summary.merge(
        totals.pivot(
            index="version", columns="scenario", values="scenario_profit"
        ).drop(columns="base"),
        on="version",
    )
    summary = summary.merge(simulate(loans, VERSIONS, RHO), on="version")
    summary["chargeoff"] = summary.event / summary.n
    for name, df in [
        ("summary", summary),
        ("monthly", monthly),
        ("scenarios", totals),
        ("coefficients", pd.DataFrame(fits)),
    ]:
        df.to_csv(ROOT / f"artifacts/macro_v9_{name}.csv", index=False)
    print(
        summary[
            [
                "version",
                "profit",
                "recession",
                "rate_shock",
                "stagflation",
                "loss",
                "cvar95",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    run()
