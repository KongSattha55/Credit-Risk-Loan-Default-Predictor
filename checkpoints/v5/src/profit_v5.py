"""Evaluate historical policies. Run python -m src.profit_scores then python -m src.profit_v5."""

import numpy as np
import pandas as pd

from src.profit_scores import LOCAL, ROOT, CASH
from src.profit_cutoff import loan_profit, best_cutoff, rate_aware_rule
from src.serving import max_f1_threshold
from src.vintage_benchmark import verify

VERSIONS = ["V1", "V2", "V3", "V4"]


def economics(d):
    if (
        d[CASH + ["funded_amnt", "int_rate"]].isna().any().any()
        or (d.int_rate <= 0).any()
        or (d.funded_amnt <= 0).any()
    ):
        raise ValueError("Missing cash flows or invalid funding inputs")
    receipts = d.total_rec_prncp + d.total_rec_int + d.total_rec_late_fee + d.recoveries
    book = d.assign(total_pymnt=receipts, out_prncp=0.0)
    base = loan_profit(book, 0.05)
    # Stress net principal loss by ten percentage points of funded amount,
    # bounded between zero and principal. Hold interest and funding fixed.
    loss = (
        d.funded_amnt - d.total_rec_prncp - d.recoveries + d.collection_recovery_fee
    ).clip(lower=0, upper=d.funded_amnt)
    return {
        "profit": base,
        "funding_3": loan_profit(book, 0.03),
        "funding_7": loan_profit(book, 0.07),
        "lgd_up": base
        - d.event * np.minimum(0.1 * d.funded_amnt, d.funded_amnt - loss),
        "lgd_down": base + d.event * np.minimum(0.1 * d.funded_amnt, loss),
    }


def policies(history, offers):
    """Only the origination rates and model scores are available for offers."""
    prior = economics(history)["profit"]
    yield "all", "all", np.nan, np.ones(len(offers), dtype=bool)
    for v in VERSIONS:
        f1 = max_f1_threshold(history.event, history[v])
        cutoff = best_cutoff(history[v], prior)["cutoff"]
        yield v, "f1", f1, offers[v].to_numpy() < f1
        yield v, "profit_cutoff", cutoff, offers[v].to_numpy() < cutoff
        mask = rate_aware_rule(
            history.assign(pd=history[v]), prior, offers.assign(pd=offers[v])
        )
        yield v, "rate_aware", np.nan, mask


def evaluate(group):
    history = group.loc[~group.test]
    test = group.loc[group.test]
    if history.empty or test.empty or history.issue_d.max() >= test.issue_d.min():
        raise ValueError("Require prior-year policy data")
    decisions = list(policies(history, test[VERSIONS + ["int_rate"]]))
    outcomes = economics(test)
    for v, rule, threshold, mask in decisions:
        approved = test.loc[mask]
        yield dict(
            version=v,
            rule=rule,
            threshold=threshold,
            n=len(test),
            approved=len(approved),
            charged_off=int(approved.event.sum()),
            lent=approved.funded_amnt.sum(),
            **{k: float(cash[mask].sum()) for k, cash in outcomes.items()},
        )


def ratios(d):
    return d.assign(
        strategy=np.where(
            (d.version == "V4") & (d.rule == "rate_aware"),
            "V5",
            d.version + "_" + d.rule,
        ),
        approval=d.approved / d.n,
        chargeoff_rate=d.charged_off / d.approved,
        margin=d.profit / d.lent,
        profit_per_1000=1000 * d.profit / d.n,
    )


def run():
    for version in VERSIONS:
        verify(ROOT / "checkpoints" / version.lower())
    data = pd.read_parquet(LOCAL)
    rows = []
    for (term, year), group in data.groupby(["term", "year"]):
        for r in evaluate(group):
            rows.append(
                dict(term=term, year=year, extra=(term, year) == (36, 2012), **r)
            )
    detail = pd.DataFrame(rows)
    matched = detail.loc[~detail.extra].drop(
        columns=["term", "year", "extra", "threshold"]
    )
    totals = ratios(matched.groupby(["version", "rule"], as_index=False).sum())
    ratios(detail).to_csv(ROOT / "artifacts/profit_v5_folds.csv", index=False)
    totals.to_csv(ROOT / "artifacts/profit_v5_summary.csv", index=False)
    print(
        totals[
            [
                "version",
                "rule",
                "approval",
                "chargeoff_rate",
                "profit",
                "margin",
                "profit_per_1000",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    run()
