"""Descriptive risk sets across the full archive and matched comparisons."""

import json
import pandas as pd

from src.survival_v6 import ROOT, dates, timing


def life_table(events):
    """Monthly Aalen-Johansen estimates, events before censoring at ties."""
    counts = pd.crosstab(events.age, events.cause).reindex(
        columns=[0, 1, 2], fill_value=0
    )
    risk = len(events)
    survival = 1.0
    cessation = paid = 0.0
    rows = []
    for month in range(int(events.age.max()) + 1):
        c, d, p = counts.loc[month].tolist() if month in counts.index else (0, 0, 0)
        cessation += survival * d / risk
        paid += survival * p / risk
        survival *= 1 - (d + p) / risk
        rows.append(
            dict(
                month=month,
                at_risk=risk,
                censored=c,
                stops=d,
                payoffs=p,
                cessation=cessation,
                paid=paid,
                survival=survival,
            )
        )
        risk -= c + d + p
    return pd.DataFrame(rows)


def describe():
    d = dates()
    e = timing(d)
    tables = []
    for term in (36, 60):
        sub = e[d.term == term]
        for lag in (1, 5):
            t = sub.copy()
            t.loc[t.cause == 1, "age"] += lag - 1
            tables.append(life_table(t).assign(term=term, lag=lag))
    pd.concat(tables).to_csv(ROOT / "artifacts/survival_v6_life_table.csv", index=False)
    print(e.cause.value_counts())


def compare():
    frozen = ROOT / "checkpoints"
    ref = json.loads((frozen / "v4/artifacts/ensemble_v4.json").read_text())["matched"]
    v6 = json.loads((ROOT / "artifacts/survival_v6.json").read_text())["matched"]
    previous = pd.read_csv(frozen / "v5/artifacts/profit_v5_summary.csv")
    prior = previous[previous.rule == "rate_aware"].set_index("version")
    for f, g in zip(ref, v6, strict=True):
        if (
            f["term"],
            f["year"],
            f["scores"]["stack"]["n"],
            f["scores"]["stack"]["events"],
        ) != (g["term"], g["year"], g["scores"]["n"], g["scores"]["events"]):
            raise ValueError("Fold mismatch")
    policy = pd.DataFrame([r["policy"] for r in v6]).sum()
    summary = []
    for v, k in [
        ("V1", "v1"),
        ("V2", "blend"),
        ("V3", "combined"),
        ("V4", "stack"),
        ("V5", "stack"),
        ("V6", None),
    ]:
        scores = pd.DataFrame(
            [r["scores"][k] for r in ref] if k else [r["scores"] for r in v6]
        )
        money = policy if not k else prior.loc["V4" if v == "V5" else v]
        if scores.n.sum() != money.n:
            raise ValueError("Portfolio size mismatch")
        row = dict(
            version=v, **scores[["auc", "ap", "brier", "log_loss"]].mean().to_dict()
        )
        if v == "V4":
            money = previous[previous.strategy == "V4_f1"].iloc[0]
        row.update(
            rule="f1" if v == "V4" else "rate_aware",
            approval=money.approved / money.n,
            charge_off=money.charged_off / money.approved,
            margin=money.profit / money.lent,
            profit=money.profit,
            funding_7=money.funding_7,
        )
        summary.append(row)
    df = pd.DataFrame(summary)
    print(df.to_string(index=False))
    df.to_csv(ROOT / "artifacts/survival_v6_summary.csv", index=False)


if __name__ == "__main__":
    describe()
    compare()
