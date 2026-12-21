"""
Choose approval cutoffs by profit, using what each loan actually paid back.

Profit per loan, from the lender's side:

    payments received x (1 - servicing fee) - collection fees
    - amount lent - funding cost on the balance while it was outstanding

The balance over time is not in the data, but interest received = rate x
(dollar-years outstanding), so dollar-years = interest received / rate. A
charged-off balance is also funded for CHARGE_OFF_LAG_MONTHS after payments stop.

Loans issued 2012-2015 are used because most have finished. Unfinished ones are
kept, with an assumed share of the remaining balance repaid (UNFINISHED_REPAID)
and no further interest. The served model was trained on these loans, so its
ranking looks slightly better here than it would on new applicants.

The cutoffs in PROPOSED are served after `python src/serving.py` rebuilds the
bundle. After a retrain, review them before updating PROPOSED_FOR.

Usage:
    python -m src.profit_cutoff                      # funding cost 5%
    python -m src.profit_cutoff --funding-cost 0.04
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json

import numpy as np
import pandas as pd

from src import data_cleaning as dc
from src import serving
from src.feature_engineering import engineer_features

FUNDING_COST = 0.05
SERVICING_FEE = 0.01
CHARGE_OFF_LAG_MONTHS = 5
UNFINISHED_REPAID = {"current": 0.9, "late": 0.1}
FIRST_YEAR, LAST_YEAR = 2012, 2015
SELECT_FROM = 2013
# Cutoffs to serve, by term. 60 months uses 0.40 instead of the
# best 0.45: slightly less profit, but better under harsher assumptions.
PROPOSED = {36: 0.2409, 60: 0.40}
PROPOSED_FOR = "6126eac1b16e"   # start of the SHA-256 of the model they were chosen for

CASH = ["funded_amnt", "total_pymnt", "total_rec_prncp", "total_rec_int",
        "recoveries", "collection_recovery_fee", "out_prncp"]
KEEP = ["issue_d", "term", "int_rate", "loan_amnt", "loan_status", "pd", *CASH]
CACHE = serving.PROJECT_ROOT / "data" / "interim" / "profit_loans.parquet"
OUTPUT = serving.PROJECT_ROOT / "artifacts" / "profit_cutoff.json"
GRID = np.round(np.arange(0.0, 1.001, 0.01), 2)


def score_loans() -> pd.DataFrame:
    """Score 2012-2015 loans of every status exactly as the served model would."""
    raw = pd.read_csv(dc.RAW, low_memory=False,
                      usecols=lambda c: c not in dc.COLS_TO_DROP or c == "loan_status" or c in CASH)
    raw = raw.dropna(subset=["issue_d"]).reset_index(drop=True)
    raw["issue_d"] = pd.to_datetime(raw["issue_d"], format="%b-%Y")
    raw["term"] = dc.parse_term(raw["term"]).astype(int)
    raw["emp_length"] = dc.parse_emp_length(raw["emp_length"])
    raw["int_rate"] = dc.parse_pct(raw["int_rate"])
    raw["revol_util"] = dc.parse_pct(raw["revol_util"])
    raw["cr_history_months"] = dc.months_since(raw.pop("earliest_cr_line"), pd.Timestamp("2019-01-01"))

    # Caps and medians come from the labelled loans of all years, as in
    # data_cleaning.load_and_clean, so the features match the served model's.
    labelled = raw["loan_status"].isin(dc.TARGET_MAP)
    x = raw.drop(columns=["loan_status", *[c for c in CASH if c != "funded_amnt"]])
    for col, high in {"annual_inc": None, "dti": 100, "revol_util": 100, "revol_bal": None}.items():
        x[col] = x[col].clip(0, x.loc[labelled, col].quantile(0.99) if high is None else high)
    numeric = x.select_dtypes("number").columns
    x = x.astype({c: "float64" for c in numeric})
    x[numeric] = x[numeric].fillna(x.loc[labelled, numeric].median())
    x["default"] = raw["loan_status"].map(dc.TARGET_MAP).fillna(0).astype(int)

    history = raw["issue_d"].dt.year <= LAST_YEAR
    x, raw, labelled = x[history].fillna("Unknown"), raw[history], labelled[history]
    with contextlib.redirect_stdout(io.StringIO()):
        features, _ = engineer_features(x, fit_mask=labelled.to_numpy())

    bundle, model = serving.load_bundle(), serving.load_served_model()
    columns = bundle["feature_columns"]
    raw = raw.assign(pd=model.predict_proba(features[columns])[:, 1])

    stored = pd.read_parquet(serving.FEATURES_PATH, columns=[*columns, "issue_d"])
    stored = stored.loc[stored["issue_d"].dt.year <= LAST_YEAR, columns]
    gap = np.abs(model.predict_proba(stored)[:, 1] - raw.loc[labelled, "pd"].to_numpy())
    print(f"Score check on {len(gap):,} labelled loans: mean gap {gap.mean():.6f}, max {gap.max():.4f}")
    if gap.mean() > 0.001:
        raise ValueError("Rebuilt features do not reproduce the served model's scores.")
    return raw.loc[raw["issue_d"].dt.year >= FIRST_YEAR, KEEP].reset_index(drop=True)


def load_loans(refresh: bool = False) -> pd.DataFrame:
    """Scored loans, cached per model file."""
    sha = serving.load_bundle()["model_sha256"]
    if CACHE.exists() and not refresh:
        cached = pd.read_parquet(CACHE)
        if (cached.pop("model_sha256") == sha).all():
            return cached
    loans = score_loans()
    loans.assign(model_sha256=sha).to_parquet(CACHE, index=False)
    return loans


def loan_profit(loans: pd.DataFrame, funding_cost: float = FUNDING_COST,
                servicing_fee: float = SERVICING_FEE, unfinished_repaid: dict | None = None) -> pd.Series:
    """Dollar profit per loan. `int_rate` is in percent."""
    repaid = UNFINISHED_REPAID if unfinished_repaid is None else unfinished_repaid
    status = loans["loan_status"]
    charged_off = status.str.endswith("Charged Off")
    finished = charged_off | status.str.endswith("Fully Paid")
    share = np.where(finished, 0.0, np.where(status.eq("Current"), repaid["current"], repaid["late"]))

    received = loans["total_pymnt"] + share * loans["out_prncp"]
    stuck = (loans["funded_amnt"] - loans["total_rec_prncp"]).clip(lower=0) * charged_off
    dollar_years = loans["total_rec_int"] / (loans["int_rate"] / 100) + stuck * CHARGE_OFF_LAG_MONTHS / 12
    return (received * (1 - servicing_fee) - loans["collection_recovery_fee"]
            - loans["funded_amnt"] - funding_cost * dollar_years)


def best_cutoff(pd_values, profit) -> dict:
    """Cutoff with the highest total profit for the rule `approve if PD < cutoff`.

    `low` and `high` bound the cutoffs that stay within 5% of that profit.
    Cutoff 0 approves nobody, so a loss-making book gives 0 rather than a loss.
    """
    order = np.argsort(np.asarray(pd_values), kind="stable")
    ranked = np.asarray(pd_values)[order]
    running = np.concatenate([[0.0], np.cumsum(np.asarray(profit, dtype=float)[order])])
    totals = running[np.searchsorted(ranked, GRID, side="left")]
    best = totals.max()
    near = GRID[totals >= best - 0.05 * abs(best)]
    return {"cutoff": float(GRID[totals.argmax()]), "low": float(near.min()),
            "high": float(near.max()), "profit": float(best)}


def policy_result(loans: pd.DataFrame, profit: pd.Series, approved) -> dict:
    lent = loans.loc[approved, "funded_amnt"].sum()
    total = profit[approved].sum()
    return {"approval_rate": float(np.mean(approved)), "profit_musd": round(float(total) / 1e6, 2),
            "profit_pct_of_lent": round(float(total / lent * 100), 2) if lent else 0.0}


def rate_aware_rule(train: pd.DataFrame, profit: pd.Series, loans: pd.DataFrame) -> np.ndarray:
    """Approve when profit predicted from PD and interest rate is positive."""
    def design(d):
        return np.column_stack([np.ones(len(d)), d["pd"], d["pd"] ** 2, d["int_rate"]])

    weight = np.sqrt(train["funded_amnt"].to_numpy())
    target = (profit / train["funded_amnt"]).to_numpy()
    coef = np.linalg.lstsq(design(train) * weight[:, None], target * weight, rcond=None)[0]
    return design(loans) @ coef > 0


def analyse(loans: pd.DataFrame, funding_cost: float, current: float) -> dict:
    loans = loans.assign(profit=loan_profit(loans, funding_cost), year=loans["issue_d"].dt.year)
    result = {"funding_cost": funding_cost}
    for term, book in loans.groupby("term"):
        chosen = best_cutoff(*book.loc[book["year"] >= SELECT_FROM, ["pd", "profit"]].to_numpy().T)
        years, later = {}, {}
        for year, d in book.groupby("year"):
            years[int(year)] = {
                "loans": len(d), "unfinished": round(float(
                    1 - d["loan_status"].str.endswith(("Charged Off", "Fully Paid")).mean()), 4),
                "best": best_cutoff(d["pd"], d["profit"]),
                "approve_all": policy_result(d, d["profit"], d["pd"] <= 1),
                "current": policy_result(d, d["profit"], d["pd"] < current),
                "chosen": policy_result(d, d["profit"], d["pd"] < chosen["cutoff"]),
                "proposed": policy_result(d, d["profit"], d["pd"] < PROPOSED[term]),
            }
            past = book[book["year"] < year]
            if len(past):   # choose on earlier years, score on this one
                cut = best_cutoff(past["pd"], past["profit"])["cutoff"]
                later[int(year)] = {
                    "cutoff": cut, "cutoff_result": policy_result(d, d["profit"], d["pd"] < cut),
                    "rate_aware": policy_result(d, d["profit"], rate_aware_rule(past, past["profit"], d)),
                }
        result[str(term)] = {"chosen": chosen, "by_year": years, "chosen_on_earlier_years": later}
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--funding-cost", type=float, default=FUNDING_COST)
    parser.add_argument("--refresh", action="store_true", help="rescore instead of using the cache")
    args = parser.parse_args()
    bundle = serving.load_bundle()
    loans = load_loans(args.refresh)
    current = bundle["f1_threshold"]
    reviewed = bundle["model_sha256"].startswith(PROPOSED_FOR)
    if not reviewed:
        print("PROPOSED was chosen for another model. Review it, then update PROPOSED_FOR.")
    costs = sorted({0.03, 0.04, 0.05, 0.06, 0.07, args.funding_cost})
    report = {
        "model_sha256": bundle["model_sha256"], "current_threshold": current,
        "servicing_fee": SERVICING_FEE, "unfinished_repaid": UNFINISHED_REPAID,
        "selection_years": [SELECT_FROM, LAST_YEAR], "base_funding_cost": args.funding_cost,
        "proposed_cutoffs": PROPOSED if reviewed else None,
        "results": [analyse(loans, cost, current) for cost in costs],
    }
    OUTPUT.write_text(json.dumps(report, indent=2) + "\n")

    for r in report["results"]:
        for term in ("36", "60"):
            c = r[term]["chosen"]
            print(f"\nfunding {r['funding_cost']:.0%}  {term} months: best cutoff {c['cutoff']:.2f} "
                  f"(within 5%: {c['low']:.2f}-{c['high']:.2f})")
            if r["funding_cost"] != args.funding_cost:
                continue
            for year, y in r[term]["by_year"].items():
                row = f"  {year} n={y['loans']:>7,} unfinished {y['unfinished']:.1%} best {y['best']['cutoff']:.2f}"
                for name in ("approve_all", "current", "chosen", "proposed"):
                    row += f" | {name} {y[name]['approval_rate']:.0%} ${y[name]['profit_musd']}M"
                past = r[term]["chosen_on_earlier_years"].get(year)
                if past:
                    row += (f" | past cutoff {past['cutoff']:.2f} ${past['cutoff_result']['profit_musd']}M"
                            f" | rate-aware {past['rate_aware']['approval_rate']:.0%} ${past['rate_aware']['profit_musd']}M")
                print(row)
    print(f"\nSaved {OUTPUT.relative_to(serving.PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
