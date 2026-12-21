"""
Estimate loss given default (LGD) from charged-off LendingClub loans.

LGD here = principal never repaid, net of recoveries, / original loan amount.
It matches the EAD = loan_amnt convention in src/business_risk.py. Only
training-period loans are used, so test-period outcomes are not consulted.

Usage:
    python src/estimate_lgd.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.splits import TRAIN_END  # noqa: E402

RAW = PROJECT_ROOT / "data" / "raw" / "archive" / "accepted_2007_to_2018Q4.csv.gz"
AMOUNTS = ["loan_amnt", "funded_amnt", "total_rec_prncp", "recoveries", "collection_recovery_fee"]


def realised_lgd(loans: pd.DataFrame) -> float:
    """Exposure-weighted LGD for a set of charged-off loans."""
    recovered = loans["total_rec_prncp"] + loans["recoveries"] - loans["collection_recovery_fee"]
    return float((loans["funded_amnt"] - recovered).sum() / loans["loan_amnt"].sum())


def main() -> None:
    df = pd.read_csv(RAW, usecols=["issue_d", "loan_status", "term", "grade", *AMOUNTS], low_memory=False)
    df = df[df["loan_status"].astype(str).str.contains("Charged Off")]
    df = df[pd.to_datetime(df["issue_d"], format="%b-%Y") < TRAIN_END]
    print(f"Charged-off loans issued before {TRAIN_END.date()}: {len(df):,}")
    print(f"LGD overall: {realised_lgd(df):.3f}")
    for column in ("term", "grade"):
        for value, group in df.groupby(column):
            print(f"  {column} {str(value).strip():<10} {realised_lgd(group):.3f}  (n={len(group):,})")


if __name__ == "__main__":
    main()
