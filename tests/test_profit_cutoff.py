"""Profit per loan and the cutoffs derived from it."""

import numpy as np
import pandas as pd
import pytest

from src.profit_cutoff import best_cutoff, loan_profit, rate_aware_rule


def loan(**changes):
    base = dict(loan_status="Fully Paid", int_rate=10.0, funded_amnt=1000.0, total_pymnt=1100.0,
                total_rec_prncp=1000.0, total_rec_int=100.0, recoveries=0.0,
                collection_recovery_fee=0.0, out_prncp=0.0)
    return pd.DataFrame([base | changes])


def test_repaid_loan_earns_interest_minus_funding_and_servicing():
    # $100 interest at 10% means $1,000 was outstanding for one year.
    assert loan_profit(loan(), funding_cost=0.04, servicing_fee=0.01).iloc[0] == pytest.approx(100 - 40 - 11)


def test_charged_off_loan_loses_unpaid_principal_net_of_recoveries():
    row = loan(loan_status="Charged Off", total_pymnt=350.0, total_rec_prncp=200.0,
               total_rec_int=50.0, recoveries=100.0, collection_recovery_fee=20.0)
    assert loan_profit(row, funding_cost=0, servicing_fee=0).iloc[0] == pytest.approx(350 - 20 - 1000)
    # Funding: $500 dollar-years from interest, plus $800 stuck for 5 months.
    assert loan_profit(row, funding_cost=0.06, servicing_fee=0).iloc[0] == pytest.approx(
        -670 - 0.06 * (500 + 800 * 5 / 12))


@pytest.mark.parametrize("status,share", [("Current", 0.9), ("Late (31-120 days)", 0.1)])
def test_unfinished_loan_counts_only_the_assumed_share_of_its_balance(status, share):
    row = loan(loan_status=status, total_pymnt=700.0, total_rec_prncp=600.0, out_prncp=400.0)
    assert loan_profit(row, funding_cost=0, servicing_fee=0).iloc[0] == pytest.approx(700 + share * 400 - 1000)


def test_old_credit_policy_statuses_count_as_finished():
    row = loan(loan_status="Does not meet the credit policy. Status:Fully Paid")
    assert loan_profit(row, 0, 0).iloc[0] == pytest.approx(100)


def test_best_cutoff_keeps_profitable_loans_and_stops_before_losses():
    best = best_cutoff([0.305, 0.105, 0.205, 0.505], [5, 10, 8, -20])
    assert 0.305 < best["cutoff"] <= 0.505
    assert best["profit"] == 23
    assert best["low"] <= best["cutoff"] <= best["high"]


def test_best_cutoff_is_strict_like_the_api_rule():
    # The API refers a loan when PD >= threshold, so PD == cutoff is not approved.
    assert best_cutoff([0.10, 0.20], [5, -1])["cutoff"] == pytest.approx(0.11)


def test_loss_making_book_approves_nobody():
    best = best_cutoff([0.1, 0.2], [-1, -5])
    assert best["cutoff"] == 0 and best["profit"] == 0


def test_rate_aware_rule_prefers_a_higher_rate_at_equal_risk():
    rng = np.random.default_rng(0)
    d = pd.DataFrame({"pd": rng.uniform(0, 0.6, 500), "int_rate": rng.uniform(5, 25, 500), "funded_amnt": 1000.0})
    profit = 1000 * (d["int_rate"] / 100 - 0.5 * d["pd"])
    new = pd.DataFrame({"pd": [0.3, 0.3], "int_rate": [8.0, 24.0]})
    assert rate_aware_rule(d, profit, new).tolist() == [False, True]
