import numpy as np
import pandas as pd
import pytest
from src.profit_v5 import VERSIONS, economics, evaluate


def sample():
    d = pd.DataFrame(
        dict(
            event=[0, 1] * 4,
            loan_status=["Fully Paid", "Charged Off"] * 4,
            funded_amnt=100.0,
            int_rate=10.0,
            total_rec_int=10.0,
            total_rec_prncp=[100.0, 40.0] * 4,
            total_rec_late_fee=0.0,
            recoveries=0.0,
            collection_recovery_fee=0.0,
            issue_d=pd.to_datetime(["2013-01-01"] * 6 + ["2014-01-01"] * 2),
            test=[False] * 6 + [True] * 2,
        )
    )
    for v in VERSIONS:
        d[v] = [0.1, 0.4, 0.05, 0.3, 0.15, 0.25, 0.05, 0.4]
    return d


def test_finance_and_stress():
    result = economics(sample())
    assert result["profit"].iloc[0] == pytest.approx(110 * 0.99 - 100 - 5)
    assert result["profit"].iloc[1] == pytest.approx(
        50 * 0.99 - 100 - 0.05 * (100 + 60 * 5 / 12)
    )
    np.testing.assert_allclose(result["profit"] - result["lgd_up"], [0, 10] * 4)
    assert (result["funding_7"] < result["funding_3"]).all()


def test_held_out_receipts_cannot_change_decisions():
    d = sample()
    before = pd.DataFrame(evaluate(d))
    d.loc[d.test, "total_rec_int"] *= 5
    after = pd.DataFrame(evaluate(d))
    assert len(before) == 13
    cols = ["version", "rule", "threshold", "approved", "lent", "charged_off"]
    pd.testing.assert_frame_equal(before[cols], after[cols])
    assert before.profit.iloc[0] != after.profit.iloc[0]


def test_policy_year_overlap_fails():
    d = sample()
    d.loc[d.test, "issue_d"] = pd.Timestamp("2013-01-01")
    with pytest.raises(ValueError):
        list(evaluate(d))
